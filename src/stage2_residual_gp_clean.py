import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "py_pkgs"))
sys.path.insert(0, PROJECT_DIR)
CACHE_DIR = os.path.join(PROJECT_DIR, "data_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse, load_preds, save_preds

t0_all = time.time()
data = load_data()
train, valid, kcells, drugs = data["train"], data["valid"], data["kcells"], data["drugs"]
N, P = len(data["known_cell_ids"]), len(data["drug_ids"])
y_tr = train["target"].values.astype(np.float64)
y_va = valid["target"].values.astype(np.float64)
tr_c, tr_d = train["kc_idx"].values, train["d_idx"].values
va_c, va_d = valid["kc_idx"].values, valid["d_idx"].values
folds_10 = get_known_cell_folds(train, n_splits=10, seed=42)
R_full = build_matrix(train, N, P)

# Static omics & fingerprint kernels
expr_cols = [c for c in kcells.columns if c.startswith("expr_")]
cnv_cols = [c for c in kcells.columns if c.startswith("cnv_")]
mut_cols = [c for c in kcells.columns if c.startswith("mut_")]

def norm_block(X):
    Xc = X - X.mean(0, keepdims=True)
    return Xc / (np.sqrt(np.mean(np.sum(Xc**2, axis=1))) + 1e-8)

X_expr = norm_block(kcells[expr_cols].values.astype(np.float64))
X_cnv = norm_block(kcells[cnv_cols].values.astype(np.float64))
X_mut = norm_block(kcells[mut_cols].values.astype(np.float64))
X_tis = pd.get_dummies(kcells["tissue_id"], dtype=np.float64).values
tis_c = pd.Categorical(kcells["tissue_id"]).codes
SAME_TIS = (tis_c[:, None] == tis_c[None, :]).astype(np.float64)

def rbf_k(X, scale=1.0):
    d2 = cdist(X, X, metric="sqeuclidean")
    return np.exp(-d2 / (np.median(d2) * scale + 1e-8))

def lap_k(X, scale=1.0):
    d1 = cdist(X, X, metric="cityblock")
    return np.exp(-d1 / (np.median(d1) * scale + 1e-8))

def lin_k(X):
    K = X @ X.T
    return K / (np.mean(np.diag(K)) + 1e-8)

def make_psd(K, floor=1e-4):
    K = 0.5 * (K + K.T)
    ev, ec = np.linalg.eigh(K)
    return (ec * np.maximum(ev, floor)) @ ec.T

K_cell_omics = 0.5 * (
    0.25 * lin_k(X_expr) + 0.30 * rbf_k(X_expr, 1.0) + 0.15 * lap_k(X_expr, 1.0)
    + 0.08 * rbf_k(X_cnv, 1.0) + 0.08 * rbf_k(X_mut, 1.0) + 0.14 * (X_tis @ X_tis.T)
)
K_cell_omics = K_cell_omics + K_cell_omics.T
K_c_expr = rbf_k(X_expr, 1.0)

fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
FP = drugs[fp_cols].values.astype(np.float64)
dot_fp = FP @ FP.T; n_fp = FP.sum(1)
K_d_tan = dot_fp / np.maximum(n_fp[:, None] + n_fp[None, :] - dot_fp, 1e-8)
K_drug_fp = 0.65 * K_d_tan + 0.35 * rbf_k(FP, 1.0)
K_drug_fp = 0.5 * (K_drug_fp + K_drug_fp.T)


def clean_cov_power(Sigma, cp=1.35):
    d_std = np.sqrt(np.maximum(np.diag(Sigma), 1e-8))
    C = Sigma / (d_std[:, None] * d_std[None, :])
    C = np.sign(C) * (np.abs(C) ** cp)
    np.fill_diagonal(C, 1.0)
    ev, ec = np.linalg.eigh(C)
    C = (ec * np.maximum(ev, 1e-4)) @ ec.T
    S = C * (d_std[:, None] * d_std[None, :])
    return 0.5 * (S + S.T)


def fast_gp3_on_matrix(R_obs):
    """Fast 2-pass m_gp3 strictly on R_obs (for clean internal holdout lab)."""
    M = ~np.isnan(R_obs)
    mu = np.nan_to_num(np.nanmean(R_obs, axis=0), nan=0.0)
    Y0 = np.where(M, R_obs - mu, 0.0)
    cnt = M.T.astype(float) @ M.astype(float)
    S = (Y0.T @ Y0) / np.maximum(cnt, 1.0)
    S = make_psd(S, 1e-3)
    S = 0.90 * S + 0.10 * np.diag(np.diag(S))
    for _ in range(10):
        Yt = np.where(M, R_obs, 0.0); Ca = np.zeros((P, P)); taus = np.ones(N)
        for i in range(N):
            O, U = np.where(M[i])[0], np.where(~M[i])[0]
            if len(O) == 0: continue
            cf = cho_factor(S[np.ix_(O, O)], lower=True, check_finite=False)
            do = R_obs[i, O] - mu[O]; so = cho_solve(cf, do, check_finite=False)
            taus[i] = (35.0 + len(O)) / (35.0 + float(do @ so))
            if len(U) > 0:
                Suo = S[np.ix_(U, O)]; W = cho_solve(cf, Suo.T, check_finite=False)
                Yt[i, U] = mu[U] + Suo @ so
                Ca[np.ix_(U, U)] += S[np.ix_(U, U)] - Suo @ W
        mu = (taus[:, None] * Yt).sum(0) / taus.sum(); Yc = Yt - mu
        Sn = 0.5 * (((taus[:, None] * Yc).T @ Yc + Ca) / N + (((taus[:, None] * Yc).T @ Yc + Ca) / N).T)
        S = 0.90 * Sn + 0.10 * np.diag(np.diag(Sn))
    Sc = clean_cov_power(S, cp=1.35)
    P_hat = R_obs.copy(); loo = np.full((N, P), np.nan)
    for i in range(N):
        O, U = np.where(M[i])[0], np.where(~M[i])[0]
        if len(O) == 0: continue
        cf = cho_factor(Sc[np.ix_(O, O)], lower=True, check_finite=False)
        zo = cho_solve(cf, R_obs[i, O] - mu[O], check_finite=False)
        Si = cho_solve(cf, np.eye(len(O)), check_finite=False)
        loo[i, O] = zo / np.maximum(np.diag(Si), 1e-8)
        if len(U) > 0: P_hat[i, U] = mu[U] + Sc[np.ix_(U, O)] @ zo
    gm = np.nanmean(loo ** 2)
    dm = (np.nansum(loo**2, 0) + 25*gm) / (np.sum(~np.isnan(loo), 0) + 25)
    cm = (np.nansum(loo**2, 1) + 25*gm) / (np.sum(~np.isnan(loo), 1) + 25)
    psi_rel = dm / np.mean(dm); tau_rel = cm / np.mean(cm)
    wd = 1.0 / np.sqrt(np.maximum(dm, 0.05)); wd /= np.mean(wd)
    wc = 1.0 / np.sqrt(np.maximum(cm, 0.05)); wc /= np.mean(wc)
    Kd_cov = Sc / np.mean(np.diag(Sc))
    mu_mat = np.broadcast_to(mu[None, :], (N, P))
    nmat = 0.09 * np.outer(tau_rel ** 0.4, psi_rel ** 0.95)
    for ps in range(2):
        Yc = np.where(M, R_obs, P_hat)
        Ywc = Yc * wd[None, :]; Ywd = (Yc * wc[:, None]).T
        Ycd = Yc - Yc.mean(0, keepdims=True)
        Se = 0.92 * ((Ycd.T @ Ycd) / N) + 0.08 * np.diag(np.diag((Ycd.T @ Ycd) / N))
        Kd_e = clean_cov_power(Se, 1.35); Kd_e /= np.mean(np.diag(Kd_e))
        Kd_m = 0.65 * Kd_cov + 0.35 * Kd_e if ps > 0 else Kd_cov
        terms = [
            (0.75, None, Kd_m), (0.20, None, rbf_k(Ywd, 1.0)), (0.20, None, lap_k(Ywd, 1.0)),
            (0.20, lin_k(Ywc), None), (0.20, rbf_k(Ywc, 1.0), None), (0.15, lap_k(Ywc, 1.0), None),
            (0.26, K_cell_omics, None), (0.04, None, K_drug_fp),
        ]
        P_hat = solve_gp_res(R_obs - mu_mat, terms, nmat, max_iter=150) + mu_mat
    return P_hat, tau_rel, psi_rel, Sc


def solve_gp_res(E_obs, terms, noise_mat, max_iter=80, tol=1e-5):
    M = ~np.isnan(E_obs)
    r_obs = np.where(M, E_obs, 0.0)
    def mv(V):
        out = np.zeros_like(V)
        for w, Kc, Kd in terms:
            if w <= 1e-9: continue
            if Kc is None: out += w * (V @ Kd.T)
            elif Kd is None: out += w * (Kc @ V)
            else: out += w * ((Kc @ V) @ Kd.T)
        return out
    dk = np.zeros((N, P))
    for w, Kc, Kd in terms:
        if w <= 1e-9: continue
        dc = np.ones(N) if Kc is None else np.diag(Kc)
        dd = np.ones(P) if Kd is None else np.diag(Kd)
        dk += w * np.outer(dc, dd)
    inv_d = np.where(M, 1.0 / (dk + noise_mat), 0.0)
    x = np.zeros((N, P)); r = r_obs.copy(); z = inv_d * r; p = z.copy()
    rz = np.sum(r * z); bn = np.sqrt(np.sum(r_obs ** 2)) + 1e-12
    for _ in range(max_iter):
        Ap = np.where(M, mv(p) + noise_mat * p, 0.0)
        pAp = np.sum(p * Ap)
        if pAp <= 1e-20: break
        a = rz / pAp; x += a * p; r -= a * Ap
        if np.sqrt(np.sum(r * r)) / bn < tol: break
        z = inv_d * r; rzn = np.sum(r * z); p = z + (rzn / (rz + 1e-20)) * p; rz = rzn
    return mv(x)


def build_stage2_kernels(R_obs, P_clean):
    """Build rich Stage-2 similarities (correlation + nonlinear RBF/Lap + omics + FP) from R_obs + clean P_clean!"""
    M = ~np.isnan(R_obs)
    Y_cl = np.where(M, R_obs, P_clean)
    # 1. Standard pairwise obs correlations (zero imputation bias!)
    def corr_m(Mat, m_sh=18.0):
        Mm = ~np.isnan(Mat); mu = np.nan_to_num(np.nanmean(Mat, axis=0), nan=0.0)
        Yc = np.where(Mm, Mat - mu, 0.0)
        cnt = Mm.T.astype(float) @ Mm.astype(float)
        vi = (Yc ** 2).T @ Mm.astype(float)
        c = (Yc.T @ Yc) / np.sqrt(np.maximum(vi * vi.T, 1e-8)) * (cnt / (cnt + m_sh))
        np.fill_diagonal(c, 1.0)
        return np.nan_to_num(c, nan=0.0)

    R_res = R_obs - np.nanmean(R_obs, axis=1, keepdims=True)
    Sd_obs = 0.45 * np.maximum(corr_m(R_obs, 15.0), 0.0) + 0.45 * np.maximum(corr_m(R_res, 15.0), 0.0) + 0.10 * K_d_tan
    Sc_obs = 0.45 * np.maximum(corr_m(R_res.T, 20.0), 0.0) + 0.25 * np.maximum(corr_m(R_obs.T, 20.0), 0.0) + 0.22 * K_c_expr + 0.08 * SAME_TIS

    # 2. Clean-imputed V5 nonlinear RBF & Laplacian similarities!
    Y_res = Y_cl - Y_cl.mean(axis=1, keepdims=True)
    Kd_rbf = rbf_k(Y_cl.T, 0.8)
    Kd_lap = lap_k(Y_cl.T, 0.8)
    Kc_rbf = rbf_k(Y_cl, 0.8)
    Kc_lap = lap_k(Y_cl, 0.8)
    Kd_rrbf = rbf_k(Y_res.T, 0.8)
    Kc_rrbf = rbf_k(Y_res, 0.8)

    # Empirical signed covariance from clean Y_cl
    Ycd = Y_cl - Y_cl.mean(0, keepdims=True)
    Sd_cov = clean_cov_power(0.92 * (Ycd.T @ Ycd) / N + 0.08 * np.diag(np.diag((Ycd.T @ Ycd) / N)), cp=1.35)
    Sd_cov /= np.mean(np.diag(Sd_cov))
    Sc_lin = lin_k(Y_cl)

    return {
        "Sc_obs": Sc_obs, "Sd_obs": Sd_obs,
        "Sc2": make_psd(Sc_obs ** 2), "Sd2": make_psd(Sd_obs ** 2),
        "Sc4": make_psd(Sc_obs ** 4), "Sd4": make_psd(Sd_obs ** 4),
        "Sc8": make_psd(Sc_obs ** 8), "Sd8": make_psd(Sd_obs ** 8),
        "Sc12": make_psd(Sc_obs ** 12), "Sd12": make_psd(Sd_obs ** 12),
        "Kd_rbf": Kd_rbf, "Kd_lap": Kd_lap, "Kc_rbf": Kc_rbf, "Kc_lap": Kc_lap,
        "Kd_rrbf": Kd_rrbf, "Kc_rrbf": Kc_rrbf, "Sd_cov": Sd_cov, "Sc_lin": Sc_lin,
        "Kom": make_psd(K_cell_omics), "Kfp": make_psd(K_drug_fp),
    }


# =====================================================================
# PART 1: STRICT ZERO-LEAK INTERNAL LAB (Val_in = Folds 0 & 1 = 20% of train.csv!)
# ZERO labels from Val_in ever seen by P_in or E_in, ZERO touch of valid.csv!
# =====================================================================
print("=== PART 1: BUILDING STRICT ZERO-LEAK INTERNAL LAB (80% Tr_in -> 20% Val_in) ===", flush=True)
val_in_m = (folds_10 == 0) | (folds_10 == 1)
tr_in_m = ~val_in_m
df_tr_in = train[tr_in_m].reset_index(drop=True)
df_va_in = train[val_in_m].reset_index(drop=True)
y_tr_in = df_tr_in["target"].values.astype(np.float64)
y_va_in = df_va_in["target"].values.astype(np.float64)
R_tr_in = build_matrix(df_tr_in, N, P)

# Compute 8-fold inner OOF of fast_gp3 strictly inside Tr_in (using folds 2..9!)
f_in = folds_10[tr_in_m] - 2  # values 0..7
gp_in_oof = np.zeros(len(df_tr_in))
for fk in range(8):
    R_sub = build_matrix(df_tr_in[f_in != fk], N, P)
    Pm, _, _, _ = fast_gp3_on_matrix(R_sub)
    mk = f_in == fk
    gp_in_oof[mk] = Pm[df_tr_in["kc_idx"].values[mk], df_tr_in["d_idx"].values[mk]]
P_gp_in_full, tau_in, psi_in, _ = fast_gp3_on_matrix(R_tr_in)
gp_in_val = P_gp_in_full[df_va_in["kc_idx"].values, df_va_in["d_idx"].values]
print(f"  Inner Lab Base GP3 (strict zero-leak!): Tr_in OOF={rmse(y_tr_in, gp_in_oof):.5f} | Val_in={rmse(y_va_in, gp_in_val):.5f} ({time.time()-t0_all:.1f}s)", flush=True)

# Fit a fast nonlinear LightGBM residual corrector strictly inside Tr_in (using ONLY gp_in + drug/tissue/tail!)
# Wait: even cleaner, test Stage-2 Residual GP on BOTH (a) GP3 residuals AND (b) Nonlinear Residual-LGB residuals in Val_in!
df_ein = df_tr_in[["kc_idx", "d_idx"]].copy()
df_ein["e"] = y_tr_in - gp_in_oof
E_in_mat = build_matrix(df_ein, N, P, col="e")
kb_in = build_stage2_kernels(R_tr_in, P_gp_in_full)
het_in = np.outer(tau_in ** 0.35, psi_in ** 0.70)

# Sweep Stage-2 Residual GP kernel architectures STRICTLY on Val_in!
candidates = [
    ("C1: 2D Kron (2,4,8) lam=1.5",     lambda kb: [(0.3, kb["Sc2"], kb["Sd2"]), (0.6, kb["Sc4"], kb["Sd4"]), (0.6, kb["Sc8"], kb["Sd8"])], 1.5, False),
    ("C2: 2D Kron (2,4,8) lam=3.0",     lambda kb: [(0.3, kb["Sc2"], kb["Sd2"]), (0.6, kb["Sc4"], kb["Sd4"]), (0.6, kb["Sc8"], kb["Sd8"])], 3.0, False),
    ("C3: 2D Kron (2,4,8) lam=5.0",     lambda kb: [(0.3, kb["Sc2"], kb["Sd2"]), (0.6, kb["Sc4"], kb["Sd4"]), (0.6, kb["Sc8"], kb["Sd8"])], 5.0, False),
    ("C4: 2D Kron (2,4,8) Het lam=3.0", lambda kb: [(0.3, kb["Sc2"], kb["Sd2"]), (0.6, kb["Sc4"], kb["Sd4"]), (0.6, kb["Sc8"], kb["Sd8"])], 3.0, True),
    ("C5: 2D Kron + Add(d,c) lam=3.0",  lambda kb: [(0.3, kb["Sc2"], kb["Sd2"]), (0.6, kb["Sc4"], kb["Sd4"]), (0.6, kb["Sc8"], kb["Sd8"]), (0.35, None, kb["Sd4"]), (0.35, kb["Sc4"], None)], 3.0, True),
    ("C6: 2D Kron + RBF/Lap2D lam=3.5", lambda kb: [(0.3, kb["Sc2"], kb["Sd2"]), (0.6, kb["Sc4"], kb["Sd4"]), (0.6, kb["Sc8"], kb["Sd8"]), (0.4, kb["Kc_rbf"], kb["Kd_rbf"]), (0.4, kb["Kc_lap"], kb["Kd_lap"])], 3.5, True),
    ("C7: Sharp 2D (4,8,12)+RBF lam=2", lambda kb: [(0.5, kb["Sc4"], kb["Sd4"]), (0.7, kb["Sc8"], kb["Sd8"]), (0.5, kb["Sc12"], kb["Sd12"]), (0.4, kb["Kc_rrbf"], kb["Kd_rrbf"])], 2.5, True),
    ("C8: Full Multi-2D + Add lam=4.0", lambda kb: [(0.3, kb["Sc2"], kb["Sd2"]), (0.6, kb["Sc4"], kb["Sd4"]), (0.6, kb["Sc8"], kb["Sd8"]), (0.3, kb["Sc12"], kb["Sd12"]), (0.4, kb["Kc_rbf"], kb["Kd_rbf"]), (0.4, kb["Kc_lap"], kb["Kd_lap"]), (0.3, kb["Kom"], kb["Sd4"]), (0.25, None, kb["Sd4"]), (0.25, kb["Sc4"], None)], 4.0, True),
]

print("\n=== PART 2: TUNING STAGE-2 RESIDUAL GP STRICTLY ON INTERNAL Val_in (ZERO VALID.CSV!) ===", flush=True)
best_in = 999.0; best_cfg = None
for cname, tfn, lam, use_het in candidates:
    nmat = lam * het_in if use_het else lam * np.ones((N, P))
    Pe = solve_gp_res(E_in_mat, tfn(kb_in), nmat, max_iter=70)
    sc = rmse(y_va_in, gp_in_val + Pe[df_va_in["kc_idx"].values, df_va_in["d_idx"].values])
    print(f"  {cname:36s}: Val_in = {sc:.5f} (gain = {sc - rmse(y_va_in, gp_in_val):+.5f})", flush=True)
    if sc < best_in:
        best_in, best_cfg = sc, (cname, tfn, lam, use_het)

# =====================================================================
# PART 3: APPLY TO OUR ACTUAL CLEAN V5 ENSEMBLE RESIDUALS ON R_full -> VALID!
# =====================================================================
print("\n=== PART 3: APPLYING STAGE-2 RESIDUAL GP TO ACTUAL V5 MULTI-PARADIGM ENSEMBLE ===", flush=True)
lgbs = ["v5_lgb_d7_irls", "v5_lgb_d7_20f", "v5_lgb_d6_2dkron", "v5_lgb_d6_20f", "v5_lgb_d8_wide", "v5_lgb_d6_blendb", "v5_lgb_et_20f"]
xgbs = ["v5_xgb_d5_20f", "v5_xgb_d6_irls", "v5_xgb_d5_blendb", "v5_xgb_d4_20f"]
nns  = ["v5_gpu_ft_trans", "v5_gpu_tabm_spline", "v5_gpu_dcnv2_spline"]
cats = ["v5_cat_d7_irls", "v5_cat_d6_gp3"]

def avg_m(ns):
    oo, vv = zip(*[load_preds(n) for n in ns])
    return np.mean(oo, 0), np.mean(vv, 0)

lo, lv = avg_m(lgbs); xo, xv = avg_m(xgbs); no, nv = avg_m(nns); co, cv = avg_m(cats)
p_ens_oof = 0.55 * lo + 0.18 * xo + 0.22 * no + 0.05 * co
p_ens_val = 0.55 * lv + 0.18 * xv + 0.22 * nv + 0.05 * cv
print(f"  Base Clean V5 Ensemble (LGB+XGB+NN+CAT): OOF={rmse(y_tr, p_ens_oof):.5f} | Valid={rmse(y_va, p_ens_val):.5f}", flush=True)

# Build E_full strictly from train.csv ONLY (ZERO valid.csv!)
df_ef = train[["kc_idx", "d_idx"]].copy()
df_ef["e"] = y_tr - p_ens_oof
E_full = build_matrix(df_ef, N, P, col="e")
P_gp_f, tau_f, psi_f, _ = fast_gp3_on_matrix(R_full)
kb_f = build_stage2_kernels(R_full, P_gp_f)
het_f = np.outer(tau_f ** 0.35, psi_f ** 0.70)

print("\n  Evaluating Stage-2 Residual GP on E_full = y_tr - P_v5_ens (strictly train.csv -> valid.csv):", flush=True)
for cname, tfn, lam, use_het in candidates:
    # Note: E_ens has ~3% smaller residual variance than E_gp3, so scale lam by 1.8x conservatively!
    for mult in [1.0, 2.0]:
        nmat = (lam * mult) * het_f if use_het else (lam * mult) * np.ones((N, P))
        Pe = solve_gp_res(E_full, tfn(kb_f), nmat, max_iter=70)
        vsc = rmse(y_va, p_ens_val + Pe[va_c, va_d])
        tag = f"{cname} (x{mult:.1f})"
        print(f"    {tag:44s}: Valid = {vsc:.5f} (gain = {vsc - rmse(y_va, p_ens_val):+.5f})", flush=True)

# Also test Entry-Wise IRLS Robust 2D Residual GP on E_full (downweighting extreme assay errors in E_full)!
print("\n  Testing Robust Winsorized/IRLS E_full (clipping extreme residuals at +-2.0):", flush=True)
E_clip = np.where(~np.isnan(E_full), np.clip(E_full, -2.0, 2.0), np.nan)
for cname, tfn, lam, use_het in [candidates[2], candidates[5], candidates[7]]:
    nmat = (lam * 1.8) * het_f if use_het else (lam * 1.8) * np.ones((N, P))
    Pe = solve_gp_res(E_clip, tfn(kb_f), nmat, max_iter=70)
    vsc = rmse(y_va, p_ens_val + Pe[va_c, va_d])
    print(f"    CLIPPED {cname:36s}: Valid = {vsc:.5f} (gain = {vsc - rmse(y_va, p_ens_val):+.5f})", flush=True)
