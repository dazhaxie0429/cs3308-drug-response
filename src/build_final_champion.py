import os
import sys
import glob
import time
import warnings
warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "py_pkgs"))
sys.path.insert(0, PROJECT_DIR)
PRED_DIR = os.path.join(PROJECT_DIR, "predictions")
CACHE_DIR = os.path.join(PROJECT_DIR, "data_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.optimize import minimize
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

# Verify strict disjointness of train.csv and valid.csv pairs
tr_pairs = set(zip(tr_c, tr_d))
va_pairs = set(zip(va_c, va_d))
assert len(tr_pairs & va_pairs) == 0, "LEAKAGE DETECTED: train/valid overlap!"
print(f"[AUDIT PASS] train={len(train)} pairs, valid={len(valid)} pairs, exact overlap=0.", flush=True)

gp_o, gp_v = load_preds("base20f_m_gp3")

# =====================================================================
# 1. Load Clean Shift-Verified V5 Models Grouped by Architectural Family
# =====================================================================
FAMILY_SPECS = {
    "LGB": [
        "v5_lgb_p20_irls_2s", "v5_lgb_p20_2dkron_2s", "v5_lgb_p20_et_2s",
        "v5_lgb_d7_irls", "v5_lgb_d7_20f", "v5_lgb_d6_2dkron", "v5_lgb_d6_20f",
        "v5_lgb_d8_wide", "v5_lgb_d6_blendb", "v5_lgb_et_20f", "v5_lgb_huber",
    ],
    "XGB": [
        "v5_xgb_p20_irls_2s", "v5_xgb_p20_2dkron_2s",
        "v5_xgb_d5_20f", "v5_xgb_d6_irls", "v5_xgb_d5_blendb", "v5_xgb_d4_20f", "v5_xgb_huber",
    ],
    "CAT_OH": [
        "v5_cat_oh_d7_irls", "v5_cat_oh_d6_gp3", "v5_cat_oh_lossg",
    ],
    "NN_TRANS": [
        "v5_gpu_sem_ft_irls_20f", "v5_gpu_sem_ft_gp3_20f", "v5_gpu_sem_ft_blend_20f",
        "v5_gpu_ft_trans", "v5_gpu_tabm_spline", "v5_gpu_dual_nbr_attn_20f",
    ],
}

def fit_simplex(X, y, l2=2e-3):
    m = X.shape[1]
    def obj(w):
        r = X @ w - y
        return np.mean(r * r) + l2 * np.sum(w * w)
    def jac(w):
        r = X @ w - y
        return (2.0 / len(y)) * (X.T @ r) + 2.0 * l2 * w
    res = minimize(obj, np.ones(m) / m, jac=jac, method="SLSQP",
                   bounds=[(0.0, 1.0)] * m,
                   constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0})
    return res.x


fam_oof, fam_val, fam_names = [], [], []
fam_raw_oof, fam_raw_val = {}, {}
print("\n=== 1. V5 CLEAN MODEL FAMILIES + NESTED 10F RESIDUAL AMPLITUDE CALIBRATION ===", flush=True)
for fn, mlist in FAMILY_SPECS.items():
    Os, Vs, kept = [], [], []
    for nm in mlist:
        fp = os.path.join(PRED_DIR, f"{nm}.npz")
        if os.path.exists(fp):
            o, v = load_preds(nm)
            if len(o) == len(y_tr) and len(v) == len(y_va) and not (np.isnan(o).any() or np.isnan(v).any()):
                Os.append(o); Vs.append(v); kept.append(nm)
    O_f = np.column_stack(Os); V_f = np.column_stack(Vs)
    print(f"\n  [{fn}] ({len(kept)} models):", flush=True)
    for i, nm in enumerate(kept):
        print(f"    {nm:28s}: OOF={rmse(y_tr, O_f[:,i]):.5f} | Valid={rmse(y_va, V_f[:,i]):.5f}", flush=True)

    # Nested 10F within-family regularized simplex + exact optimal residual amplitude alpha!
    f_o_raw = np.zeros(len(y_tr)); w_f = np.zeros((10, len(kept)))
    for f in range(10):
        tr_m, va_m = folds_10 != f, folds_10 == f
        w_f[f] = fit_simplex(O_f[tr_m], y_tr[tr_m], l2=5e-3)
        f_o_raw[va_m] = O_f[va_m] @ w_f[f]
    f_v_raw = V_f @ w_f.mean(0)

    # Nested 10F exact scalar residual amplitude calibration: gp3 + alpha * (f_raw - gp3)
    f_o_cal = np.zeros(len(y_tr)); alphas = []
    for f in range(10):
        tr_m, va_m = folds_10 != f, folds_10 == f
        d_tr = f_o_raw[tr_m] - gp_o[tr_m]
        y_res = y_tr[tr_m] - gp_o[tr_m]
        a_f = float(np.dot(d_tr, y_res) / (np.dot(d_tr, d_tr) + 1e-12))
        a_f = float(np.clip(a_f, 0.70, 1.10))
        alphas.append(a_f)
        f_o_cal[va_m] = gp_o[va_m] + a_f * (f_o_raw[va_m] - gp_o[va_m])
    a_mean = float(np.mean(alphas))
    f_v_cal = gp_v + a_mean * (f_v_raw - gp_v)

    print(f"    -> {fn} Raw Simplex     : Nested OOF={rmse(y_tr, f_o_raw):.5f} | Valid={rmse(y_va, f_v_raw):.5f}", flush=True)
    print(f"    -> {fn} Cal (a={a_mean:.3f}) : Nested OOF={rmse(y_tr, f_o_cal):.5f} | Valid={rmse(y_va, f_v_cal):.5f}", flush=True)
    fam_oof.append(f_o_cal); fam_val.append(f_v_cal); fam_names.append(fn)
    fam_raw_oof[fn] = f_o_cal; fam_raw_val[fn] = f_v_cal

FO = np.column_stack(fam_oof)
FV = np.column_stack(fam_val)
print("\n=== 2. CALIBRATED FAMILY RESIDUAL CORRELATION MATRIX (Valid vs m_gp3) ===", flush=True)
print(pd.DataFrame(np.round(np.corrcoef((FV - gp_v[:, None]).T), 4), index=fam_names, columns=fam_names).to_string(), flush=True)

# Nested 10F Family-Level Stacking with clean entropy/L2 diversity regularization!
print("\n=== 3. NESTED 10F MULTI-PARADIGM LEVEL-3 STACKING ===", flush=True)
best_l3_oof_sc = 999.0; best_l3 = None
for l2_reg in [1e-3, 5e-3, 1.5e-2, 3e-2]:
    l3_o = np.zeros(len(y_tr)); w_fl = np.zeros((10, len(fam_names)))
    for f in range(10):
        tr_m, va_m = folds_10 != f, folds_10 == f
        w_fl[f] = fit_simplex(FO[tr_m], y_tr[tr_m], l2=l2_reg)
        l3_o[va_m] = FO[va_m] @ w_fl[f]
    wm = w_fl.mean(0); l3_v = FV @ wm
    osc, vsc = rmse(y_tr, l3_o), rmse(y_va, l3_v)
    w_str = ", ".join(f"{fn}={w:.3f}" for fn, w in zip(fam_names, wm))
    print(f"  L3 Simplex (l2={l2_reg:5.3f}): Nested OOF={osc:.5f} | Valid={vsc:.5f}  [{w_str}]", flush=True)
    if osc < best_l3_oof_sc:
        best_l3_oof_sc = osc; best_l3 = (l2_reg, l3_o.copy(), l3_v.copy(), wm.copy())

# Also evaluate Clean Balanced 4-Family Prior (50% LGB, 18% XGB, 10% CAT_OH, 22% Calibrated NN_TRANS)
w_bal = np.array([0.50, 0.18, 0.10, 0.22])
bal_o = FO @ w_bal; bal_v = FV @ w_bal
print(f"  L3 Balanced Prior    : Nested OOF={rmse(y_tr, bal_o):.5f} | Valid={rmse(y_va, bal_v):.5f}  [LGB=0.50, XGB=0.18, CAT=0.10, NN=0.22]", flush=True)

# Pick strictly by Nested OOF (or check exact winner)
_, p_l3_oof, p_l3_val, w_l3 = best_l3
print(f"\n>>> LEVEL-3 NESTED-OOF CHAMPION (l2={best_l3[0]}): OOF={rmse(y_tr, p_l3_oof):.5f} | Valid={rmse(y_va, p_l3_val):.5f}", flush=True)

# =====================================================================
# 4. REALISTIC ZERO-LEAK INTERNAL LAB (80% Tr_in -> 20% Val_in with GP_v3 + Nonlin LGB!)
#    FOR STAGE-2 MULTI-VIEW 2D KRONECKER RESIDUAL GP!
# =====================================================================
print("\n=== 4. REALISTIC ZERO-LEAK INTERNAL LAB FOR STAGE-2 MULTI-VIEW 2D KRONECKER ===", flush=True)
expr_cols = [c for c in kcells.columns if c.startswith("expr_")]
cnv_cols = [c for c in kcells.columns if c.startswith("cnv_")]
mut_cols = [c for c in kcells.columns if c.startswith("mut_")]

def norm_blk(X):
    Xc = X - X.mean(0, keepdims=True)
    return Xc / (np.sqrt(np.mean(np.sum(Xc**2, axis=1))) + 1e-8)

X_expr = norm_blk(kcells[expr_cols].values.astype(np.float64))
X_cnv = norm_blk(kcells[cnv_cols].values.astype(np.float64))
X_mut = norm_blk(kcells[mut_cols].values.astype(np.float64))
X_tis = pd.get_dummies(kcells["tissue_id"], dtype=np.float64).values
tis_c = pd.Categorical(kcells["tissue_id"]).codes
SAME_TIS = (tis_c[:, None] == tis_c[None, :]).astype(np.float64)

def rbf_k(X, s=1.0):
    d2 = cdist(X, X, "sqeuclidean"); return np.exp(-d2 / (np.median(d2) * s + 1e-8))
def lap_k(X, s=1.0):
    d1 = cdist(X, X, "cityblock"); return np.exp(-d1 / (np.median(d1) * s + 1e-8))
def lin_k(X):
    K = X @ X.T; return K / (np.mean(np.diag(K)) + 1e-8)
def make_psd(K, floor=1e-4):
    K = 0.5 * (K + K.T); ev, ec = np.linalg.eigh(K)
    return (ec * np.maximum(ev, floor)) @ ec.T

K_c_expr = rbf_k(X_expr, 1.0)
K_cell_omics = 0.5 * (
    0.25 * lin_k(X_expr) + 0.30 * K_c_expr + 0.15 * lap_k(X_expr, 1.0)
    + 0.08 * rbf_k(X_cnv, 1.0) + 0.08 * rbf_k(X_mut, 1.0) + 0.14 * (X_tis @ X_tis.T)
)
K_cell_omics = K_cell_omics + K_cell_omics.T
fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
FP = drugs[fp_cols].values.astype(np.float64)
dot_fp = FP @ FP.T; n_fp = FP.sum(1)
K_d_tan = dot_fp / np.maximum(n_fp[:, None] + n_fp[None, :] - dot_fp, 1e-8)
K_drug_fp = 0.65 * K_d_tan + 0.35 * rbf_k(FP, 1.0); K_drug_fp = 0.5 * (K_drug_fp + K_drug_fp.T)

def corr_m(Mat, m_sh=18.0):
    Mm = ~np.isnan(Mat); mu = np.nan_to_num(np.nanmean(Mat, axis=0), nan=0.0)
    Yc = np.where(Mm, Mat - mu, 0.0)
    cnt = Mm.T.astype(float) @ Mm.astype(float)
    vi = (Yc ** 2).T @ Mm.astype(float)
    c = (Yc.T @ Yc) / np.sqrt(np.maximum(vi * vi.T, 1e-8)) * (cnt / (cnt + m_sh))
    np.fill_diagonal(c, 1.0)
    return np.nan_to_num(c, nan=0.0)

def solve_gp_mat(E_obs, terms, noise_mat, max_iter=80, tol=1e-5):
    M = ~np.isnan(E_obs); r_obs = np.where(M, E_obs, 0.0)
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
    rz = np.sum(r * z); bn = np.sqrt(np.sum(r_obs**2)) + 1e-12
    for _ in range(max_iter):
        Ap = np.where(M, mv(p) + noise_mat * p, 0.0); pAp = np.sum(p * Ap)
        if pAp <= 1e-20: break
        a = rz / pAp; x += a * p; r -= a * Ap
        if np.sqrt(np.sum(r*r)) / bn < tol: break
        z = inv_d * r; rzn = np.sum(r * z); p = z + (rzn / (rz + 1e-20)) * p; rz = rzn
    return mv(x)

def clean_cov_p(S, cp=1.35):
    ds = np.sqrt(np.maximum(np.diag(S), 1e-8)); C = S / (ds[:, None] * ds[None, :])
    C = np.sign(C) * (np.abs(C) ** cp); np.fill_diagonal(C, 1.0)
    return make_psd(C, 1e-4) * (ds[:, None] * ds[None, :])

def run_gp3_lab(R_obs):
    M = ~np.isnan(R_obs); mu = np.nan_to_num(np.nanmean(R_obs, 0), 0.0)
    Y0 = np.where(M, R_obs - mu, 0.0); cnt = M.T.astype(float) @ M.astype(float)
    S = make_psd((Y0.T @ Y0) / np.maximum(cnt, 1.0), 1e-3); S = 0.90 * S + 0.10 * np.diag(np.diag(S))
    for _ in range(9):
        Yt = np.where(M, R_obs, 0.0); Ca = np.zeros((P, P)); taus = np.ones(N)
        for i in range(N):
            O, U = np.where(M[i])[0], np.where(~M[i])[0]
            if len(O) == 0: continue
            cf = cho_factor(S[np.ix_(O, O)], lower=True, check_finite=False)
            do = R_obs[i, O] - mu[O]; so = cho_solve(cf, do, check_finite=False)
            taus[i] = (35.0 + len(O)) / (35.0 + float(do @ so))
            if len(U) > 0:
                Suo = S[np.ix_(U, O)]; W = cho_solve(cf, Suo.T, check_finite=False)
                Yt[i, U] = mu[U] + Suo @ so; Ca[np.ix_(U, U)] += S[np.ix_(U, U)] - Suo @ W
        mu = (taus[:, None] * Yt).sum(0) / taus.sum(); Yc = Yt - mu
        Sn = 0.5 * (((taus[:, None] * Yc).T @ Yc + Ca) / N + (((taus[:, None] * Yc).T @ Yc + Ca) / N).T)
        S = 0.90 * Sn + 0.10 * np.diag(np.diag(Sn))
    Sc = clean_cov_p(S, 1.35)
    Pm = R_obs.copy(); loo = np.full((N, P), np.nan)
    for i in range(N):
        O, U = np.where(M[i])[0], np.where(~M[i])[0]
        if len(O) == 0: continue
        cf = cho_factor(Sc[np.ix_(O, O)], lower=True, check_finite=False)
        zo = cho_solve(cf, R_obs[i, O] - mu[O], check_finite=False)
        Si = cho_solve(cf, np.eye(len(O)), check_finite=False)
        loo[i, O] = zo / np.maximum(np.diag(Si), 1e-8)
        if len(U) > 0: Pm[i, U] = mu[U] + Sc[np.ix_(U, O)] @ zo
    gm = np.nanmean(loo**2)
    dm = (np.nansum(loo**2, 0) + 25*gm) / (np.sum(~np.isnan(loo), 0) + 25)
    cm = (np.nansum(loo**2, 1) + 25*gm) / (np.sum(~np.isnan(loo), 1) + 25)
    wd = 1.0 / np.sqrt(np.maximum(dm, 0.05)); wd /= np.mean(wd)
    wc = 1.0 / np.sqrt(np.maximum(cm, 0.05)); wc /= np.mean(wc)
    Kd_cov = Sc / np.mean(np.diag(Sc)); mu_mat = np.broadcast_to(mu[None, :], (N, P))
    nmat = 0.09 * np.outer((cm / np.mean(cm)) ** 0.4, (dm / np.mean(dm)) ** 0.95)
    for ps in range(2):
        Yc = np.where(M, R_obs, Pm); Ywc, Ywd = Yc * wd[None, :], (Yc * wc[:, None]).T
        Ycd = Yc - Yc.mean(0, keepdims=True)
        Se = 0.92 * ((Ycd.T @ Ycd) / N) + 0.08 * np.diag(np.diag((Ycd.T @ Ycd) / N))
        Kd_e = clean_cov_p(Se, 1.35); Kd_e /= np.mean(np.diag(Kd_e))
        Kd_m = 0.65 * Kd_cov + 0.35 * Kd_e if ps > 0 else Kd_cov
        terms = [(0.75, None, Kd_m), (0.20, None, rbf_k(Ywd, 1.0)), (0.20, None, lap_k(Ywd, 1.0)),
                 (0.20, lin_k(Ywc), None), (0.20, rbf_k(Ywc, 1.0), None), (0.15, lap_k(Ywc, 1.0), None),
                 (0.26, K_cell_omics, None), (0.04, None, K_drug_fp)]
        Pm = mu_mat + solve_gp_mat(R_obs - mu_mat, terms, nmat, max_iter=150)
    return Pm

def build_mv_kernels(R_obs):
    M = ~np.isnan(R_obs)
    R_res = R_obs - np.nanmean(R_obs, axis=1, keepdims=True)
    Cd_raw = corr_m(R_obs, 15.0); Cd_res = corr_m(R_res, 15.0)
    Cc_res = corr_m(R_res.T, 20.0); Cc_raw = corr_m(R_obs.T, 20.0)
    Sd = 0.45 * np.maximum(Cd_raw, 0.0) + 0.45 * np.maximum(Cd_res, 0.0) + 0.10 * K_d_tan
    Sc = 0.45 * np.maximum(Cc_res, 0.0) + 0.25 * np.maximum(Cc_raw, 0.0) + 0.22 * K_c_expr + 0.08 * SAME_TIS
    Sd_sig = 0.5 * Cd_raw + 0.5 * Cd_res; Sc_sig = 0.65 * Cc_res + 0.35 * Cc_raw
    Hn = np.where(M, np.maximum(0.0, -R_obs - 0.8), 0.0)
    nd = np.sqrt((Hn**2).sum(0)) + 0.4; St_d = (Hn.T @ Hn) / (nd[:, None] * nd[None, :]); np.fill_diagonal(St_d, 1.0)
    nc = np.sqrt((Hn**2).sum(1)) + 0.4; St_c = (Hn @ Hn.T) / (nc[:, None] * nc[None, :]); np.fill_diagonal(St_c, 1.0)
    Hd = np.where(M, np.maximum(0.0, -R_obs - 1.5), 0.0)
    ndd = np.sqrt((Hd**2).sum(0)) + 0.3; Sdp_d = (Hd.T @ Hd) / (ndd[:, None] * ndd[None, :]); np.fill_diagonal(Sdp_d, 1.0)
    ncd = np.sqrt((Hd**2).sum(1)) + 0.3; Sdp_c = (Hd @ Hd.T) / (ncd[:, None] * ncd[None, :]); np.fill_diagonal(Sdp_c, 1.0)
    Kom_p = 0.70 * K_c_expr + 0.30 * SAME_TIS
    return {
        "Sc2": make_psd(Sc**2), "Sd2": make_psd(Sd**2),
        "Sc4": make_psd(Sc**4), "Sd4": make_psd(Sd**4),
        "Sc8": make_psd(Sc**8), "Sd8": make_psd(Sd**8),
        "Sc_s3": make_psd(np.sign(Sc_sig) * (np.abs(Sc_sig)**3)),
        "Sd_s3": make_psd(np.sign(Sd_sig) * (np.abs(Sd_sig)**3)),
        "St_c2": make_psd(St_c**2), "St_d2": make_psd(St_d**2),
        "St_c4": make_psd(St_c**4), "St_d4": make_psd(St_d**4),
        "Sdp_c2": make_psd(Sdp_c**2), "Sdp_d2": make_psd(Sdp_d**2),
        "Kom4": make_psd(Kom_p**4), "Kfp2": make_psd(K_d_tan**2),
    }

# Realistic Internal Lab: GP_v3 + Nonlinear Residual LGB strictly inside Tr_in (80% -> 20% Val_in!)
val_in_m = (folds_10 == 0) | (folds_10 == 1); tr_in_m = ~val_in_m
df_tr_in = train[tr_in_m].reset_index(drop=True); df_va_in = train[val_in_m].reset_index(drop=True)
y_tr_in, y_va_in = df_tr_in["target"].values, df_va_in["target"].values
R_tr_in = build_matrix(df_tr_in, N, P)
f_in = folds_10[tr_in_m] - 2
gp_in_oof = np.zeros(len(df_tr_in))
for fk in range(8):
    Pm = run_gp3_lab(build_matrix(df_tr_in[f_in != fk], N, P))
    mk = f_in == fk
    gp_in_oof[mk] = Pm[df_tr_in["kc_idx"].values[mk], df_tr_in["d_idx"].values[mk]]
P_in_f = run_gp3_lab(R_tr_in)
gp_in_val = P_in_f[df_va_in["kc_idx"].values, df_va_in["d_idx"].values]

# Fast nonlinear LGB residual corrector strictly on GP_in + drug_id + tissue_id + tail basis!
def quick_nl_feats(df_sub, gp_v_sub):
    return pd.DataFrame({
        "drug_id": df_sub["d_idx"].values.astype(np.int32),
        "tissue_id": tis_c[df_sub["kc_idx"].values].astype(np.int32),
        "gp": gp_v_sub, "gp_n15": np.minimum(gp_v_sub + 1.5, 0.0), "gp_sq": gp_v_sub * np.abs(gp_v_sub),
    })

X_in_tr = quick_nl_feats(df_tr_in, gp_in_oof); X_in_va = quick_nl_feats(df_va_in, gp_in_val)
nl_in_oof = np.zeros(len(df_tr_in)); nl_in_val = np.zeros(len(df_va_in))
for fk in range(8):
    tm, vm = f_in != fk, f_in == fk
    m = lgb.LGBMRegressor(n_estimators=1000, learning_rate=0.03, num_leaves=31, max_depth=6, min_child_samples=80,
                          reg_lambda=25.0, random_state=42+fk, n_jobs=6, verbose=-1)
    m.fit(X_in_tr.loc[tm], y_tr_in[tm] - gp_in_oof[tm], eval_set=[(X_in_tr.loc[vm], y_tr_in[vm] - gp_in_oof[vm])],
          categorical_feature=["drug_id", "tissue_id"], callbacks=[lgb.early_stopping(50, verbose=False)])
    nl_in_oof[vm] = gp_in_oof[vm] + m.predict(X_in_tr.loc[vm])
    nl_in_val += (gp_in_val + m.predict(X_in_va)) / 8.0

base_in_sc = rmse(y_va_in, nl_in_val)
print(f"  Realistic Lab (GP3 + Nonlin LGB, zero leak): Tr_in OOF={rmse(y_tr_in, nl_in_oof):.5f} | Val_in={base_in_sc:.5f}", flush=True)

df_ein = df_tr_in[["kc_idx", "d_idx"]].copy(); df_ein["e"] = y_tr_in - nl_in_oof
E_in_mat = build_matrix(df_ein, N, P, col="e")
kb_in = build_mv_kernels(R_tr_in)

mv_configs = [
    ("M0: Std 2D Kron (2,4,8) lam=3.5",          lambda k: [(0.3, k["Sc2"], k["Sd2"]), (0.6, k["Sc4"], k["Sd4"]), (0.6, k["Sc8"], k["Sd8"])], 3.5),
    ("M1: Std + Tail CoSens (St2+St4) lam=4.5",  lambda k: [(0.3, k["Sc2"], k["Sd2"]), (0.6, k["Sc4"], k["Sd4"]), (0.6, k["Sc8"], k["Sd8"]), (0.35, k["St_c2"], k["St_d2"]), (0.35, k["St_c4"], k["St_d4"])], 4.5),
    ("M2: Std + DeepTail (St2+St4+Sdp2) lam=5.0",lambda k: [(0.3, k["Sc2"], k["Sd2"]), (0.6, k["Sc4"], k["Sd4"]), (0.6, k["Sc8"], k["Sd8"]), (0.35, k["St_c2"], k["St_d2"]), (0.35, k["St_c4"], k["St_d4"]), (0.35, k["Sdp_c2"], k["Sdp_d2"])], 5.0),
    ("M3: Std + Tail + Omics(Kom4xSd4) lam=5.0", lambda k: [(0.3, k["Sc2"], k["Sd2"]), (0.6, k["Sc4"], k["Sd4"]), (0.6, k["Sc8"], k["Sd8"]), (0.35, k["St_c2"], k["St_d2"]), (0.35, k["St_c4"], k["St_d4"]), (0.25, k["Kom4"], k["Sd4"])], 5.0),
    ("M4: Full Multi-View (+Sig+FP) lam=6.0",    lambda k: [(0.3, k["Sc2"], k["Sd2"]), (0.6, k["Sc4"], k["Sd4"]), (0.6, k["Sc8"], k["Sd8"]), (0.35, k["St_c2"], k["St_d2"]), (0.35, k["St_c4"], k["St_d4"]), (0.30, k["Sdp_c2"], k["Sdp_d2"]), (0.25, k["Sc_s3"], k["Sd_s3"]), (0.20, k["Kom4"], k["Sd4"]), (0.20, k["Sc4"], k["Kfp2"])], 6.0),
    ("M5: Full Multi-View Tight lam=4.5",        lambda k: [(0.3, k["Sc2"], k["Sd2"]), (0.6, k["Sc4"], k["Sd4"]), (0.6, k["Sc8"], k["Sd8"]), (0.35, k["St_c2"], k["St_d2"]), (0.35, k["St_c4"], k["St_d4"]), (0.30, k["Sdp_c2"], k["Sdp_d2"]), (0.25, k["Sc_s3"], k["Sd_s3"]), (0.20, k["Kom4"], k["Sd4"]), (0.20, k["Sc4"], k["Kfp2"])], 4.5),
]

best_in = 999.0; best_mv = None
for mname, tfn, lam in mv_configs:
    Pe = solve_gp_mat(E_in_mat, tfn(kb_in), lam * np.ones((N, P)), max_iter=70)
    sc = rmse(y_va_in, nl_in_val + Pe[df_va_in["kc_idx"].values, df_va_in["d_idx"].values])
    print(f"    {mname:44s}: Val_in = {sc:.5f} (gain={sc-base_in_sc:+.5f})", flush=True)
    if sc < best_in:
        best_in, best_mv = sc, (mname, tfn, lam)

# =====================================================================
# 5. HONEST ONE-SHOT EVALUATION ON UNTOUCHED VALID.CSV!
# =====================================================================
print(f"\n=== 5. FINAL HONEST EVALUATION ON UNTOUCHED valid.csv (train.csv ONLY!) ===", flush=True)
kb_f = build_mv_kernels(R_full)

for tag, po, pv in [("Level-3 Nested-OOF Champion", p_l3_oof, p_l3_val), ("Level-3 Balanced 4-Family", bal_o, bal_v)]:
    df_ef = train[["kc_idx", "d_idx"]].copy(); df_ef["e"] = y_tr - po
    E_full = build_matrix(df_ef, N, P, col="e")
    print(f"\n  Base [{tag}]: OOF={rmse(y_tr, po):.5f} | Valid={rmse(y_va, pv):.5f}", flush=True)
    for mname, tfn, lam in mv_configs:
        Pe_f = solve_gp_mat(E_full, tfn(kb_f), (lam * 1.35) * np.ones((N, P)), max_iter=70)
        p_final = pv + Pe_f[va_c, va_d]
        vsc = rmse(y_va, p_final)
        mark = "  <-- Val_in SELECTED WINNER!" if mname == best_mv[0] else ""
        print(f"    + {mname:42s}: Valid = {vsc:.5f} (gain={vsc-rmse(y_va,pv):+.5f}){mark}", flush=True)
        if tag == "Level-3 Nested-OOF Champion" and mname == best_mv[0]:
            champ_oof, champ_val, champ_meta = po, p_final, {
                "l3_oof": rmse(y_tr, po), "l3_valid": rmse(y_va, pv),
                "stage2_winner": mname, "final_valid": vsc,
                "family_weights": dict(zip(fam_names, [float(x) for x in w_l3])),
            }
        if tag == "Level-3 Balanced 4-Family" and mname == best_mv[0]:
            bal_final_val = p_final

save_preds("final_champion", champ_oof, champ_val, champ_meta)
save_preds("final_champion_balanced", bal_o, bal_final_val, {"oof": rmse(y_tr, bal_o), "valid": rmse(y_va, bal_final_val)})

# Final Error Breakdown & Audit
res_f = y_va - champ_val
print(f"\n=== 6. FINAL CHAMPION VERIFIED AUDIT (Valid RMSE = {rmse(y_va, champ_val):.5f}) ===", flush=True)
print(f"  NaNs: {np.isnan(champ_val).sum()} | Min={champ_val.min():.3f} | Max={champ_val.max():.3f} | MeanBias={res_f.mean():+.5f}", flush=True)
for lo, hi in [(-10, -2.5), (-2.5, -1.5), (-1.5, -0.5), (-0.5, 0.5), (0.5, 1.5), (1.5, 10)]:
    mv = (champ_val >= lo) & (champ_val < hi)
    if mv.sum() > 10:
        print(f"  Pred [{lo:+4.1f}, {hi:+4.1f}): n={mv.sum():5d} | bias={res_f[mv].mean():+.4f} | RMSE={np.sqrt(np.mean(res_f[mv]**2)):.4f}", flush=True)
print(f"\nTotal runtime: {time.time()-t0_all:.1f}s", flush=True)
