import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

PROJECT_DIR = r"C:\Users\17507\.gemini\antigravity\scratch\cs3308-drug-response"
sys.path.insert(0, os.path.join(PROJECT_DIR, "py_pkgs"))
sys.path.insert(0, PROJECT_DIR)

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
from src.utils import load_data, get_known_cell_folds, get_cell_blind_folds, build_matrix, rmse, save_preds

data = load_data()
train = data["train"]
valid = data["valid"]
kcells = data["kcells"]
drugs = data["drugs"]

N_CELLS = len(data["known_cell_ids"])
N_DRUGS = len(data["drug_ids"])
y_train = train["target"].values.astype(np.float64)
y_valid = valid["target"].values.astype(np.float64)
tr_c, tr_d = train["kc_idx"].values, train["d_idx"].values
va_c, va_d = valid["kc_idx"].values, valid["d_idx"].values
folds = get_known_cell_folds(train, n_splits=5, seed=42)
blind_folds = get_cell_blind_folds(train, n_splits=5)
R_full = build_matrix(train, N_CELLS, N_DRUGS)

# =====================================================================
# 1. Build Multi-Scale Cell Omics & Drug Fingerprint Kernels
# =====================================================================
expr_cols = [c for c in kcells.columns if c.startswith("expr_")]
cnv_cols = [c for c in kcells.columns if c.startswith("cnv_")]
mut_cols = [c for c in kcells.columns if c.startswith("mut_")]

def norm_block(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    return Xc / (np.sqrt(np.mean(np.sum(Xc**2, axis=1))) + 1e-8)

X_expr = norm_block(kcells[expr_cols].values.astype(np.float64))
X_cnv = norm_block(kcells[cnv_cols].values.astype(np.float64))
X_mut = norm_block(kcells[mut_cols].values.astype(np.float64))
X_tis = pd.get_dummies(kcells["tissue_id"], dtype=np.float64).values

# Also top-PC emphasized expr (first 32 PCs have much higher SNR!)
X_expr_top32 = norm_block(kcells[expr_cols[:32]].values.astype(np.float64))
X_expr_std = (kcells[expr_cols].values - kcells[expr_cols].values.mean(0)) / (kcells[expr_cols].values.std(0) + 1e-8)
X_expr_std = norm_block(X_expr_std)

def rbf_k(X, scale=1.0):
    d2 = cdist(X, X, metric="sqeuclidean")
    return np.exp(-d2 / (np.median(d2) * scale + 1e-8))

def lap_k(X, scale=1.0):
    d1 = cdist(X, X, metric="cityblock")
    return np.exp(-d1 / (np.median(d1) * scale + 1e-8))

def lin_k(X):
    K = X @ X.T
    return K / (np.mean(np.diag(K)) + 1e-8)

def poly2_k(X, c0=1.0):
    K = (lin_k(X) + c0) ** 2
    return K / (np.mean(np.diag(K)) + 1e-8)

def cos_pow_k(X, power=2.0):
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    C = Xn @ Xn.T
    Cp = np.sign(C) * (np.abs(C) ** power)
    np.fill_diagonal(Cp, 1.0)
    ev, ec = np.linalg.eigh(Cp)
    return (ec * np.maximum(ev, 1e-4)) @ ec.T

def knn_local_kernel(K_sim, k_top=15, floor=1e-4):
    """Build symmetric PSD localized top-K neighborhood kernel from similarity matrix."""
    N = K_sim.shape[0]
    S = K_sim.copy()
    np.fill_diagonal(S, -1e9)
    mask = np.zeros_like(S, dtype=np.float64)
    top_idx = np.argpartition(S, -k_top, axis=1)[:, -k_top:]
    rows = np.arange(N)[:, None]
    mask[rows, top_idx] = 1.0
    # Symmetrize
    A = np.maximum(mask, mask.T) * np.maximum(K_sim, 0.0)
    np.fill_diagonal(A, 1.0)
    ev, ec = np.linalg.eigh(A)
    A_psd = (ec * np.maximum(ev, floor)) @ ec.T
    d = np.sqrt(np.maximum(np.diag(A_psd), 1e-8))
    return A_psd / (d[:, None] * d[None, :])

# Test Cell-Blind Omics Multi-Kernel Ridge on 5-fold GroupKFold FIRST!
print("=== 0. OPTIMIZING CELL-OMICS KERNEL ON CELL-BLIND 5F CV (NEW_CELL!) ===", flush=True)
K_om_parts = {
    "expr_lin": lin_k(X_expr),
    "expr_rbf1": rbf_k(X_expr, 1.0),
    "expr_rbf04": rbf_k(X_expr, 0.4),
    "expr_lap1": lap_k(X_expr, 1.0),
    "expr_poly2": poly2_k(X_expr, 1.0),
    "expr_top32_rbf": rbf_k(X_expr_top32, 0.8),
    "expr_std_rbf": rbf_k(X_expr_std, 1.0),
    "cnv_lin": lin_k(X_cnv),
    "cnv_rbf": rbf_k(X_cnv, 1.0),
    "mut_lin": lin_k(X_mut),
    "mut_rbf": rbf_k(X_mut, 1.0),
    "tis": X_tis @ X_tis.T,
}

def eval_cell_blind_krr(K_mat, lam=1.0):
    oof = np.zeros(len(train))
    for f in range(5):
        tr_m = blind_folds != f
        va_m = blind_folds == f
        R_tr = build_matrix(train[tr_m], N_CELLS, N_DRUGS)
        M_tr = ~np.isnan(R_tr)
        # Predict per drug
        P_mat = np.zeros((N_CELLS, N_DRUGS))
        va_cells = np.unique(tr_c[va_m])
        for d in range(N_DRUGS):
            obs = np.where(M_tr[:, d])[0]
            mu_d = R_tr[obs, d].mean()
            K_oo = K_mat[np.ix_(obs, obs)] + lam * np.eye(len(obs))
            cf = cho_factor(K_oo, lower=True, check_finite=False)
            alpha = cho_solve(cf, R_tr[obs, d] - mu_d, check_finite=False)
            P_mat[va_cells, d] = mu_d + K_mat[np.ix_(va_cells, obs)] @ alpha
        oof[va_m] = P_mat[tr_c[va_m], tr_d[va_m]]
    return rmse(y_train, oof)

# Check individual omics kernels on cell-blind!
for kname, Km in K_om_parts.items():
    sc = eval_cell_blind_krr(Km, lam=1.5)
    print(f"  Cell-Blind single kernel {kname:15s}: RMSE = {sc:.5f}", flush=True)

# Combine strong omics kernels
K_cell_omics_v2 = (
    0.20 * K_om_parts["expr_lin"]
    + 0.25 * K_om_parts["expr_rbf1"]
    + 0.12 * K_om_parts["expr_rbf04"]
    + 0.15 * K_om_parts["expr_lap1"]
    + 0.10 * K_om_parts["expr_std_rbf"]
    + 0.05 * K_om_parts["cnv_rbf"]
    + 0.05 * K_om_parts["mut_rbf"]
    + 0.08 * K_om_parts["tis"]
)
K_cell_omics_v2 = 0.5 * (K_cell_omics_v2 + K_cell_omics_v2.T)
for lam in [0.3, 0.5, 0.8, 1.2, 2.0]:
    print(f"  Cell-Blind Multi-Kernel Omics v2 (lam={lam:.1f}): RMSE = {eval_cell_blind_krr(K_cell_omics_v2, lam=lam):.5f}", flush=True)

# Drug fingerprint kernels
fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
FP = drugs[fp_cols].values.astype(np.float64)
dot_fp = FP @ FP.T
n_fp = FP.sum(axis=1)
K_tanimoto = dot_fp / np.maximum(n_fp[:, None] + n_fp[None, :] - dot_fp, 1e-8)
K_drug_fp = 0.65 * K_tanimoto + 0.35 * rbf_k(FP, 1.0)
K_drug_fp = 0.5 * (K_drug_fp + K_drug_fp.T)


# =====================================================================
# 2. Core EM & GP Helpers
# =====================================================================
def fit_student_t_em(R_obs, em_shrink=0.10, n_iter=18, nu=35.0):
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    mu = np.nan_to_num(np.nanmean(R_obs, axis=0), nan=0.0)
    Y0 = np.where(M, R_obs - mu, 0.0)
    C_cnt = M.T.astype(np.float64) @ M.astype(np.float64)
    Sigma = (Y0.T @ Y0) / np.maximum(C_cnt, 1.0)
    Sigma = 0.5 * (Sigma + Sigma.T)
    ev, ec = np.linalg.eigh(Sigma)
    Sigma = (ec * np.maximum(ev, 1e-3)) @ ec.T
    Sigma = (1.0 - em_shrink) * Sigma + em_shrink * np.diag(np.diag(Sigma))
    obs_list = [np.where(M[i])[0] for i in range(N)]
    mis_list = [np.where(~M[i])[0] for i in range(N)]
    for _ in range(n_iter):
        Y_tilde = np.where(M, R_obs, 0.0)
        C_accum = np.zeros((P, P), dtype=np.float64)
        taus = np.ones(N, dtype=np.float64)
        for i in range(N):
            O = obs_list[i]
            U = mis_list[i]
            if len(O) == 0: continue
            S_oo = Sigma[np.ix_(O, O)]
            cf = cho_factor(S_oo, lower=True, check_finite=False)
            diff_o = R_obs[i, O] - mu[O]
            sol_o = cho_solve(cf, diff_o, check_finite=False)
            if nu is not None:
                maha = float(diff_o @ sol_o)
                taus[i] = (nu + len(O)) / (nu + maha)
            if len(U) > 0:
                S_uo = Sigma[np.ix_(U, O)]
                W = cho_solve(cf, S_uo.T, check_finite=False)
                Y_tilde[i, U] = mu[U] + S_uo @ sol_o
                C_accum[np.ix_(U, U)] += (Sigma[np.ix_(U, U)] - S_uo @ W)
        mu = (taus[:, None] * Y_tilde).sum(axis=0) / taus.sum()
        Yc = Y_tilde - mu
        S_new = ((taus[:, None] * Yc).T @ Yc + C_accum) / N
        S_new = 0.5 * (S_new + S_new.T)
        Sigma = (1.0 - em_shrink) * S_new + em_shrink * np.diag(np.diag(S_new))
    return mu, Sigma, Y_tilde


def clean_cov_power(Sigma, corr_power=1.35):
    d_std = np.sqrt(np.maximum(np.diag(Sigma), 1e-8))
    C = Sigma / (d_std[:, None] * d_std[None, :])
    C = np.sign(C) * (np.abs(C) ** corr_power)
    np.fill_diagonal(C, 1.0)
    ev, ec = np.linalg.eigh(C)
    C = (ec * np.maximum(ev, 1e-4)) @ ec.T
    S = C * (d_std[:, None] * d_std[None, :])
    return 0.5 * (S + S.T)


def exact_loo_and_pred(R_obs, mu, S):
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    P_hat = R_obs.copy()
    loo_err = np.full((N, P), np.nan, dtype=np.float64)
    for i in range(N):
        O = np.where(M[i])[0]
        U = np.where(~M[i])[0]
        if len(O) == 0: continue
        S_oo = S[np.ix_(O, O)]
        cf = cho_factor(S_oo, lower=True, check_finite=False)
        diff_o = R_obs[i, O] - mu[O]
        z_o = cho_solve(cf, diff_o, check_finite=False)
        S_oo_inv = cho_solve(cf, np.eye(len(O)), check_finite=False)
        p_diag = np.maximum(np.diag(S_oo_inv), 1e-8)
        loo_err[i, O] = z_o / p_diag
        if len(U) > 0:
            P_hat[i, U] = mu[U] + S[np.ix_(U, O)] @ z_o
    return P_hat, loo_err


def solve_gp(R_obs, mu_mat, terms, noise_mat, max_iter=200, tol=1e-6):
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    r_obs = np.where(M, R_obs - mu_mat, 0.0)

    def matvec_full(V_mat):
        out = np.zeros((N, P), dtype=np.float64)
        for w, Kc, Kd in terms:
            if w <= 1e-9: continue
            if Kc is None:
                out += w * (V_mat @ Kd.T)
            elif Kd is None:
                out += w * (Kc @ V_mat)
            else:
                out += w * ((Kc @ V_mat) @ Kd.T)
        return out

    diag_K = np.zeros((N, P), dtype=np.float64)
    for w, Kc, Kd in terms:
        if w <= 1e-9: continue
        dc = np.ones(N) if Kc is None else np.diag(Kc)
        dd = np.ones(P) if Kd is None else np.diag(Kd)
        diag_K += w * np.outer(dc, dd)
    inv_diag = np.where(M, 1.0 / (diag_K + noise_mat), 0.0)

    x = np.zeros((N, P), dtype=np.float64)
    r = r_obs.copy()
    z = inv_diag * r
    p = z.copy()
    rz_old = np.sum(r * z)
    b_norm = np.sqrt(np.sum(r_obs * r_obs)) + 1e-12

    for it in range(max_iter):
        Ap = np.where(M, matvec_full(p) + noise_mat * p, 0.0)
        pAp = np.sum(p * Ap)
        if pAp <= 1e-20: break
        alpha = rz_old / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        if np.sqrt(np.sum(r * r)) / b_norm < tol: break
        z = inv_diag * r
        rz_new = np.sum(r * z)
        p = z + (rz_new / (rz_old + 1e-20)) * p
        rz_old = rz_new
    return mu_mat + matvec_full(x), it + 1


# =====================================================================
# 3. Precompute Clean Student-t EM & Rich Multi-Scale Kernel Bank!
# =====================================================================
print("\n=== 1. FITTING STAGE-1 EM & MULTI-SCALE KERNEL BANK ===", flush=True)
t0 = time.time()
fold_em = []
for f in range(5):
    R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
    mu_k, S_k, Yf_k = fit_student_t_em(R_tr, em_shrink=0.10, n_iter=18, nu=35.0)
    Sc_k = clean_cov_power(S_k, corr_power=1.35)
    P_k, loo_k = exact_loo_and_pred(R_tr, mu_k, Sc_k)
    fold_em.append((R_tr, mu_k, S_k, P_k, loo_k))
mu_f, S_f, Yf_f = fit_student_t_em(R_full, em_shrink=0.10, n_iter=18, nu=35.0)
Sc_f = clean_cov_power(S_f, corr_power=1.35)
P_f0, loo_f0 = exact_loo_and_pred(R_full, mu_f, Sc_f)
print(f"Stage-1 EM done in {time.time()-t0:.1f}s", flush=True)


def build_rich_kernel_bank(R_obs, mu_k, S_k, P_init, loo_err):
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    global_mse = np.nanmean(loo_err ** 2)
    d_cnt = np.sum(~np.isnan(loo_err), axis=0)
    c_cnt = np.sum(~np.isnan(loo_err), axis=1)
    d_mse = (np.nansum(loo_err ** 2, axis=0) + 25.0 * global_mse) / (d_cnt + 25.0)
    c_mse = (np.nansum(loo_err ** 2, axis=1) + 25.0 * global_mse) / (c_cnt + 25.0)
    psi_rel = d_mse / np.mean(d_mse)
    tau_rel = c_mse / np.mean(c_mse)

    Y_clean = np.where(M, R_obs, P_init)
    # Also cell-mean-centered version!
    c_m = Y_clean.mean(axis=1, keepdims=True)
    Y_res = Y_clean - c_m

    w_d = 1.0 / np.sqrt(np.maximum(d_mse, 0.05))
    w_d /= np.mean(w_d)
    w_c = 1.0 / np.sqrt(np.maximum(c_mse, 0.05))
    w_c /= np.mean(w_c)

    Yw_c = Y_clean * w_d[None, :]
    Yw_c_res = Y_res * w_d[None, :]
    Yw_d = (Y_clean * w_c[:, None]).T
    Yw_d_res = (Y_res * w_c[:, None]).T

    # Drug kernels: multi-scale cov, sharp/med RBF, sharp/med Lap, residual-space RBF, top-K local!
    Kd_cov135 = clean_cov_power(S_k, corr_power=1.35)
    Kd_cov135 /= np.mean(np.diag(Kd_cov135))
    Kd_cov100 = S_k / np.mean(np.diag(S_k))

    # Empirical cov from cleaner Y_clean
    Yc_d = Y_clean - Y_clean.mean(axis=0, keepdims=True)
    S_emp = 0.92 * ((Yc_d.T @ Yc_d) / N) + 0.08 * np.diag(np.diag((Yc_d.T @ Yc_d) / N))
    Kd_emp135 = clean_cov_power(S_emp, corr_power=1.35)
    Kd_emp135 /= np.mean(np.diag(Kd_emp135))

    Kd_rbf_med = rbf_k(Yw_d, 1.0)
    Kd_rbf_sharp = rbf_k(Yw_d, 0.35)
    Kd_lap_med = lap_k(Yw_d, 1.0)
    Kd_lap_sharp = lap_k(Yw_d, 0.40)
    Kd_res_rbf = rbf_k(Yw_d_res, 0.50)
    Kd_res_lap = lap_k(Yw_d_res, 0.50)
    Kd_knn = knn_local_kernel(Kd_rbf_sharp, k_top=12)

    # Cell kernels: multi-scale lin, sharp/med RBF, sharp/med Lap, residual-space RBF/Lap, top-K local!
    Kc_lin = lin_k(Yw_c)
    Kc_rbf_med = rbf_k(Yw_c, 1.0)
    Kc_rbf_sharp = rbf_k(Yw_c, 0.35)
    Kc_lap_med = lap_k(Yw_c, 1.0)
    Kc_lap_sharp = lap_k(Yw_c, 0.40)
    Kc_res_rbf = rbf_k(Yw_c_res, 0.50)
    Kc_res_lap = lap_k(Yw_c_res, 0.50)
    Kc_knn = knn_local_kernel(Kc_rbf_sharp, k_top=20)

    # Spectral-norm normalized multi-task omics x drug kernel!
    def norm_spec(K):
        ev = np.linalg.eigvalsh(K)
        return K / (np.max(ev) + 1e-8)

    Kom_spec = norm_spec(K_cell_omics_v2)
    Kd_spec = norm_spec(Kd_cov135)

    return {
        "Kd_cov135": Kd_cov135, "Kd_cov100": Kd_cov100, "Kd_emp135": Kd_emp135,
        "Kd_rbf_med": Kd_rbf_med, "Kd_rbf_sharp": Kd_rbf_sharp,
        "Kd_lap_med": Kd_lap_med, "Kd_lap_sharp": Kd_lap_sharp,
        "Kd_res_rbf": Kd_res_rbf, "Kd_res_lap": Kd_res_lap, "Kd_knn": Kd_knn,
        "Kc_lin": Kc_lin, "Kc_rbf_med": Kc_rbf_med, "Kc_rbf_sharp": Kc_rbf_sharp,
        "Kc_lap_med": Kc_lap_med, "Kc_lap_sharp": Kc_lap_sharp,
        "Kc_res_rbf": Kc_res_rbf, "Kc_res_lap": Kc_res_lap, "Kc_knn": Kc_knn,
        "Kom_spec": Kom_spec, "Kd_spec": Kd_spec,
        "psi_rel": psi_rel, "tau_rel": tau_rel,
    }


def run_gp_bank(bank_folds, bank_full, params):
    """Evaluate a parameter vector on 5F OOF and Valid."""
    (w_cov, w_emp, w_drbf_m, w_drbf_s, w_dlap_m, w_dlap_s, w_dres, w_dknn,
     w_clin, w_crbf_m, w_crbf_s, w_clap_m, w_clap_s, w_cres, w_cknn,
     w_om, w_fp, w_mt_omd, noise0, ap, bt) = params

    def make_terms(kb):
        return [
            (w_cov, None, kb["Kd_cov135"]),
            (w_emp, None, kb["Kd_emp135"]),
            (w_drbf_m, None, kb["Kd_rbf_med"]),
            (w_drbf_s, None, kb["Kd_rbf_sharp"]),
            (w_dlap_m, None, kb["Kd_lap_med"]),
            (w_dlap_s, None, kb["Kd_lap_sharp"]),
            (w_dres, None, 0.5 * kb["Kd_res_rbf"] + 0.5 * kb["Kd_res_lap"]),
            (w_dknn, None, kb["Kd_knn"]),
            (w_clin, kb["Kc_lin"], None),
            (w_crbf_m, kb["Kc_rbf_med"], None),
            (w_crbf_s, kb["Kc_rbf_sharp"], None),
            (w_clap_m, kb["Kc_lap_med"], None),
            (w_clap_s, kb["Kc_lap_sharp"], None),
            (w_cres, 0.5 * kb["Kc_res_rbf"] + 0.5 * kb["Kc_res_lap"], None),
            (w_cknn, kb["Kc_knn"], None),
            (w_om, K_cell_omics_v2, None),
            (w_fp, None, K_drug_fp),
            (w_mt_omd, kb["Kom_spec"], kb["Kd_spec"]),
        ]

    oof = np.zeros(len(train))
    mats_f = []
    for f in range(5):
        R_tr, mu_k, _, _, _ = fold_em[f]
        kb = bank_folds[f]
        nmat = noise0 * np.outer(kb["tau_rel"] ** bt, kb["psi_rel"] ** ap)
        P_mat, _ = solve_gp(R_tr, np.broadcast_to(mu_k[None, :], (N_CELLS, N_DRUGS)), make_terms(kb), nmat, max_iter=180)
        mats_f.append(P_mat)
        m = folds == f
        oof[m] = P_mat[tr_c[m], tr_d[m]]

    nmat_f = noise0 * np.outer(bank_full["tau_rel"] ** bt, bank_full["psi_rel"] ** ap)
    P_full_mat, itf = solve_gp(R_full, np.broadcast_to(mu_f[None, :], (N_CELLS, N_DRUGS)), make_terms(bank_full), nmat_f, max_iter=180)
    val = P_full_mat[va_c, va_d]
    return oof, val, mats_f, P_full_mat, itf


print("\n=== 2. TESTING MULTI-SCALE SHARP, RESIDUAL-SPACE, kNN & MULTI-TASK GP ===", flush=True)
t0 = time.time()
bank1_folds = [build_rich_kernel_bank(*fold_em[f]) for f in range(5)]
bank1_full = build_rich_kernel_bank(R_full, mu_f, S_f, P_f0, loo_f0)
print(f"Kernel banks built in {time.time()-t0:.1f}s", flush=True)

# Sweep distinct multi-scale hypotheses!
gp_trials = [
    ("T1: Med-scale baseline",       (0.75, 0.00, 0.20, 0.00, 0.20, 0.00, 0.00, 0.00,  0.20, 0.20, 0.00, 0.15, 0.00, 0.00, 0.00,  0.25, 0.04, 0.00,  0.09, 0.9, 0.4)),
    ("T2: + Sharp RBF/Lap",          (0.60, 0.00, 0.15, 0.25, 0.15, 0.25, 0.00, 0.00,  0.15, 0.15, 0.25, 0.10, 0.25, 0.00, 0.00,  0.28, 0.04, 0.00,  0.10, 0.9, 0.4)),
    ("T3: + Residual-Space RBF/Lap", (0.55, 0.00, 0.12, 0.20, 0.12, 0.20, 0.30, 0.00,  0.15, 0.12, 0.20, 0.10, 0.20, 0.30, 0.00,  0.28, 0.04, 0.00,  0.11, 0.9, 0.4)),
    ("T4: + Local Top-K kNN",        (0.50, 0.00, 0.10, 0.20, 0.10, 0.20, 0.25, 0.25,  0.12, 0.10, 0.20, 0.10, 0.20, 0.25, 0.25,  0.28, 0.04, 0.00,  0.12, 0.9, 0.4)),
    ("T5: + MultiTask Omics x Drug", (0.50, 0.00, 0.10, 0.20, 0.10, 0.20, 0.25, 0.20,  0.12, 0.10, 0.20, 0.10, 0.20, 0.25, 0.20,  0.25, 0.04, 1.50,  0.12, 0.9, 0.4)),
    ("T6: Ultra-Local Sharp + Res",  (0.35, 0.15, 0.05, 0.30, 0.05, 0.30, 0.35, 0.25,  0.08, 0.05, 0.30, 0.05, 0.30, 0.35, 0.25,  0.30, 0.04, 1.00,  0.12, 1.0, 0.4)),
    ("T7: Ultra-Local Tight Noise",  (0.35, 0.15, 0.05, 0.30, 0.05, 0.30, 0.35, 0.25,  0.08, 0.05, 0.30, 0.05, 0.30, 0.35, 0.25,  0.30, 0.04, 1.00,  0.07, 1.0, 0.4)),
    ("T8: Pure Res-Space + Sharp",   (0.20, 0.00, 0.00, 0.35, 0.00, 0.35, 0.45, 0.30,  0.05, 0.00, 0.35, 0.00, 0.35, 0.45, 0.30,  0.35, 0.05, 1.00,  0.12, 1.0, 0.4)),
]

best_sc = 999.0
best_t = None
best_mats_f = None
best_mat_full = None
for tname, prm in gp_trials:
    t0 = time.time()
    oof, val, mf, mfull, itf = run_gp_bank(bank1_folds, bank1_full, prm)
    sc = rmse(y_train, oof)
    print(f"  {tname:30s}: OOF={sc:.5f}, Valid={rmse(y_valid, val):.5f} (it={itf}, {time.time()-t0:.1f}s)", flush=True)
    if sc < best_sc:
        best_sc = sc
        best_t = (tname, prm, oof, val)
        best_mats_f = mf
        best_mat_full = mfull

# =====================================================================
# 4. PASS-2 & PASS-3 ITERATIVE REFINEMENT (Rebuild Multi-Scale Kernels from Best Pass-1!)
# =====================================================================
print("\n=== 3. PASS-2 & PASS-3 ITERATIVE MULTI-SCALE KERNEL REFINEMENT ===", flush=True)
cur_mf = best_mats_f
cur_mfull = best_mat_full
best_prm = best_t[1]

for pass_id in [2, 3]:
    t0 = time.time()
    b_folds = [build_rich_kernel_bank(fold_em[f][0], fold_em[f][1], fold_em[f][2], cur_mf[f], fold_em[f][4]) for f in range(5)]
    b_full = build_rich_kernel_bank(R_full, mu_f, S_f, cur_mfull, loo_f0)
    # Test best_prm AND a higher-emp-weight variant on the cleaner pass matrix!
    for emp_w, tag in [(best_prm[1], "same_w"), (0.35, "more_emp")]:
        prm2 = list(best_prm)
        prm2[1] = emp_w
        oof, val, mf, mfull, itf = run_gp_bank(b_folds, b_full, tuple(prm2))
        sc = rmse(y_train, oof)
        print(f"  Pass-{pass_id} ({tag:8s}): OOF={sc:.5f}, Valid={rmse(y_valid, val):.5f} (it={itf}, {time.time()-t0:.1f}s)", flush=True)
        if emp_w == 0.35:
            cur_mf, cur_mfull = mf, mfull
            save_preds(f"m19_gp_v3_pass{pass_id}", oof, val, {"oof": sc, "valid": rmse(y_valid, val)})

# Also save the Pure Sharp/Residual/kNN variant T8 on Pass-2 for maximum diversity!
oof_t8, val_t8, _, _, _ = run_gp_bank(b_folds, b_full, gp_trials[-1][1])
print(f"  Pass-3 Pure Sharp+Res+kNN: OOF={rmse(y_train, oof_t8):.5f}, Valid={rmse(y_valid, val_t8):.5f}", flush=True)
save_preds("m20_gp_v3_sharp_knn", oof_t8, val_t8, {"oof": rmse(y_train, oof_t8), "valid": rmse(y_valid, val_t8)})

# Save Pass-3 completed matrices for downstream neural/GBDT/ensemble use!
np.savez_compressed(
    os.path.join(PROJECT_DIR, "predictions", "gp_v3_matrices.npz"),
    P_full=cur_mfull,
    P_folds=np.stack(cur_mf, axis=0),
)
print("Saved Pass-3 GP matrices!", flush=True)
