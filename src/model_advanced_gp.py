import os
import time
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse, save_preds

data = load_data()
train = data["train"]
valid = data["valid"]
kcells = data["kcells"]
drugs = data["drugs"]

N_CELLS = len(data["known_cell_ids"])
N_DRUGS = len(data["drug_ids"])
y_train = train["target"].values
y_valid = valid["target"].values
tr_c, tr_d = train["kc_idx"].values, train["d_idx"].values
va_c, va_d = valid["kc_idx"].values, valid["d_idx"].values
folds = get_known_cell_folds(train, n_splits=5, seed=42)
R_full = build_matrix(train, N_CELLS, N_DRUGS)

# =====================================================================
# Build Cell Omics & Drug Fingerprint Kernels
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

def rbf_k(X, scale=1.0):
    d2 = cdist(X, X, metric="sqeuclidean")
    return np.exp(-d2 / (np.median(d2) * scale + 1e-8))

def lap_k(X, scale=1.0):
    d1 = cdist(X, X, metric="cityblock")
    return np.exp(-d1 / (np.median(d1) * scale + 1e-8))

def lin_k(X):
    K = X @ X.T
    return K / (np.mean(np.diag(K)) + 1e-8)

K_expr_lin = lin_k(X_expr)
K_expr_rbf = rbf_k(X_expr, 1.0)
K_expr_lap = lap_k(X_expr, 1.0)
K_cnv_lin = lin_k(X_cnv)
K_mut_lin = lin_k(X_mut)
K_tis = X_tis @ X_tis.T

K_cell_omics = (
    0.35 * K_expr_lin
    + 0.25 * K_expr_rbf
    + 0.15 * K_expr_lap
    + 0.08 * K_cnv_lin
    + 0.07 * K_mut_lin
    + 0.10 * K_tis
)
K_cell_omics = 0.5 * (K_cell_omics + K_cell_omics.T)

fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
FP = drugs[fp_cols].values.astype(np.float64)
dot_fp = FP @ FP.T
n_fp = FP.sum(axis=1)
K_tanimoto = dot_fp / np.maximum(n_fp[:, None] + n_fp[None, :] - dot_fp, 1e-8)
K_fp_rbf = rbf_k(FP, 1.0)
K_drug_fp = 0.6 * K_tanimoto + 0.4 * K_fp_rbf
K_drug_fp = 0.5 * (K_drug_fp + K_drug_fp.T)


# =====================================================================
# Core Student-t EM with Optional Sample-Size Adaptive Shrinkage + Exact LOO!
# =====================================================================
def fit_student_t_em(R_obs, em_shrink=0.10, n_iter=18, nu=30.0, adaptive_m=0.0, fp_prior=0.0):
    """
    Fits Student-t EM covariance (P x P) on R_obs (N x P).
    If adaptive_m > 0, applies sample-size-aware shrinkage based on pairwise observed count n_jk!
    """
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    mu = np.nan_to_num(np.nanmean(R_obs, axis=0), nan=0.0)
    Y0 = np.where(M, R_obs - mu, 0.0)
    C_cnt = M.T.astype(np.float64) @ M.astype(np.float64)
    # Pairwise empirical Bayes weight
    if adaptive_m > 0:
        W_eb = C_cnt / (C_cnt + adaptive_m)
        np.fill_diagonal(W_eb, 1.0)
    else:
        W_eb = None

    Sigma = (Y0.T @ Y0) / np.maximum(C_cnt, 1.0)
    if W_eb is not None:
        Sigma = Sigma * W_eb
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
            if len(O) == 0:
                continue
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
        if W_eb is not None:
            # Gentle shrinkage for low-overlap drug pairs
            S_new = S_new * (0.5 + 0.5 * W_eb)
            ev, ec = np.linalg.eigh(S_new)
            S_new = (ec * np.maximum(ev, 1e-4)) @ ec.T
        if fp_prior > 0:
            d_std = np.sqrt(np.maximum(np.diag(S_new), 1e-6))
            P_fp = K_tanimoto * (d_std[:, None] * d_std[None, :])
            Sigma = (1.0 - em_shrink - fp_prior) * S_new + em_shrink * np.diag(np.diag(S_new)) + fp_prior * P_fp
        else:
            Sigma = (1.0 - em_shrink) * S_new + em_shrink * np.diag(np.diag(S_new))
    return mu, Sigma, Y_tilde


def exact_loo_stats_and_pred(R_obs, mu, S):
    """
    Using exact Schur/Woodbury LOO identity for MVN:
    - Predicts all missing entries U_i.
    - Simultaneously computes EXACT leave-one-entry-out residuals & predictive std on all observed O_i!
    Returns P_hat (N, P), loo_err (N, P with NaN on missing), cond_std (N, P).
    """
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    P_hat = R_obs.copy()
    loo_err = np.full((N, P), np.nan, dtype=np.float64)
    cond_std = np.full((N, P), np.nan, dtype=np.float64)
    for i in range(N):
        O = np.where(M[i])[0]
        U = np.where(~M[i])[0]
        if len(O) == 0:
            continue
        S_oo = S[np.ix_(O, O)]
        cf = cho_factor(S_oo, lower=True, check_finite=False)
        diff_o = R_obs[i, O] - mu[O]
        z_o = cho_solve(cf, diff_o, check_finite=False)
        # Exact inverse of S_oo for diagonal precision P_kk!
        S_oo_inv = cho_solve(cf, np.eye(len(O)), check_finite=False)
        p_diag = np.maximum(np.diag(S_oo_inv), 1e-8)
        loo_err[i, O] = z_o / p_diag
        cond_std[i, O] = np.sqrt(1.0 / p_diag)
        if len(U) > 0:
            S_uo = S[np.ix_(U, O)]
            P_hat[i, U] = mu[U] + S_uo @ z_o
            W = cho_solve(cf, S_uo.T, check_finite=False)
            cvar = np.maximum(np.diag(S)[U] - np.sum(S_uo * W.T, axis=1), 1e-6)
            cond_std[i, U] = np.sqrt(cvar)
    return P_hat, loo_err, cond_std


def clean_cov_power(Sigma, corr_power=1.35):
    d_std = np.sqrt(np.maximum(np.diag(Sigma), 1e-8))
    C = Sigma / (d_std[:, None] * d_std[None, :])
    C = np.sign(C) * (np.abs(C) ** corr_power)
    np.fill_diagonal(C, 1.0)
    ev, ec = np.linalg.eigh(C)
    C = (ec * np.maximum(ev, 1e-4)) @ ec.T
    S = C * (d_std[:, None] * d_std[None, :])
    return 0.5 * (S + S.T)


def clean_precision_sparse(Sigma, pcorr_thresh=0.03, pcorr_power=1.0, ridge_add=0.0):
    """
    Denoise the PRECISION MATRIX (partial correlations)!
    Zeroes out / attenuates tiny noisy partial correlations while keeping strong pathway edges!
    """
    S = Sigma.copy()
    if ridge_add > 0:
        S = (1.0 - ridge_add) * S + ridge_add * np.diag(np.diag(S))
    Theta = np.linalg.inv(S)
    Theta = 0.5 * (Theta + Theta.T)
    d = np.sqrt(np.maximum(np.diag(Theta), 1e-8))
    # Partial correlation matrix P_ij = -Theta_ij / (d_i d_j)
    Pcorr = -Theta / (d[:, None] * d[None, :])
    np.fill_diagonal(Pcorr, 0.0)
    if pcorr_thresh > 0:
        Pcorr = np.sign(Pcorr) * np.maximum(np.abs(Pcorr) - pcorr_thresh, 0.0)
    if pcorr_power != 1.0:
        Pcorr = np.sign(Pcorr) * (np.abs(Pcorr) ** pcorr_power)
    Theta_clean = -Pcorr * (d[:, None] * d[None, :])
    np.fill_diagonal(Theta_clean, np.diag(Theta))
    Theta_clean = 0.5 * (Theta_clean + Theta_clean.T)
    ev, ec = np.linalg.eigh(Theta_clean)
    # Floor small eigenvalues of precision so inverse stays well-conditioned
    ev = np.maximum(ev, np.percentile(ev, 5) * 0.5)
    S_clean = (ec * (1.0 / ev)) @ ec.T
    return 0.5 * (S_clean + S_clean.T)


# =====================================================================
# TEST 1: Adaptive Student-t EM & Sparse Precision Kriging!
# =====================================================================
print("=== 1. ADAPTIVE STUDENT-t EM & SPARSE PRECISION KRIGING ===", flush=True)
t0 = time.time()
fold_base = []
for f in range(5):
    R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
    mu_k, S_k, Yf_k = fit_student_t_em(R_tr, em_shrink=0.08, n_iter=18, nu=30.0, adaptive_m=15.0, fp_prior=0.01)
    fold_base.append((R_tr, mu_k, S_k, Yf_k))
mu_f, S_f, Yf_f = fit_student_t_em(R_full, em_shrink=0.08, n_iter=18, nu=30.0, adaptive_m=15.0, fp_prior=0.01)
print(f"Adaptive Student-t EM fitted in {time.time()-t0:.1f}s", flush=True)

# 1A: Corr-power on adaptive Student-t EM
for cp in [1.0, 1.25, 1.35, 1.45]:
    oof = np.zeros(len(train))
    for f in range(5):
        R_tr, mu_k, S_k, _ = fold_base[f]
        P_mat, _, _ = exact_loo_stats_and_pred(R_tr, mu_k, clean_cov_power(S_k, cp))
        m = folds == f
        oof[m] = P_mat[tr_c[m], tr_d[m]]
    P_full, loo_f, cstd_f = exact_loo_stats_and_pred(R_full, mu_f, clean_cov_power(S_f, cp))
    val = P_full[va_c, va_d]
    print(f"  Adapt-StEM (cp={cp:.2f}): OOF={rmse(y_train, oof):.5f}, Valid={rmse(y_valid, val):.5f}", flush=True)
    if cp == 1.35:
        oof_stem, val_stem = oof.copy(), val.copy()

# 1B: Sparse Partial-Correlation (Precision) Denoising!
best_sp_oof, best_sp_val, best_sp_sc = None, None, 999.0
for pt in [0.005, 0.010, 0.015, 0.025, 0.040]:
    for radd in [0.0, 0.04]:
        oof = np.zeros(len(train))
        for f in range(5):
            R_tr, mu_k, S_k, _ = fold_base[f]
            Sc = clean_precision_sparse(S_k, pcorr_thresh=pt, ridge_add=radd)
            P_mat, _, _ = exact_loo_stats_and_pred(R_tr, mu_k, Sc)
            m = folds == f
            oof[m] = P_mat[tr_c[m], tr_d[m]]
        Sc_f = clean_precision_sparse(S_f, pcorr_thresh=pt, ridge_add=radd)
        P_full, _, _ = exact_loo_stats_and_pred(R_full, mu_f, Sc_f)
        val = P_full[va_c, va_d]
        sc = rmse(y_train, oof)
        print(f"  SparsePrec (thresh={pt:.3f}, radd={radd:.2f}): OOF={sc:.5f}, Valid={rmse(y_valid, val):.5f}", flush=True)
        if sc < best_sp_sc:
            best_sp_sc, best_sp_oof, best_sp_val = sc, oof.copy(), val.copy()


# =====================================================================
# TEST 2: DUAL CELL-SIDE EM-MVN (491 x 491 shrunk toward Cell Omics Kernel!)
# =====================================================================
print("\n=== 2. DUAL CELL-SIDE EM-MVN (491 x 491 + OMICS PRIOR) ===", flush=True)
def fit_predict_cell_em(R_obs, em_shrink=0.12, omics_prior=0.15, n_iter=10, corr_power=1.20):
    """
    True EM-MVN on TRANSPOSED matrix R_obs.T (P drugs x N cells)!
    Estimates 491 x 491 cell covariance shrunk toward K_cell_omics + diag!
    """
    Z = R_obs.T  # (P=232, N=491)
    P, N = Z.shape
    M = ~np.isnan(Z)
    # Per-cell mean
    mu = np.nan_to_num(np.nanmean(Z, axis=0), nan=0.0)
    Y0 = np.where(M, Z - mu, 0.0)
    C_cnt = M.T.astype(np.float64) @ M.astype(np.float64)
    Sigma = (Y0.T @ Y0) / np.maximum(C_cnt, 1.0)
    Sigma = 0.5 * (Sigma + Sigma.T)
    ev, ec = np.linalg.eigh(Sigma)
    Sigma = (ec * np.maximum(ev, 1e-3)) @ ec.T

    d_std = np.sqrt(np.maximum(np.diag(Sigma), 1e-6))
    Kom_scaled = K_cell_omics * (d_std[:, None] * d_std[None, :])
    Sigma = (1.0 - em_shrink - omics_prior) * Sigma + em_shrink * np.diag(np.diag(Sigma)) + omics_prior * Kom_scaled

    obs_list = [np.where(M[d])[0] for d in range(P)]
    mis_list = [np.where(~M[d])[0] for d in range(P)]

    for _ in range(n_iter):
        Z_tilde = np.where(M, Z, 0.0)
        C_accum = np.zeros((N, N), dtype=np.float64)
        for d in range(P):
            O = obs_list[d]
            U = mis_list[d]
            if len(U) == 0:
                continue
            S_oo = Sigma[np.ix_(O, O)]
            S_uo = Sigma[np.ix_(U, O)]
            cf = cho_factor(S_oo, lower=True, check_finite=False)
            W = cho_solve(cf, S_uo.T, check_finite=False)
            Z_tilde[d, U] = mu[U] + W.T @ (Z[d, O] - mu[O])
            C_accum[np.ix_(U, U)] += Sigma[np.ix_(U, U)] - S_uo @ W
        mu = Z_tilde.mean(axis=0)
        Zc = Z_tilde - mu
        S_new = (Zc.T @ Zc + C_accum) / P
        S_new = 0.5 * (S_new + S_new.T)
        d_std = np.sqrt(np.maximum(np.diag(S_new), 1e-6))
        Kom_scaled = K_cell_omics * (d_std[:, None] * d_std[None, :])
        Sigma = (1.0 - em_shrink - omics_prior) * S_new + em_shrink * np.diag(np.diag(S_new)) + omics_prior * Kom_scaled

    S_pred = clean_cov_power(Sigma, corr_power=corr_power)
    P_hat_T = Z.copy()
    for d in range(P):
        O = obs_list[d]
        U = mis_list[d]
        if len(U) == 0:
            continue
        cf = cho_factor(S_pred[np.ix_(O, O)], lower=True, check_finite=False)
        P_hat_T[d, U] = mu[U] + S_pred[np.ix_(U, O)] @ cho_solve(cf, Z[d, O] - mu[O], check_finite=False)
    return P_hat_T.T, Sigma

t0 = time.time()
best_cem_oof, best_cem_val, best_cem_sc = None, None, 999.0
for sh, omp, cp in [(0.15, 0.20, 1.25), (0.20, 0.25, 1.25), (0.15, 0.30, 1.00)]:
    oof = np.zeros(len(train))
    for f in range(5):
        R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
        P_mat, _ = fit_predict_cell_em(R_tr, em_shrink=sh, omics_prior=omp, n_iter=8, corr_power=cp)
        m = folds == f
        oof[m] = P_mat[tr_c[m], tr_d[m]]
    P_full, S_cell_full = fit_predict_cell_em(R_full, em_shrink=sh, omics_prior=omp, n_iter=8, corr_power=cp)
    val = P_full[va_c, va_d]
    sc = rmse(y_train, oof)
    print(f"  DualCell-EM (sh={sh:.2f}, omp={omp:.2f}, cp={cp:.2f}): OOF={sc:.5f}, Valid={rmse(y_valid, val):.5f}", flush=True)
    if sc < best_cem_sc:
        best_cem_sc, best_cem_oof, best_cem_val = sc, oof.copy(), val.copy()
print(f"DualCell-EM done in {time.time()-t0:.1f}s", flush=True)


# =====================================================================
# TEST 3: HETEROSCEDASTIC 2-STAGE MULTI-KERNEL ADDITIVE + NORMALIZED-KRONECKER GP!
# =====================================================================
print("\n=== 3. HETEROSCEDASTIC 2-STAGE MULTI-KERNEL GP ===", flush=True)
def solve_gp(R_obs, mu_mat, terms, noise_mat, max_iter=150, tol=1e-6):
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    r_obs = np.where(M, R_obs - mu_mat, 0.0)

    def matvec_full(V_mat):
        out = np.zeros((N, P), dtype=np.float64)
        for w, Kc, Kd in terms:
            if w == 0.0:
                continue
            if Kc is None:
                out += w * (V_mat @ Kd.T)
            elif Kd is None:
                out += w * (Kc @ V_mat)
            else:
                out += w * ((Kc @ V_mat) @ Kd.T)
        return out

    diag_K = np.zeros((N, P), dtype=np.float64)
    for w, Kc, Kd in terms:
        if w == 0.0:
            continue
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
        if pAp <= 1e-20:
            break
        alpha = rz_old / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        if np.sqrt(np.sum(r * r)) / b_norm < tol:
            break
        z = inv_diag * r
        rz_new = np.sum(r * z)
        p = z + (rz_new / (rz_old + 1e-20)) * p
        rz_old = rz_new

    return mu_mat + matvec_full(x), it + 1


def build_stage2_kernels(R_obs, mu_k, S_k, Yf_k, cp=1.35):
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    # Exact LOO errors to estimate heteroscedastic drug noise psi_d and cell noise tau_c!
    S_clean = clean_cov_power(S_k, corr_power=cp)
    P_em, loo_err, _ = exact_loo_stats_and_pred(R_obs, mu_k, S_clean)
    # Shrink per-drug and per-cell MSE toward global mean (Empirical Bayes)
    global_mse = np.nanmean(loo_err ** 2)
    d_cnt = np.sum(~np.isnan(loo_err), axis=0)
    c_cnt = np.sum(~np.isnan(loo_err), axis=1)
    d_mse = (np.nansum(loo_err ** 2, axis=0) + 30.0 * global_mse) / (d_cnt + 30.0)
    c_mse = (np.nansum(loo_err ** 2, axis=1) + 30.0 * global_mse) / (c_cnt + 30.0)
    psi_rel = d_mse / np.mean(d_mse)
    tau_rel = c_mse / np.mean(c_mse)

    # Use P_em (with exact conditional predictions on missing) as cleaner filled matrix
    Y_clean = np.where(M, R_obs, P_em)
    # Precision-weighted cell representation (trust low-noise drugs more!)
    w_d = 1.0 / np.sqrt(np.maximum(d_mse, 0.05))
    w_d = w_d / np.mean(w_d)
    Yw_cell = Y_clean * w_d[None, :]
    Kc_lin = lin_k(Yw_cell)
    Kc_rbf = rbf_k(Yw_cell, 1.0)
    Kc_lap = lap_k(Yw_cell, 1.0)
    Kc_resp = 0.45 * Kc_lin + 0.35 * Kc_rbf + 0.20 * Kc_lap

    # Nonlinear drug kernels (power-cleaned cov + RBF + Laplacian on drug columns!)
    Kd_cov = S_clean / np.mean(np.diag(S_clean))
    # Precision-weighted drug representation across cells
    w_c = 1.0 / np.sqrt(np.maximum(c_mse, 0.05))
    w_c = w_c / np.mean(w_c)
    Yw_drug = (Y_clean * w_c[:, None]).T  # (P, N)
    Kd_rbf = rbf_k(Yw_drug, 1.0)
    Kd_lap = lap_k(Yw_drug, 1.0)

    # Also centered residual kernels for balanced Kronecker product (remove top-1 rank!)
    def strip_top1(K):
        ev, ec = np.linalg.eigh(K)
        ev_r = ev.copy()
        ev_r[-1] = 0.0
        Kr = (ec * np.maximum(ev_r, 0.0)) @ ec.T
        return Kr / (np.max(ev_r) + 1e-8)  # unit spectral norm!

    Kc_res = strip_top1(Kc_lin)
    Kd_res = strip_top1(Kd_cov)
    return Kc_resp, Kd_cov, Kd_rbf, Kd_lap, Kc_res, Kd_res, psi_rel, tau_rel


# Precompute stage-2 kernels for 5 folds + full
t0 = time.time()
s2_folds = []
for f in range(5):
    R_tr, mu_k, S_k, Yf_k = fold_base[f]
    s2_folds.append((R_tr, mu_k, build_stage2_kernels(R_tr, mu_k, S_k, Yf_k, cp=1.35)))
s2_full = build_stage2_kernels(R_full, mu_f, S_f, Yf_f, cp=1.35)
print(f"Stage-2 kernels & exact LOO noise computed in {time.time()-t0:.1f}s", flush=True)

gp_configs = [
    # (name, w_Kd_cov, w_Kd_nl, w_Kc_resp, w_Kom, w_Kfp, w_kron_res, noise0, a_psi, b_tau)
    ("GP1: Homo Add (base)",          0.75, 0.00, 0.50, 0.25, 0.00, 0.00, 0.18, 0.0, 0.0),
    ("GP2: Hetero Drug Noise",        0.75, 0.00, 0.50, 0.25, 0.00, 0.00, 0.18, 0.8, 0.0),
    ("GP3: Hetero Drug+Cell Noise",   0.75, 0.00, 0.50, 0.25, 0.00, 0.00, 0.18, 0.8, 0.5),
    ("GP4: + Drug NL (RBF+Lap)",      0.65, 0.30, 0.50, 0.25, 0.05, 0.00, 0.20, 0.8, 0.4),
    ("GP5: + Drug NL + BalancedKron", 0.65, 0.25, 0.45, 0.25, 0.05, 0.40, 0.20, 0.8, 0.4),
    ("GP6: + Strong Omics + NL",      0.70, 0.30, 0.45, 0.35, 0.05, 0.30, 0.20, 1.0, 0.5),
    ("GP7: Tight Noise Hetero",       0.75, 0.25, 0.50, 0.30, 0.05, 0.25, 0.14, 1.0, 0.5),
    ("GP8: Higher Noise Hetero",      0.75, 0.25, 0.50, 0.30, 0.05, 0.25, 0.26, 1.0, 0.5),
]

best_gp_oof, best_gp_val, best_gp_sc = None, None, 999.0
for name, wdc, wdnl, wcr, wom, wfp, wkr, n0, ap, bt in gp_configs:
    oof = np.zeros(len(train))
    for f in range(5):
        R_tr, mu_k, (Kc_r, Kd_c, Kd_rbf, Kd_lap, Kc_res, Kd_res, psi_r, tau_r) = s2_folds[f]
        Kd_nl = 0.5 * Kd_rbf + 0.5 * Kd_lap
        terms = [
            (wdc, None, Kd_c),
            (wdnl, None, Kd_nl),
            (wcr, Kc_r, None),
            (wom, K_cell_omics, None),
            (wfp, None, K_drug_fp),
            (wkr, Kc_res, Kd_res),
        ]
        noise_mat = n0 * np.outer(tau_r ** bt, psi_r ** ap)
        mu_mat = np.broadcast_to(mu_k[None, :], (N_CELLS, N_DRUGS))
        P_mat, _ = solve_gp(R_tr, mu_mat, terms, noise_mat, max_iter=150)
        m = folds == f
        oof[m] = P_mat[tr_c[m], tr_d[m]]

    Kc_r, Kd_c, Kd_rbf, Kd_lap, Kc_res, Kd_res, psi_r, tau_r = s2_full
    Kd_nl = 0.5 * Kd_rbf + 0.5 * Kd_lap
    terms_f = [
        (wdc, None, Kd_c),
        (wdnl, None, Kd_nl),
        (wcr, Kc_r, None),
        (wom, K_cell_omics, None),
        (wfp, None, K_drug_fp),
        (wkr, Kc_res, Kd_res),
    ]
    noise_mat_f = n0 * np.outer(tau_r ** bt, psi_r ** ap)
    mu_mat_f = np.broadcast_to(mu_f[None, :], (N_CELLS, N_DRUGS))
    P_full, itf = solve_gp(R_full, mu_mat_f, terms_f, noise_mat_f, max_iter=150)
    val = P_full[va_c, va_d]
    sc = rmse(y_train, oof)
    print(f"  {name:30s}: OOF={sc:.5f}, Valid={rmse(y_valid, val):.5f} (it={itf})", flush=True)
    if sc < best_gp_sc:
        best_gp_sc, best_gp_oof, best_gp_val = sc, oof.copy(), val.copy()

# Save all 4 distinct models!
save_preds("m1_adapt_stem", oof_stem, val_stem, {"oof": rmse(y_train, oof_stem), "valid": rmse(y_valid, val_stem)})
save_preds("m2_sparse_prec", best_sp_oof, best_sp_val, {"oof": rmse(y_train, best_sp_oof), "valid": rmse(y_valid, best_sp_val)})
save_preds("m3_dual_cell_em", best_cem_oof, best_cem_val, {"oof": rmse(y_train, best_cem_oof), "valid": rmse(y_valid, best_cem_val)})
save_preds("m4_hetero_gp", best_gp_oof, best_gp_val, {"oof": rmse(y_train, best_gp_oof), "valid": rmse(y_valid, best_gp_val)})

# Check 4-model blend strictly fit on OOF!
X_oof = np.column_stack([oof_stem, best_sp_oof, best_cem_oof, best_gp_oof])
X_val = np.column_stack([val_stem, best_sp_val, best_cem_val, best_gp_val])
res = minimize(lambda w: rmse(y_train, X_oof @ w), np.ones(4)/4, bounds=[(0, 1)]*4,
               constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0})
w_opt = res.x
print("\n=== 4-MODEL KERNEL/STAT BLEND (weights fit strictly on OOF) ===", flush=True)
print("Weights (StEM, SparsePrec, DualCellEM, HeteroGP):", np.round(w_opt, 4))
print(f"Blend 5F OOF = {rmse(y_train, X_oof @ w_opt):.5f}, Valid = {rmse(y_valid, X_val @ w_opt):.5f}", flush=True)
