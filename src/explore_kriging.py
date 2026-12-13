import time
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import norm
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse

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

# Prepare cell omics features (aligned to known cells)
expr_cols = [c for c in kcells.columns if c.startswith("expr_")]
cnv_cols = [c for c in kcells.columns if c.startswith("cnv_")]
mut_cols = [c for c in kcells.columns if c.startswith("mut_")]
X_expr = kcells[expr_cols].values.astype(np.float64)
X_cnv = kcells[cnv_cols].values.astype(np.float64)
X_mut = kcells[mut_cols].values.astype(np.float64)
X_tissue = pd.get_dummies(kcells["tissue_id"], dtype=np.float64).values

# Standardize each block cleanly
def norm_block(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    return Xc / (np.sqrt(np.mean(np.sum(Xc**2, axis=1))) + 1e-8)

X_omics = np.hstack([
    norm_block(X_expr),
    0.45 * norm_block(X_cnv),
    0.45 * norm_block(X_mut),
    0.50 * (X_tissue - X_tissue.mean(axis=0, keepdims=True)),
])

# Drug fingerprint Tanimoto kernel
fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
FP = drugs[fp_cols].values.astype(np.float64)
dot_fp = FP @ FP.T
n_fp = FP.sum(axis=1)
K_tanimoto = dot_fp / np.maximum(n_fp[:, None] + n_fp[None, :] - dot_fp, 1e-8)

# =====================================================================
# Helper: Fast EM-MVN with SEPARATE em_shrink & pred_shrink & optional prior
# =====================================================================
def fit_em_cov(R_obs, em_shrink=0.03, n_iter=20, extra_X=None, x_weight=1.0, fp_prior=0.0):
    """
    Fit regularized EM covariance on R_obs (or joint [R_obs, extra_X]).
    Returns mu_R, Sigma_full, n_drugs.
    """
    N, P = R_obs.shape
    if extra_X is not None:
        Q = extra_X.shape[1]
        Z = np.hstack([R_obs, extra_X * x_weight])
    else:
        Q = 0
        Z = R_obs.copy()
    D = P + Q
    M = ~np.isnan(Z)
    mu = np.nan_to_num(np.nanmean(Z, axis=0), nan=0.0)

    # Pairwise init
    Y0 = np.where(M, Z - mu, 0.0)
    C_cnt = M.T.astype(np.float64) @ M.astype(np.float64)
    Sigma = (Y0.T @ Y0) / np.maximum(C_cnt, 1.0)
    Sigma = 0.5 * (Sigma + Sigma.T)
    eigvals, eigvecs = np.linalg.eigh(Sigma)
    eigvals = np.maximum(eigvals, 1e-3)
    Sigma = (eigvecs * eigvals) @ eigvecs.T
    Sigma = (1.0 - max(em_shrink, 0.05)) * Sigma + max(em_shrink, 0.05) * np.diag(np.diag(Sigma))

    obs_list = [np.where(M[i])[0] for i in range(N)]
    mis_list = [np.where(~M[i])[0] for i in range(N)]

    for it in range(n_iter):
        Y_tilde = np.where(M, Z, 0.0)
        C_accum = np.zeros((D, D), dtype=np.float64)
        for i in range(N):
            O = obs_list[i]
            U = mis_list[i]
            if len(U) == 0:
                continue
            S_oo = Sigma[np.ix_(O, O)]
            S_uo = Sigma[np.ix_(U, O)]
            c_fac = cho_factor(S_oo, lower=True, check_finite=False)
            W = cho_solve(c_fac, S_uo.T, check_finite=False)
            diff_o = Z[i, O] - mu[O]
            Y_tilde[i, U] = mu[U] + W.T @ diff_o
            C_uu = Sigma[np.ix_(U, U)] - S_uo @ W
            C_accum[np.ix_(U, U)] += C_uu

        mu = Y_tilde.mean(axis=0)
        Yc = Y_tilde - mu
        S_new = (Yc.T @ Yc + C_accum) / N
        S_new = 0.5 * (S_new + S_new.T)
        if fp_prior > 0 and Q == 0:
            # Shrink drug-drug off-diagonals slightly toward Tanimoto prior
            d_std = np.sqrt(np.maximum(np.diag(S_new), 1e-6))
            P_mat = (d_std[:, None] * d_std[None, :]) * K_tanimoto
            Sigma = (1.0 - em_shrink - fp_prior) * S_new + em_shrink * np.diag(np.diag(S_new)) + fp_prior * P_mat
        else:
            Sigma = (1.0 - em_shrink) * S_new + em_shrink * np.diag(np.diag(S_new))
    return mu, Sigma, Y_tilde[:, :P]


def predict_from_cov(R_obs, mu, Sigma, pred_shrink=0.10, corr_power=1.0, extra_X=None, x_weight=1.0, x_diag_boost=0.0):
    N, P = R_obs.shape
    if extra_X is not None:
        Z = np.hstack([R_obs, extra_X * x_weight])
    else:
        Z = R_obs
    D = Z.shape[1]
    M = ~np.isnan(Z)

    S = Sigma.copy()
    # Optional power transform on correlation matrix (suppresses small noisy off-diagonal correlations!)
    if corr_power != 1.0:
        d_std = np.sqrt(np.maximum(np.diag(S), 1e-8))
        Corr = S / (d_std[:, None] * d_std[None, :])
        Corr_p = np.sign(Corr) * (np.abs(Corr) ** corr_power)
        np.fill_diagonal(Corr_p, 1.0)
        # Ensure PSD
        ev, ec = np.linalg.eigh(Corr_p)
        ev = np.maximum(ev, 1e-4)
        Corr_p = (ec * ev) @ ec.T
        S = Corr_p * (d_std[:, None] * d_std[None, :])

    # Prediction shrinkage on diagonal (adds noise regularization!)
    S_pred = (1.0 - pred_shrink) * S + pred_shrink * np.diag(np.diag(S))
    if extra_X is not None and x_diag_boost > 0:
        idx_x = np.arange(P, D)
        S_pred[idx_x, idx_x] += x_diag_boost * np.diag(S)[idx_x]

    P_hat = np.empty((N, P), dtype=np.float64)
    for i in range(N):
        O = np.where(M[i])[0]
        U = np.where(~M[i, :P])[0]
        P_hat[i] = R_obs[i]
        if len(U) == 0:
            continue
        S_oo = S_pred[np.ix_(O, O)]
        S_uo = S_pred[np.ix_(U, O)]
        c_fac = cho_factor(S_oo, lower=True, check_finite=False)
        diff_o = Z[i, O] - mu[O]
        P_hat[i, U] = mu[U] + S_uo @ cho_solve(c_fac, diff_o, check_finite=False)
    return P_hat


print("=== A. SEPARATE EM_SHRINK vs PRED_SHRINK + CORR_POWER ===", flush=True)
# Pre-fit EM covariances per fold + full once per em_shrink!
for em_sh in [0.01, 0.03, 0.06, 0.10]:
    t0 = time.time()
    fold_covs = []
    for f in range(5):
        R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
        fold_covs.append((R_tr, *fit_em_cov(R_tr, em_shrink=em_sh, n_iter=20)))
    full_mu, full_S, _ = fit_em_cov(R_full, em_shrink=em_sh, n_iter=20)
    print(f"\n[em_shrink={em_sh:.2f}] fitted 5 folds + full in {time.time()-t0:.1f}s", flush=True)

    for pred_sh in [0.0, 0.04, 0.08, 0.12, 0.18]:
        for cp in [1.0, 1.25]:
            oof = np.zeros(len(train))
            for f in range(5):
                R_tr, mu_f, S_f, _ = fold_covs[f]
                P_mat = predict_from_cov(R_tr, mu_f, S_f, pred_shrink=pred_sh, corr_power=cp)
                m = folds == f
                oof[m] = P_mat[tr_c[m], tr_d[m]]
            P_full = predict_from_cov(R_full, full_mu, full_S, pred_shrink=pred_sh, corr_power=cp)
            val = P_full[va_c, va_d]
            print(f"  pred_sh={pred_sh:.2f}, cp={cp:.2f} -> 5F OOF={rmse(y_train, oof):.5f}, Valid={rmse(y_valid, val):.5f}", flush=True)

# =====================================================================
# B. JOINT CO-KRIGING (Drugs + Top Omics PCs & Tissue)
# =====================================================================
print("\n=== B. JOINT (DRUGS + OMICS) EM-MVN CO-KRIGING ===", flush=True)
# Compress X_omics with SVD to top K_om PCs (all 491 cells observed, no missing!)
Uo, so, Vto = np.linalg.svd(X_omics - X_omics.mean(axis=0), full_matrices=False)
for k_om in [20, 40, 60]:
    X_om_k = Uo[:, :k_om] * so[:k_om]
    X_om_k = X_om_k / (X_om_k.std(axis=0, keepdims=True) + 1e-8) * 0.5  # gentle scale
    t0 = time.time()
    fold_covs = []
    for f in range(5):
        R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
        fold_covs.append((R_tr, *fit_em_cov(R_tr, em_shrink=0.03, n_iter=15, extra_X=X_om_k)))
    full_mu, full_S, _ = fit_em_cov(R_full, em_shrink=0.03, n_iter=15, extra_X=X_om_k)
    for pred_sh in [0.08, 0.12, 0.16]:
        for x_boost in [0.0, 0.5, 1.5]:
            oof = np.zeros(len(train))
            for f in range(5):
                R_tr, mu_f, S_f, _ = fold_covs[f]
                P_mat = predict_from_cov(R_tr, mu_f, S_f, pred_shrink=pred_sh, extra_X=X_om_k, x_diag_boost=x_boost)
                m = folds == f
                oof[m] = P_mat[tr_c[m], tr_d[m]]
            P_full = predict_from_cov(R_full, full_mu, full_S, pred_shrink=pred_sh, extra_X=X_om_k, x_diag_boost=x_boost)
            val = P_full[va_c, va_d]
            print(f"  Joint-EM (k_om={k_om:2d}, psh={pred_sh:.2f}, xboost={x_boost:.1f}): OOF={rmse(y_train, oof):.5f}, Valid={rmse(y_valid, val):.5f}", flush=True)

# =====================================================================
# C. CELL-SIDE (TRANSPOSED 491x491) KRIGING + OMICS KERNEL!
# =====================================================================
print("\n=== C. CELL-SIDE (491x491) KERNEL KRIGING (RESPONSE + OMICS) ===", flush=True)
# Compute cell omics kernels (linear + RBF)
from scipy.spatial.distance import cdist
dist_expr = cdist(norm_block(X_expr), norm_block(X_expr), metric="sqeuclidean")
K_expr_rbf = np.exp(-dist_expr / (np.median(dist_expr) * 1.0))
K_expr_lin = norm_block(X_expr) @ norm_block(X_expr).T
K_omics_lin = X_omics @ X_omics.T
K_omics_lin /= np.mean(np.diag(K_omics_lin))
K_tissue = (kcells["tissue_id"].values[:, None] == kcells["tissue_id"].values[None, :]).astype(np.float64)

def cell_side_kriging(R_obs, em_Y_filled=None, w_resp=1.0, w_rbf=0.25, w_om=0.15, w_tis=0.05, lam=0.25, resp_rbf_gamma=0.0):
    """
    Build a 491x491 cell-cell kernel matrix from observed responses + omics,
    then for each drug d, predict missing cells using exact GP conditional mean!
    """
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    # Center each cell or use raw
    if em_Y_filled is not None:
        Y_use = em_Y_filled
        K_resp = (Y_use @ Y_use.T) / P
        if resp_rbf_gamma > 0:
            d2 = cdist(Y_use, Y_use, metric="sqeuclidean") / P
            K_resp_rbf = np.exp(-resp_rbf_gamma * d2)
            K_resp = 0.5 * K_resp + 0.5 * K_resp_rbf
    else:
        Y0 = np.where(M, R_obs, 0.0)
        C_cnt = M.astype(np.float64) @ M.T.astype(np.float64)
        K_resp = (Y0 @ Y0.T) / np.maximum(C_cnt, 1.0)
        ev, ec = np.linalg.eigh(K_resp)
        K_resp = (ec * np.maximum(ev, 1e-4)) @ ec.T

    K = w_resp * K_resp + w_rbf * K_expr_rbf + w_om * K_omics_lin + w_tis * K_tissue
    K = 0.5 * (K + K.T)
    K_reg = K + lam * np.eye(N)

    P_hat = np.empty((N, P), dtype=np.float64)
    for d in range(P):
        O = np.where(M[:, d])[0]
        U = np.where(~M[:, d])[0]
        P_hat[:, d] = R_obs[:, d]
        if len(U) == 0:
            continue
        mu_d = R_obs[O, d].mean()
        K_oo = K_reg[np.ix_(O, O)]
        K_uo = K[np.ix_(U, O)]
        c_fac = cho_factor(K_oo, lower=True, check_finite=False)
        P_hat[U, d] = mu_d + K_uo @ cho_solve(c_fac, R_obs[O, d] - mu_d, check_finite=False)
    return P_hat

# Use em_shrink=0.03 filled matrix for clean cell-cell similarity!
t0 = time.time()
fold_em_filled = []
for f in range(5):
    R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
    _, _, Yf = fit_em_cov(R_tr, em_shrink=0.03, n_iter=15)
    fold_em_filled.append((R_tr, Yf))
_, _, Yf_full = fit_em_cov(R_full, em_shrink=0.03, n_iter=15)

for resp_g, w_rbf, lam in [
    (0.0, 0.0, 0.15),
    (0.0, 0.0, 0.30),
    (0.0, 0.25, 0.25),
    (0.5, 0.25, 0.25),
    (1.0, 0.25, 0.20),
    (1.5, 0.30, 0.20),
]:
    oof = np.zeros(len(train))
    for f in range(5):
        R_tr, Yf = fold_em_filled[f]
        P_mat = cell_side_kriging(R_tr, em_Y_filled=Yf, w_resp=1.0, w_rbf=w_rbf, w_om=0.15 if w_rbf>0 else 0.0, w_tis=0.05 if w_rbf>0 else 0.0, lam=lam, resp_rbf_gamma=resp_g)
        m = folds == f
        oof[m] = P_mat[tr_c[m], tr_d[m]]
    P_full = cell_side_kriging(R_full, em_Y_filled=Yf_full, w_resp=1.0, w_rbf=w_rbf, w_om=0.15 if w_rbf>0 else 0.0, w_tis=0.05 if w_rbf>0 else 0.0, lam=lam, resp_rbf_gamma=resp_g)
    val = P_full[va_c, va_d]
    print(f"  Cell-GP (gamma={resp_g:.1f}, w_rbf={w_rbf:.2f}, lam={lam:.2f}): OOF={rmse(y_train, oof):.5f}, Valid={rmse(y_valid, val):.5f}", flush=True)
