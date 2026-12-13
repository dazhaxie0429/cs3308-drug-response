import os
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, RidgeCV
from src.utils import load_data, get_known_cell_folds, get_cell_blind_folds, build_matrix, rmse, save_preds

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
blind_folds = get_cell_blind_folds(train, n_splits=5)

print(f"Loaded: train={len(train)}, valid={len(valid)}, cells={N_CELLS}, drugs={N_DRUGS}")

# ------------------------------------------------------------------
# 1. Cell-Blind Omics Multi-Task Ridge (also evaluates Extension CV!)
# ------------------------------------------------------------------
t0 = time.time()
expr_cols = [c for c in kcells.columns if c.startswith("expr_")]
cnv_cols = [c for c in kcells.columns if c.startswith("cnv_")]
mut_cols = [c for c in kcells.columns if c.startswith("mut_")]
num_cols = expr_cols + cnv_cols + mut_cols

tissue_oh = pd.get_dummies(kcells["tissue_id"], dtype=np.float64).values
X_num_raw = kcells[num_cols].values.astype(np.float64)
X_num_std = (X_num_raw - X_num_raw.mean(axis=0)) / (X_num_raw.std(axis=0) + 1e-8)

# Modality-scaled representation (keep PCA structure within each modality, balance modalities)
X_expr = kcells[expr_cols].values.astype(np.float64)
X_cnv = kcells[cnv_cols].values.astype(np.float64)
X_mut = kcells[mut_cols].values.astype(np.float64)
X_omics = np.hstack([
    X_expr / np.sqrt(np.mean(np.sum(X_expr**2, axis=1))),
    0.5 * X_cnv / np.sqrt(np.mean(np.sum(X_cnv**2, axis=1))),
    0.5 * X_mut / np.sqrt(np.mean(np.sum(X_mut**2, axis=1))),
    0.5 * tissue_oh,
])

def fit_predict_omics_ridge(R_obs, X_feat, alpha=10.0):
    """Per-drug ridge regression on observed cells for each drug."""
    P = R_obs.shape[1]
    N = X_feat.shape[0]
    preds = np.zeros((N, P), dtype=np.float64)
    # Add intercept
    Xb = np.hstack([X_feat, np.ones((N, 1))])
    reg = np.eye(Xb.shape[1]) * alpha
    reg[-1, -1] = 1e-6
    for d in range(P):
        obs = ~np.isnan(R_obs[:, d])
        Xo = Xb[obs]
        yo = R_obs[obs, d]
        A = Xo.T @ Xo + reg
        w = np.linalg.solve(A, Xo.T @ yo)
        preds[:, d] = Xb @ w
    return preds

# Check Cell-Blind 5-fold CV for several alphas
for alpha in [2.0, 5.0, 10.0, 20.0, 50.0]:
    oof_blind = np.zeros(len(train))
    for f in range(5):
        tr_mask = blind_folds != f
        va_mask = blind_folds == f
        R_tr = build_matrix(train[tr_mask], N_CELLS, N_DRUGS)
        P_mat = fit_predict_omics_ridge(R_tr, X_omics, alpha=alpha)
        oof_blind[va_mask] = P_mat[tr_c[va_mask], tr_d[va_mask]]
    print(f"[Cell-Blind 5F CV] Omics Ridge (alpha={alpha:4.1f}): RMSE = {rmse(y_train, oof_blind):.5f}")

# Also known-cell CV & valid for Omics Ridge (using alpha=10)
oof_omics = np.zeros(len(train))
for f in range(5):
    R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
    P_mat = fit_predict_omics_ridge(R_tr, X_omics, alpha=10.0)
    m = folds == f
    oof_omics[m] = P_mat[tr_c[m], tr_d[m]]
R_full = build_matrix(train, N_CELLS, N_DRUGS)
P_omics_full = fit_predict_omics_ridge(R_full, X_omics, alpha=10.0)
val_omics = P_omics_full[va_c, va_d]
print(f"[Known-Cell] Omics Ridge (alpha=10.0): 5F OOF = {rmse(y_train, oof_omics):.5f}, Valid = {rmse(y_valid, val_omics):.5f} ({time.time()-t0:.1f}s)")

# ------------------------------------------------------------------
# 2. Soft-Impute (Iterative Nuclear Norm SVD)
# ------------------------------------------------------------------
def soft_impute(R_obs, lam=15.0, max_iter=80, tol=1e-4, center_cells=True):
    M = ~np.isnan(R_obs)
    if center_cells:
        c_mean = np.nanmean(R_obs, axis=1, keepdims=True)
        c_mean = np.nan_to_num(c_mean, nan=0.0)
        Y = R_obs - c_mean
    else:
        c_mean = 0.0
        Y = R_obs.copy()
    X = np.where(M, Y, 0.0)
    for it in range(max_iter):
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        s_shrunk = np.maximum(s - lam, 0.0)
        X_new = (U * s_shrunk) @ Vt
        X_filled = np.where(M, Y, X_new)
        diff = np.linalg.norm(X_new - X) / (np.linalg.norm(X) + 1e-8)
        X = X_filled
        if diff < tol:
            break
    # Final low-rank reconstruction
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    s_shrunk = np.maximum(s - lam, 0.0)
    return (U * s_shrunk) @ Vt + c_mean

print("\n--- Soft-Impute (Nuclear Norm SVD) ---")
for lam in [10.0, 15.0, 20.0, 25.0, 30.0]:
    t0 = time.time()
    oof = np.zeros(len(train))
    for f in range(5):
        R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
        P_mat = soft_impute(R_tr, lam=lam, max_iter=60, center_cells=True)
        m = folds == f
        oof[m] = P_mat[tr_c[m], tr_d[m]]
    P_full = soft_impute(R_full, lam=lam, max_iter=60, center_cells=True)
    val = P_full[va_c, va_d]
    print(f"Soft-Impute (lam={lam:4.1f}): 5F OOF = {rmse(y_train, oof):.5f}, Valid = {rmse(y_valid, val):.5f} ({time.time()-t0:.1f}s)")

# ------------------------------------------------------------------
# 3. EM-MVN Exact Conditional Gaussian Kriging (Drug-side 232x232!)
# ------------------------------------------------------------------
def em_mvn_predict(R_obs, shrink=0.15, n_iter=15, pred_ridge=0.0):
    """
    Regularized EM for Multivariate Normal with Missing Data.
    Estimates mean mu (P,) and shrunk covariance Sigma (P, P),
    then returns exact conditional expectations for all missing entries.
    """
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    mu = np.nanmean(R_obs, axis=0)
    mu = np.nan_to_num(mu, nan=0.0)

    # Init Sigma from pairwise centered filled matrix
    Y_init = np.where(M, R_obs - mu, 0.0)
    # Pairwise count correction
    C_cnt = M.T.astype(np.float64) @ M.astype(np.float64)
    Sigma = (Y_init.T @ Y_init) / np.maximum(C_cnt, 1.0)
    diag_s = np.clip(np.diag(Sigma), 1e-3, None)
    # Make PSD via eigen clipping + shrinkage
    eigvals, eigvecs = np.linalg.eigh(Sigma)
    eigvals = np.maximum(eigvals, 1e-3)
    Sigma = (eigvecs * eigvals) @ eigvecs.T
    Sigma = (1.0 - shrink) * Sigma + shrink * np.diag(np.diag(Sigma))

    # Precompute observed/missing index lists per row
    obs_list = [np.where(M[i])[0] for i in range(N)]
    mis_list = [np.where(~M[i])[0] for i in range(N)]

    for it in range(n_iter):
        Y_tilde = np.where(M, R_obs, 0.0)
        C_accum = np.zeros((P, P), dtype=np.float64)

        for i in range(N):
            O = obs_list[i]
            U = mis_list[i]
            if len(U) == 0:
                continue
            if len(O) == 0:
                Y_tilde[i, U] = mu[U]
                C_accum[np.ix_(U, U)] += Sigma[np.ix_(U, U)]
                continue
            S_oo = Sigma[np.ix_(O, O)]
            S_uo = Sigma[np.ix_(U, O)]
            # Solve S_oo^{-1} S_ou
            W = np.linalg.solve(S_oo, S_uo.T)  # (|O|, |U|)
            diff_o = R_obs[i, O] - mu[O]
            Y_tilde[i, U] = mu[U] + W.T @ diff_o
            # Conditional covariance
            C_uu = Sigma[np.ix_(U, U)] - S_uo @ W
            C_accum[np.ix_(U, U)] += C_uu

        mu_new = Y_tilde.mean(axis=0)
        Yc = Y_tilde - mu_new
        S_new = (Yc.T @ Yc + C_accum) / N
        S_new = 0.5 * (S_new + S_new.T)
        # Shrink toward diagonal
        Sigma = (1.0 - shrink) * S_new + shrink * np.diag(np.diag(S_new))
        mu = mu_new

    # Final prediction (optionally with extra pred_ridge on diagonal of S_oo)
    Sigma_pred = Sigma.copy()
    if pred_ridge > 0:
        Sigma_pred = (1.0 - pred_ridge) * Sigma_pred + pred_ridge * np.diag(np.diag(Sigma_pred))

    P_hat = R_obs.copy()
    for i in range(N):
        O = obs_list[i]
        U = mis_list[i]
        if len(U) == 0:
            continue
        if len(O) == 0:
            P_hat[i, U] = mu[U]
            continue
        S_oo = Sigma_pred[np.ix_(O, O)]
        S_uo = Sigma_pred[np.ix_(U, O)]
        diff_o = R_obs[i, O] - mu[O]
        P_hat[i, U] = mu[U] + S_uo @ np.linalg.solve(S_oo, diff_o)
    return P_hat

print("\n--- EM-MVN Exact Conditional Gaussian Kriging (Drug-side 232x232) ---")
for shrink in [0.05, 0.10, 0.15, 0.20, 0.30]:
    t0 = time.time()
    oof = np.zeros(len(train))
    for f in range(5):
        R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
        P_mat = em_mvn_predict(R_tr, shrink=shrink, n_iter=12)
        m = folds == f
        oof[m] = P_mat[tr_c[m], tr_d[m]]
    P_full = em_mvn_predict(R_full, shrink=shrink, n_iter=12)
    val = P_full[va_c, va_d]
    print(f"EM-MVN (shrink={shrink:.2f}): 5F OOF = {rmse(y_train, oof):.5f}, Valid = {rmse(y_valid, val):.5f} ({time.time()-t0:.1f}s)")
