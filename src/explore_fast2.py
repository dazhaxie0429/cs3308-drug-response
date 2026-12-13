import time
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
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

# =====================================================================
# 0. QUICK DATA FORENSICS (per-cell std, missingness, drug clusters)
# =====================================================================
print("=== 0. FORENSICS ===", flush=True)
cell_std = np.nanstd(R_full, axis=1)
cell_mean = np.nanmean(R_full, axis=1)
print("Per-cell std quantiles:", np.round(np.quantile(cell_std, [0.05, 0.25, 0.5, 0.75, 0.95]), 3))
print("Per-cell mean quantiles:", np.round(np.quantile(cell_mean, [0.05, 0.25, 0.5, 0.75, 0.95]), 3))
# Check missingness SVD of train+valid+test_known
test_known = data["test"][data["test"]["setting"] == "known_cell"]
M_all = np.zeros((N_CELLS, N_DRUGS), dtype=np.float64)
for df in (train, valid, test_known):
    M_all[df["kc_idx"].values, df["d_idx"].values] = 1.0
M_tr = (~np.isnan(R_full)).astype(np.float64)
s_m = np.linalg.svd(M_tr - M_tr.mean(axis=0), compute_uv=False)
print("Train mask centered top-5 singular values:", np.round(s_m[:5], 2))
# Check correlation between cell_obs_count and cell_mean / cell_std
print("Corr(cell_obs_cnt, cell_mean):", round(np.corrcoef(M_tr.sum(axis=1), cell_mean)[0, 1], 4))
print("Corr(cell_obs_cnt, cell_std): ", round(np.corrcoef(M_tr.sum(axis=1), cell_std)[0, 1], 4))

# Prepare cell omics
expr_cols = [c for c in kcells.columns if c.startswith("expr_")]
cnv_cols = [c for c in kcells.columns if c.startswith("cnv_")]
mut_cols = [c for c in kcells.columns if c.startswith("mut_")]
X_expr = kcells[expr_cols].values.astype(np.float64)
X_cnv = kcells[cnv_cols].values.astype(np.float64)
X_mut = kcells[mut_cols].values.astype(np.float64)
X_tissue = pd.get_dummies(kcells["tissue_id"], dtype=np.float64).values

def norm_block(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    return Xc / (np.sqrt(np.mean(np.sum(Xc**2, axis=1))) + 1e-8)

X_omics = np.hstack([
    norm_block(X_expr),
    0.45 * norm_block(X_cnv),
    0.45 * norm_block(X_mut),
    0.50 * (X_tissue - X_tissue.mean(axis=0, keepdims=True)),
])

# =====================================================================
# 1. FAST EM-MVN + CORR_POWER / THRESHOLD / RESIDUAL-DECOMPOSED COVARIANCE
# =====================================================================
def fit_em_cov(R_obs, em_shrink=0.12, n_iter=15):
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
        for i in range(N):
            O = obs_list[i]
            U = mis_list[i]
            if len(U) == 0:
                continue
            S_oo = Sigma[np.ix_(O, O)]
            S_uo = Sigma[np.ix_(U, O)]
            cf = cho_factor(S_oo, lower=True, check_finite=False)
            W = cho_solve(cf, S_uo.T, check_finite=False)
            Y_tilde[i, U] = mu[U] + W.T @ (R_obs[i, O] - mu[O])
            C_accum[np.ix_(U, U)] += Sigma[np.ix_(U, U)] - S_uo @ W
        mu = Y_tilde.mean(axis=0)
        Yc = Y_tilde - mu
        S_new = (Yc.T @ Yc + C_accum) / N
        S_new = 0.5 * (S_new + S_new.T)
        Sigma = (1.0 - em_shrink) * S_new + em_shrink * np.diag(np.diag(S_new))
    return mu, Sigma, Y_tilde

def predict_cov(R_obs, mu, Sigma, pred_shrink=0.0, corr_power=1.0, soft_thresh=0.0):
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    S = Sigma.copy()
    if corr_power != 1.0 or soft_thresh > 0.0:
        d_std = np.sqrt(np.maximum(np.diag(S), 1e-8))
        C = S / (d_std[:, None] * d_std[None, :])
        if soft_thresh > 0.0:
            C = np.sign(C) * np.maximum(np.abs(C) - soft_thresh, 0.0) / (1.0 - soft_thresh)
        if corr_power != 1.0:
            C = np.sign(C) * (np.abs(C) ** corr_power)
        np.fill_diagonal(C, 1.0)
        ev, ec = np.linalg.eigh(C)
        C = (ec * np.maximum(ev, 1e-4)) @ ec.T
        S = C * (d_std[:, None] * d_std[None, :])
    S = (1.0 - pred_shrink) * S + pred_shrink * np.diag(np.diag(S))
    P_hat = R_obs.copy()
    for i in range(N):
        O = np.where(M[i])[0]
        U = np.where(~M[i])[0]
        if len(U) == 0:
            continue
        cf = cho_factor(S[np.ix_(O, O)], lower=True, check_finite=False)
        P_hat[i, U] = mu[U] + S[np.ix_(U, O)] @ cho_solve(cf, R_obs[i, O] - mu[O], check_finite=False)
    return P_hat

print("\n=== 1. TUNED EM-MVN + CORR_POWER / THRESHOLD ===", flush=True)
t0 = time.time()
em_cache = {}
for em_sh in [0.10, 0.15]:
    fold_list = []
    for f in range(5):
        R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
        fold_list.append((R_tr, *fit_em_cov(R_tr, em_shrink=em_sh, n_iter=15)))
    full_res = fit_em_cov(R_full, em_shrink=em_sh, n_iter=15)
    em_cache[em_sh] = (fold_list, full_res)
print(f"EM fits done in {time.time()-t0:.1f}s", flush=True)

best_em_oof, best_em_val, best_em_sc = None, None, 999.0
for em_sh in [0.10, 0.15]:
    fold_list, (mu_f, S_f, _) = em_cache[em_sh]
    for cp in [1.0, 1.25, 1.5, 1.75, 2.0, 2.5]:
        for st in [0.0, 0.05]:
            if st > 0 and cp not in [1.0, 1.5]:
                continue
            oof = np.zeros(len(train))
            for f in range(5):
                R_tr, mu_k, S_k, _ = fold_list[f]
                P_mat = predict_cov(R_tr, mu_k, S_k, pred_shrink=0.0, corr_power=cp, soft_thresh=st)
                m = folds == f
                oof[m] = P_mat[tr_c[m], tr_d[m]]
            P_full = predict_cov(R_full, mu_f, S_f, pred_shrink=0.0, corr_power=cp, soft_thresh=st)
            val = P_full[va_c, va_d]
            sc = rmse(y_train, oof)
            print(f"  EM(sh={em_sh:.2f}, cp={cp:.2f}, st={st:.2f}): OOF={sc:.5f}, Valid={rmse(y_valid, val):.5f}", flush=True)
            if sc < best_em_sc:
                best_em_sc, best_em_oof, best_em_val = sc, oof.copy(), val.copy()

# =====================================================================
# 2. RESIDUAL EM-MVN (SUBTRACT CELL-BLIND OMICS PRIOR FIRST!)
# =====================================================================
print("\n=== 2. OMICS-RESIDUAL EM-MVN ===", flush=True)
# Compute strictly leak-free cell-omics linear prior using leave-one-cell-out (LOO Ridge!)
# Exact closed-form LOO Ridge for each drug d: super fast and ZERO leakage!
def loo_omics_ridge_matrix(R_obs, X_feat, alpha=5.0):
    N, P = R_obs.shape
    Xb = np.hstack([X_feat, np.ones((N, 1))])
    D = Xb.shape[1]
    reg = np.eye(D) * alpha
    reg[-1, -1] = 1e-6
    Pred = np.zeros((N, P), dtype=np.float64)
    for d in range(P):
        obs = ~np.isnan(R_obs[:, d])
        Xo = Xb[obs]
        yo = R_obs[obs, d]
        A_inv = np.linalg.inv(Xo.T @ Xo + reg)
        w = A_inv @ (Xo.T @ yo)
        y_hat = Xb @ w
        # For observed cells, compute exact LOO prediction to avoid target leakage into residual!
        h = np.sum((Xo @ A_inv) * Xo, axis=1)
        y_hat_obs = y_hat[obs]
        y_loo = y_hat_obs - (h / np.maximum(1.0 - h, 1e-6)) * (yo - y_hat_obs)
        y_hat[obs] = y_loo
        Pred[:, d] = y_hat
    return Pred

t0 = time.time()
for alpha in [5.0, 12.0]:
    oof_res = np.zeros(len(train))
    for f in range(5):
        R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
        P_om = loo_omics_ridge_matrix(R_tr, X_omics, alpha=alpha)
        Res_tr = R_tr - P_om
        mu_k, S_k, _ = fit_em_cov(Res_tr, em_shrink=0.12, n_iter=15)
        P_res = predict_cov(Res_tr, mu_k, S_k, pred_shrink=0.0, corr_power=1.5)
        P_tot = P_om + P_res
        m = folds == f
        oof_res[m] = P_tot[tr_c[m], tr_d[m]]
    P_om_f = loo_omics_ridge_matrix(R_full, X_omics, alpha=alpha)
    Res_f = R_full - P_om_f
    mu_f, S_f, _ = fit_em_cov(Res_f, em_shrink=0.12, n_iter=15)
    P_tot_f = P_om_f + predict_cov(Res_f, mu_f, S_f, pred_shrink=0.0, corr_power=1.5)
    val_res = P_tot_f[va_c, va_d]
    print(f"  Omics-Residual EM (alpha={alpha:4.1f}, cp=1.5): OOF={rmse(y_train, oof_res):.5f}, Valid={rmse(y_valid, val_res):.5f} ({time.time()-t0:.1f}s)", flush=True)
    if alpha == 5.0:
        omres_oof, omres_val = oof_res, val_res

# =====================================================================
# 3. CELL-SIDE (491x491) NONLINEAR KERNEL GP (RESPONSE + OMICS)!
# =====================================================================
print("\n=== 3. CELL-SIDE (491x491) KERNEL GP ===", flush=True)
dist_expr = cdist(norm_block(X_expr), norm_block(X_expr), metric="sqeuclidean")
K_expr_rbf = np.exp(-dist_expr / np.median(dist_expr))
K_om_lin = X_omics @ X_omics.T
K_om_lin /= np.mean(np.diag(K_om_lin))
K_tis = (kcells["tissue_id"].values[:, None] == kcells["tissue_id"].values[None, :]).astype(np.float64)

def cell_gp(R_obs, Y_filled, w_lin=0.6, w_rbf=0.4, resp_gamma=0.8, w_om=0.2, w_erbf=0.2, w_tis=0.05, lam=0.25):
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    K_lin = (Y_filled @ Y_filled.T) / P
    d2 = cdist(Y_filled, Y_filled, metric="sqeuclidean") / P
    K_rrbf = np.exp(-resp_gamma * d2)
    K = w_lin * K_lin + w_rbf * K_rrbf + w_om * K_om_lin + w_erbf * K_expr_rbf + w_tis * K_tis
    K = 0.5 * (K + K.T)
    K_reg = K + lam * np.eye(N)
    P_hat = R_obs.copy()
    for d in range(P):
        O = np.where(M[:, d])[0]
        U = np.where(~M[:, d])[0]
        if len(U) == 0:
            continue
        mu_d = R_obs[O, d].mean()
        cf = cho_factor(K_reg[np.ix_(O, O)], lower=True, check_finite=False)
        P_hat[U, d] = mu_d + K[np.ix_(U, O)] @ cho_solve(cf, R_obs[O, d] - mu_d, check_finite=False)
    return P_hat

fold_list_10, (_, _, Yf_full) = em_cache[0.10]
best_cgp_oof, best_cgp_val, best_cgp_sc = None, None, 999.0
for w_lin, w_rbf, g, w_om, lam in [
    (1.0, 0.0, 0.0, 0.0, 0.20),
    (1.0, 0.0, 0.0, 0.2, 0.25),
    (0.5, 0.5, 0.5, 0.2, 0.20),
    (0.4, 0.6, 1.0, 0.2, 0.15),
    (0.3, 0.7, 1.5, 0.25, 0.15),
    (0.2, 0.8, 2.0, 0.25, 0.12),
]:
    oof = np.zeros(len(train))
    for f in range(5):
        R_tr, _, _, Yf = fold_list_10[f]
        P_mat = cell_gp(R_tr, Yf, w_lin=w_lin, w_rbf=w_rbf, resp_gamma=g, w_om=w_om, w_erbf=w_om, w_tis=0.05 if w_om>0 else 0.0, lam=lam)
        m = folds == f
        oof[m] = P_mat[tr_c[m], tr_d[m]]
    P_full = cell_gp(R_full, Yf_full, w_lin=w_lin, w_rbf=w_rbf, resp_gamma=g, w_om=w_om, w_erbf=w_om, w_tis=0.05 if w_om>0 else 0.0, lam=lam)
    val = P_full[va_c, va_d]
    sc = rmse(y_train, oof)
    print(f"  Cell-GP (lin={w_lin:.1f}, rbf={w_rbf:.1f}, g={g:.1f}, om={w_om:.2f}, lam={lam:.2f}): OOF={sc:.5f}, Valid={rmse(y_valid, val):.5f}", flush=True)
    if sc < best_cgp_sc:
        best_cgp_sc, best_cgp_oof, best_cgp_val = sc, oof.copy(), val.copy()

# Quick blend check (weights fit strictly on OOF!)
from scipy.optimize import minimize
X_oof = np.column_stack([best_em_oof, omres_oof, best_cgp_oof])
X_val = np.column_stack([best_em_val, omres_val, best_cgp_val])
res = minimize(lambda w: rmse(y_train, X_oof @ w), np.ones(3)/3, bounds=[(0, 1)]*3,
               constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0})
w_opt = res.x
print("\n=== QUICK 3-MODEL BLEND (weights fit on OOF only!) ===", flush=True)
print("Weights (EM, OmicsRes-EM, Cell-GP):", np.round(w_opt, 4))
print(f"Blend 5F OOF = {rmse(y_train, X_oof @ w_opt):.5f}, Valid = {rmse(y_valid, X_val @ w_opt):.5f}", flush=True)
