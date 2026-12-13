import time
import numpy as np
import pandas as pd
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
# 1. Soft-Impute fine grid (fast CPU NumPy BLAS)
# =====================================================================
def soft_impute_biased(R_obs, lam=4.0, max_iter=100, tol=1e-4, use_bias=True):
    M = ~np.isnan(R_obs)
    N, P = R_obs.shape
    bc = np.zeros((N, 1))
    bd = np.zeros((1, P))
    if use_bias:
        for _ in range(15):
            bc = np.nan_to_num(np.nanmean(R_obs - bd, axis=1, keepdims=True), nan=0.0)
            bd = np.nan_to_num(np.nanmean(R_obs - bc, axis=0, keepdims=True), nan=0.0)
    Y = R_obs - bc - bd
    X = np.where(M, Y, 0.0)
    for _ in range(max_iter):
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        s_sh = np.maximum(s - lam, 0.0)
        X_lr = (U * s_sh) @ Vt
        X_new = np.where(M, Y, X_lr)
        diff = np.linalg.norm(X_new - X) / (np.linalg.norm(X) + 1e-8)
        X = X_new
        if diff < tol:
            break
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    s_sh = np.maximum(s - lam, 0.0)
    return (U * s_sh) @ Vt + bc + bd

print("=== 1. SOFT-IMPUTE FINE GRID ===", flush=True)
for use_bias in [True, False]:
    tag = "biased" if use_bias else "unbias"
    for lam in [3.0, 5.0, 7.0, 9.0, 11.0]:
        t0 = time.time()
        oof = np.zeros(len(train))
        for f in range(5):
            R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
            P_mat = soft_impute_biased(R_tr, lam=lam, max_iter=80, use_bias=use_bias)
            m = folds == f
            oof[m] = P_mat[tr_c[m], tr_d[m]]
        P_full = soft_impute_biased(R_full, lam=lam, max_iter=80, use_bias=use_bias)
        val = P_full[va_c, va_d]
        print(f"Soft-Impute ({tag}, lam={lam:4.1f}): 5F OOF = {rmse(y_train, oof):.5f}, Valid = {rmse(y_valid, val):.5f} ({time.time()-t0:.1f}s)", flush=True)

# =====================================================================
# 2. Vectorized Batched NumPy Weighted ALS (Biased MF)
# =====================================================================
def als_mf_vec(R_obs, rank=32, reg=10.0, reg_b=1.0, n_iter=35, seed=42):
    rng = np.random.RandomState(seed)
    N, P = R_obs.shape
    M = (~np.isnan(R_obs)).astype(np.float64)
    Y = np.nan_to_num(R_obs, nan=0.0)
    mu = Y.sum() / M.sum()

    bc = np.zeros(N)
    bd = np.zeros(P)
    U = rng.normal(0, 0.1, size=(N, rank))
    V = rng.normal(0, 0.1, size=(P, rank))

    reg_vec = np.full(rank + 1, reg)
    reg_vec[0] = reg_b
    Reg = np.diag(reg_vec)

    for _ in range(n_iter):
        V_aug = np.hstack([np.ones((P, 1)), V])
        V_outer = (V_aug[:, :, None] * V_aug[:, None, :]).reshape(P, -1)
        A_c = (M @ V_outer).reshape(N, rank + 1, rank + 1) + Reg
        b_c = ((Y - mu - bd[None, :]) * M) @ V_aug
        sol_c = np.linalg.solve(A_c, b_c[:, :, None])[:, :, 0]
        bc, U = sol_c[:, 0], sol_c[:, 1:]

        U_aug = np.hstack([np.ones((N, 1)), U])
        U_outer = (U_aug[:, :, None] * U_aug[:, None, :]).reshape(N, -1)
        A_d = (M.T @ U_outer).reshape(P, rank + 1, rank + 1) + Reg
        b_d = ((Y - mu - bc[:, None]) * M).T @ U_aug
        sol_d = np.linalg.solve(A_d, b_d[:, :, None])[:, :, 0]
        bd, V = sol_d[:, 0], sol_d[:, 1:]

    return mu + bc[:, None] + bd[None, :] + U @ V.T

print("\n=== 2. WEIGHTED ALS MATRIX FACTORIZATION ===", flush=True)
for rank, reg in [(16, 8.0), (24, 10.0), (32, 12.0), (48, 15.0), (64, 18.0), (64, 24.0), (96, 25.0)]:
    t0 = time.time()
    oof = np.zeros(len(train))
    for f in range(5):
        R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
        P_mat = als_mf_vec(R_tr, rank=rank, reg=reg, reg_b=1.0, n_iter=30, seed=42)
        m = folds == f
        oof[m] = P_mat[tr_c[m], tr_d[m]]
    P_full = als_mf_vec(R_full, rank=rank, reg=reg, reg_b=1.0, n_iter=30, seed=42)
    val = P_full[va_c, va_d]
    print(f"ALS (k={rank:2d}, reg={reg:4.1f}): 5F OOF = {rmse(y_train, oof):.5f}, Valid = {rmse(y_valid, val):.5f} ({time.time()-t0:.1f}s)", flush=True)

# =====================================================================
# 3. Vectorized Batched Heteroscedastic Factor Analysis EM!
# =====================================================================
def em_fa_vec(R_obs, n_factors=35, n_iter=40, psi_floor=0.05, reg_w=1.0):
    N, P = R_obs.shape
    M = (~np.isnan(R_obs)).astype(np.float64)
    Y = np.nan_to_num(R_obs, nan=0.0)
    nd = np.maximum(M.sum(axis=0), 1.0)
    mu = (Y * M).sum(axis=0) / nd

    Y0 = (Y - mu[None, :]) * M
    _, s, Vt = np.linalg.svd(Y0, full_matrices=False)
    W = Vt[:n_factors].T * (s[:n_factors] / np.sqrt(N))
    psi = np.full(P, 0.3)
    I_k = np.eye(n_factors)

    for _ in range(n_iter):
        inv_psi = 1.0 / psi
        W_outer = (inv_psi[:, None, None] * (W[:, :, None] * W[:, None, :])).reshape(P, -1)
        Prec = (M @ W_outer).reshape(N, n_factors, n_factors) + I_k
        Cov = np.linalg.inv(Prec)
        rhs = ((Y - mu[None, :]) * M * inv_psi[None, :]) @ W
        Ez = np.einsum("nij,nj->ni", Cov, rhs)
        Ezz = Cov + Ez[:, :, None] * Ez[:, None, :]

        A_d = np.zeros((P, n_factors + 1, n_factors + 1))
        sum_Ez = M.T @ Ez
        sum_Ezz = (M.T @ Ezz.reshape(N, -1)).reshape(P, n_factors, n_factors)
        A_d[:, 0, 0] = nd
        A_d[:, 0, 1:] = sum_Ez
        A_d[:, 1:, 0] = sum_Ez
        A_d[:, 1:, 1:] = sum_Ezz + reg_w * I_k

        b_d = np.zeros((P, n_factors + 1))
        b_d[:, 0] = (Y * M).sum(axis=0)
        b_d[:, 1:] = (Y * M).T @ Ez
        sol = np.linalg.solve(A_d, b_d[:, :, None])[:, :, 0]
        mu, W = sol[:, 0], sol[:, 1:]

        r = (Y - mu[None, :]) * M
        term1 = (r ** 2).sum(axis=0)
        term2 = 2.0 * ((r.T @ Ez) * W).sum(axis=1)
        term3 = np.einsum("dk,dkl,dl->d", W, sum_Ezz, W)
        psi = np.maximum((term1 - term2 + term3) / nd, psi_floor)

    inv_psi = 1.0 / psi
    W_outer = (inv_psi[:, None, None] * (W[:, :, None] * W[:, None, :])).reshape(P, -1)
    Prec = (M @ W_outer).reshape(N, n_factors, n_factors) + I_k
    rhs = ((Y - mu[None, :]) * M * inv_psi[None, :]) @ W
    Ez = np.linalg.solve(Prec, rhs[:, :, None])[:, :, 0]
    return mu[None, :] + Ez @ W.T, W, psi, mu

print("\n=== 3. HETEROSCEDASTIC FACTOR ANALYSIS EM ===", flush=True)
best_fa_val = None
best_psi = None
best_score = 999.0
for nf, rw in [(15, 0.5), (25, 1.0), (35, 2.0), (50, 3.0), (65, 5.0), (80, 8.0), (100, 12.0)]:
    t0 = time.time()
    oof = np.zeros(len(train))
    for f in range(5):
        R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
        P_mat, _, _, _ = em_fa_vec(R_tr, n_factors=nf, n_iter=35, psi_floor=0.05, reg_w=rw)
        m = folds == f
        oof[m] = P_mat[tr_c[m], tr_d[m]]
    P_full, W_f, psi_f, mu_f = em_fa_vec(R_full, n_factors=nf, n_iter=35, psi_floor=0.05, reg_w=rw)
    val = P_full[va_c, va_d]
    sc = rmse(y_train, oof)
    print(f"FactorAnalysis-EM (K={nf:3d}, regW={rw:4.1f}): 5F OOF = {sc:.5f}, Valid = {rmse(y_valid, val):.5f} ({time.time()-t0:.1f}s)", flush=True)
    if sc < best_score:
        best_score = sc
        best_fa_val = val
        best_psi = psi_f

# =====================================================================
# 4. DIAGNOSTIC ERROR ANALYSIS on Best FA-EM
# =====================================================================
print("\n=== 4. DIAGNOSTIC ERROR ANALYSIS ===", flush=True)
err = y_valid - best_fa_val
va_df = valid.copy()
va_df["pred"] = best_fa_val
va_df["sq_err"] = err ** 2
d_rmse = np.sqrt(va_df.groupby("d_idx")["sq_err"].mean())
c_rmse = np.sqrt(va_df.groupby("kc_idx")["sq_err"].mean())
print("Per-drug Valid RMSE quantiles:", np.round(d_rmse.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).values, 4))
print("Per-cell Valid RMSE quantiles:", np.round(c_rmse.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).values, 4))
print("Estimated noise std sqrt(psi) quantiles:", np.round(np.quantile(np.sqrt(best_psi), [0.05, 0.25, 0.5, 0.75, 0.95]), 4))
for qlo, qhi in [(0, 1), (1, 2), (2, 3), (3, 10)]:
    m = (np.abs(y_valid) >= qlo) & (np.abs(y_valid) < qhi)
    print(f"  |y| in [{qlo}, {qhi}): n={m.sum():5d}, RMSE={rmse(y_valid[m], best_fa_val[m]):.4f}, mean|pred|/mean|y|={np.mean(np.abs(best_fa_val[m]))/np.mean(np.abs(y_valid[m])):.3f}")
cell_cnt = np.sum(~np.isnan(R_full), axis=1)
va_ccnt = cell_cnt[va_c]
for lo, hi in [(0, 80), (80, 120), (120, 140), (140, 200)]:
    m = (va_ccnt >= lo) & (va_ccnt < hi)
    if m.sum() > 0:
        print(f"  cell_train_cnt in [{lo:3d}, {hi:3d}): n={m.sum():5d}, RMSE={rmse(y_valid[m], best_fa_val[m]):.4f}")
drug_cnt = np.sum(~np.isnan(R_full), axis=0)
va_dcnt = drug_cnt[va_d]
for lo, hi in [(0, 150), (150, 280), (280, 320), (320, 400)]:
    m = (va_dcnt >= lo) & (va_dcnt < hi)
    if m.sum() > 0:
        print(f"  drug_train_cnt in [{lo:3d}, {hi:3d}): n={m.sum():5d}, RMSE={rmse(y_valid[m], best_fa_val[m]):.4f}")
