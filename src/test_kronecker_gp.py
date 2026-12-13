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
# Build rich Cell Omics Kernels & Drug Fingerprint Kernels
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

def rbf_kernel(X, scale=1.0):
    d2 = cdist(X, X, metric="sqeuclidean")
    return np.exp(-d2 / (np.median(d2) * scale + 1e-8))

def lap_kernel(X, scale=1.0):
    d1 = cdist(X, X, metric="cityblock")
    return np.exp(-d1 / (np.median(d1) * scale + 1e-8))

def lin_kernel(X):
    K = X @ X.T
    return K / (np.mean(np.diag(K)) + 1e-8)

K_cell_omics = (
    0.40 * lin_kernel(X_expr)
    + 0.30 * rbf_kernel(X_expr, 1.0)
    + 0.10 * lin_kernel(X_cnv)
    + 0.10 * lin_kernel(X_mut)
    + 0.10 * (X_tis @ X_tis.T)
)
K_cell_omics = 0.5 * (K_cell_omics + K_cell_omics.T)

# Drug fingerprint kernels (Tanimoto + RBF + Linear)
fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
FP = drugs[fp_cols].values.astype(np.float64)
dot_fp = FP @ FP.T
n_fp = FP.sum(axis=1)
K_drug_tanimoto = dot_fp / np.maximum(n_fp[:, None] + n_fp[None, :] - dot_fp, 1e-8)
K_drug_fp = 0.5 * K_drug_tanimoto + 0.5 * rbf_kernel(FP, 1.0)
K_drug_fp = 0.5 * (K_drug_fp + K_drug_fp.T)


# =====================================================================
# Fast EM covariance estimator (with optional nonlinear eigenvalue cleaning)
# =====================================================================
def fit_em_cov(R_obs, em_shrink=0.10, n_iter=15):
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


def power_clean_cov(Sigma, corr_power=1.35):
    d_std = np.sqrt(np.maximum(np.diag(Sigma), 1e-8))
    C = Sigma / (d_std[:, None] * d_std[None, :])
    C = np.sign(C) * (np.abs(C) ** corr_power)
    np.fill_diagonal(C, 1.0)
    ev, ec = np.linalg.eigh(C)
    C = (ec * np.maximum(ev, 1e-4)) @ ec.T
    S = C * (d_std[:, None] * d_std[None, :])
    return 0.5 * (S + S.T)


# =====================================================================
# EXACT MULTI-KERNEL KRONECKER GAUSSIAN PROCESS VIA CONJUGATE GRADIENT!
# Solves (K_OO + diag(noise_O)) alpha_O = (y_O - mu_O)
# where K = sum_t w_t (A_t (x) B_t)  [A_t: N x N cell kernel, B_t: P x P drug kernel]
# Using exact vec-trick: (B_t (x) A_t) vec(V) = vec(A_t @ V @ B_t^T)
# =====================================================================
def solve_kronecker_gp(R_obs, mu_mat, terms, noise_mat, max_iter=150, tol=1e-6):
    """
    terms: list of (weight, K_cell (N,N), K_drug (P,P))
    noise_mat: (N, P) positive noise variance per entry
    Returns full (N, P) predicted matrix (posterior mean at all entries).
    """
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    r_obs = np.where(M, R_obs - mu_mat, 0.0)

    def matvec_full(V_mat):
        # V_mat is (N, P), nonzero only on M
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

    # Diagonal preconditioner for CG: diag(K) + noise
    diag_K = np.zeros((N, P), dtype=np.float64)
    for w, Kc, Kd in terms:
        if w == 0.0:
            continue
        dc = np.ones(N) if Kc is None else np.diag(Kc)
        dd = np.ones(P) if Kd is None else np.diag(Kd)
        diag_K += w * np.outer(dc, dd)
    inv_diag = np.where(M, 1.0 / (diag_K + noise_mat), 0.0)

    # Preconditioned Conjugate Gradient on observed entries M
    x = np.zeros((N, P), dtype=np.float64)
    b = r_obs
    r = b.copy()
    z = inv_diag * r
    p = z.copy()
    rz_old = np.sum(r * z)
    b_norm = np.sqrt(np.sum(b * b)) + 1e-12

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

    # Posterior mean at ALL entries: mu + K @ x
    P_hat = mu_mat + matvec_full(x)
    return P_hat, it + 1


# =====================================================================
# Precompute EM drug cov & cell cov per fold + full
# =====================================================================
print("Precomputing EM covariances for 5 folds + full...", flush=True)
t0 = time.time()
fold_em = []
for f in range(5):
    R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
    mu_k, S_k, Yf_k = fit_em_cov(R_tr, em_shrink=0.10, n_iter=15)
    fold_em.append((R_tr, mu_k, S_k, Yf_k))
mu_f, S_f, Yf_f = fit_em_cov(R_full, em_shrink=0.10, n_iter=15)
print(f"Done in {time.time()-t0:.1f}s", flush=True)


def build_kernels(R_obs, S_drug, Y_filled, cp=1.35, resp_gamma=0.6):
    N, P = R_obs.shape
    Kd_resp = power_clean_cov(S_drug, corr_power=cp)
    Kd_resp = Kd_resp / np.mean(np.diag(Kd_resp))

    # Cell response linear + RBF kernel
    Kc_lin = (Y_filled @ Y_filled.T) / P
    Kc_lin = Kc_lin / (np.mean(np.diag(Kc_lin)) + 1e-8)
    d2 = cdist(Y_filled, Y_filled, metric="sqeuclidean") / P
    Kc_rbf = np.exp(-resp_gamma * d2)
    Kc_resp = 0.55 * Kc_lin + 0.45 * Kc_rbf
    return Kc_resp, Kd_resp


print("\n=== TESTING MULTI-KERNEL KRONECKER GP CONFIGS ===", flush=True)
configs = [
    # (name, w_I_Kd, w_Kc_I, w_Kc_Kd, w_Kom_Kd, w_Kc_Kfp, w_Kom_Kfp, w_Kom_I, noise)
    ("1. Drug-only (I x Kd)",           1.0, 0.0, 0.0, 0.0,  0.0,  0.0,  0.0,  0.12),
    ("2. Cell-only (Kc x I + Kom x I)", 0.0, 1.0, 0.0, 0.0,  0.0,  0.0,  0.4,  0.25),
    ("3. Pure Kronecker (Kc x Kd)",     0.0, 0.0, 1.0, 0.0,  0.0,  0.0,  0.0,  0.20),
    ("4. Add (I x Kd + Kc x I)",        0.7, 0.5, 0.0, 0.0,  0.0,  0.0,  0.2,  0.18),
    ("5. Full Multi-Kron A",            0.5, 0.3, 0.5, 0.3,  0.05, 0.05, 0.1,  0.20),
    ("6. Full Multi-Kron B (low n)",    0.5, 0.3, 0.5, 0.3,  0.05, 0.05, 0.1,  0.12),
    ("7. Full Multi-Kron C (high Kron)",0.3, 0.2, 0.8, 0.4,  0.05, 0.05, 0.1,  0.15),
    ("8. Full Multi-Kron D (strong D)", 0.8, 0.2, 0.4, 0.35, 0.05, 0.05, 0.1,  0.15),
    ("9. Full Multi-Kron E (strong Om)",0.6, 0.2, 0.4, 0.60, 0.05, 0.05, 0.2,  0.15),
    ("10.Full Multi-Kron F (tight n)",  0.6, 0.2, 0.4, 0.50, 0.05, 0.05, 0.15, 0.10),
]

for name, w1, w2, w3, w4, w5, w6, w7, noise in configs:
    t0 = time.time()
    oof = np.zeros(len(train))
    iters = []
    for f in range(5):
        R_tr, mu_k, S_k, Yf_k = fold_em[f]
        Kc_r, Kd_r = build_kernels(R_tr, S_k, Yf_k, cp=1.35, resp_gamma=0.6)
        terms = [
            (w1, None, Kd_r),
            (w2, Kc_r, None),
            (w3, Kc_r, Kd_r),
            (w4, K_cell_omics, Kd_r),
            (w5, Kc_r, K_drug_fp),
            (w6, K_cell_omics, K_drug_fp),
            (w7, K_cell_omics, None),
        ]
        mu_mat = np.broadcast_to(mu_k[None, :], (N_CELLS, N_DRUGS))
        P_mat, it = solve_kronecker_gp(R_tr, mu_mat, terms, np.full((N_CELLS, N_DRUGS), noise))
        iters.append(it)
        m = folds == f
        oof[m] = P_mat[tr_c[m], tr_d[m]]

    Kc_rf, Kd_rf = build_kernels(R_full, S_f, Yf_f, cp=1.35, resp_gamma=0.6)
    terms_f = [
        (w1, None, Kd_rf),
        (w2, Kc_rf, None),
        (w3, Kc_rf, Kd_rf),
        (w4, K_cell_omics, Kd_rf),
        (w5, Kc_rf, K_drug_fp),
        (w6, K_cell_omics, K_drug_fp),
        (w7, K_cell_omics, None),
    ]
    mu_mat_f = np.broadcast_to(mu_f[None, :], (N_CELLS, N_DRUGS))
    P_full, itf = solve_kronecker_gp(R_full, mu_mat_f, terms_f, np.full((N_CELLS, N_DRUGS), noise))
    val = P_full[va_c, va_d]
    print(f"{name:34s}: 5F OOF={rmse(y_train, oof):.5f}, Valid={rmse(y_valid, val):.5f} (iters={int(np.mean(iters))}, {time.time()-t0:.1f}s)", flush=True)
