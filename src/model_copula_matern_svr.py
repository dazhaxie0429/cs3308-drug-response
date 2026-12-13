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
from scipy.stats import norm, rankdata
from sklearn.svm import SVR
from sklearn.linear_model import Ridge
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse, save_preds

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
R_full = build_matrix(train, N_CELLS, N_DRUGS)

# =====================================================================
# Omics & Fingerprint Kernels (including standardized 160 PCs for rare oncogenes!)
# =====================================================================
expr_cols = [c for c in kcells.columns if c.startswith("expr_")]
cnv_cols = [c for c in kcells.columns if c.startswith("cnv_")]
mut_cols = [c for c in kcells.columns if c.startswith("mut_")]
all_num_cols = expr_cols + cnv_cols + mut_cols

def norm_block(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    return Xc / (np.sqrt(np.mean(np.sum(Xc**2, axis=1))) + 1e-8)

X_expr = norm_block(kcells[expr_cols].values.astype(np.float64))
X_cnv = norm_block(kcells[cnv_cols].values.astype(np.float64))
X_mut = norm_block(kcells[mut_cols].values.astype(np.float64))
X_tis = pd.get_dummies(kcells["tissue_id"], dtype=np.float64).values

X_160_raw = kcells[all_num_cols].values.astype(np.float64)
X_160_std = (X_160_raw - X_160_raw.mean(0)) / (X_160_raw.std(0) + 1e-8)
X_160_std_blk = norm_block(X_160_std)

def rbf_k(X, scale=1.0):
    d2 = cdist(X, X, metric="sqeuclidean")
    return np.exp(-d2 / (np.median(d2) * scale + 1e-8))

def matern32_k(X, scale=1.0):
    d = cdist(X, X, metric="euclidean")
    r = np.sqrt(3.0) * d / (np.median(d) * scale + 1e-8)
    return (1.0 + r) * np.exp(-r)

def lap_k(X, scale=1.0):
    d1 = cdist(X, X, metric="cityblock")
    return np.exp(-d1 / (np.median(d1) * scale + 1e-8))

def lin_k(X):
    K = X @ X.T
    return K / (np.mean(np.diag(K)) + 1e-8)

def poly2_k(X, c0=1.0):
    K = (lin_k(X) + c0) ** 2
    return K / (np.mean(np.diag(K)) + 1e-8)

def rq_k(X, scale=1.0, alpha=1.0):
    """Rational Quadratic kernel (infinite scale mixture of RBFs!)."""
    d2 = cdist(X, X, metric="sqeuclidean")
    return (1.0 + d2 / (2.0 * alpha * np.median(d2) * scale + 1e-8)) ** (-alpha)

K_cell_omics = (
    0.18 * lin_k(X_expr)
    + 0.22 * rbf_k(X_expr, 1.0)
    + 0.14 * matern32_k(X_expr, 1.2)
    + 0.12 * poly2_k(X_expr, 1.0)
    + 0.10 * lap_k(X_expr, 1.0)
    + 0.08 * rbf_k(X_160_std_blk, 1.2)
    + 0.04 * rbf_k(X_cnv, 1.0)
    + 0.04 * rbf_k(X_mut, 1.0)
    + 0.08 * (X_tis @ X_tis.T)
)
K_cell_omics = 0.5 * (K_cell_omics + K_cell_omics.T)

fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
FP = drugs[fp_cols].values.astype(np.float64)
dot_fp = FP @ FP.T
n_fp = FP.sum(axis=1)
K_tanimoto = dot_fp / np.maximum(n_fp[:, None] + n_fp[None, :] - dot_fp, 1e-8)
K_drug_fp = 0.65 * K_tanimoto + 0.35 * rbf_k(FP, 1.0)
K_drug_fp = 0.5 * (K_drug_fp + K_drug_fp.T)


# =====================================================================
# Core Helpers
# =====================================================================
def fit_student_t_em(R_obs, em_shrink=0.10, n_iter=16, nu=35.0):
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
            O, U = obs_list[i], mis_list[i]
            if len(O) == 0: continue
            S_oo = Sigma[np.ix_(O, O)]
            cf = cho_factor(S_oo, lower=True, check_finite=False)
            diff_o = R_obs[i, O] - mu[O]
            sol_o = cho_solve(cf, diff_o, check_finite=False)
            if nu is not None:
                taus[i] = (nu + len(O)) / (nu + float(diff_o @ sol_o))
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


def exact_loo_std_and_pred(R_obs, mu, S):
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    P_hat = R_obs.copy()
    loo_err = np.full((N, P), np.nan, dtype=np.float64)
    cond_std = np.full((N, P), np.nan, dtype=np.float64)
    for i in range(N):
        O, U = np.where(M[i])[0], np.where(~M[i])[0]
        if len(O) == 0: continue
        S_oo = S[np.ix_(O, O)]
        cf = cho_factor(S_oo, lower=True, check_finite=False)
        diff_o = R_obs[i, O] - mu[O]
        z_o = cho_solve(cf, diff_o, check_finite=False)
        S_oo_inv = cho_solve(cf, np.eye(len(O)), check_finite=False)
        p_diag = np.maximum(np.diag(S_oo_inv), 1e-8)
        loo_err[i, O] = z_o / p_diag
        cond_std[i, O] = np.sqrt(1.0 / p_diag)
        if len(U) > 0:
            S_uo = S[np.ix_(U, O)]
            P_hat[i, U] = mu[U] + S_uo @ z_o
            W = cho_solve(cf, S_uo.T, check_finite=False)
            cond_std[i, U] = np.sqrt(np.maximum(np.diag(S)[U] - np.sum(S_uo * W.T, axis=1), 1e-5))
    return P_hat, loo_err, cond_std


def solve_gp(R_obs, mu_mat, terms, noise_mat, max_iter=200, tol=1e-6):
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    r_obs = np.where(M, R_obs - mu_mat, 0.0)

    def matvec_full(V_mat):
        out = np.zeros((N, P), dtype=np.float64)
        for w, Kc, Kd in terms:
            if w <= 1e-9: continue
            if Kc is None: out += w * (V_mat @ Kd.T)
            elif Kd is None: out += w * (Kc @ V_mat)
            else: out += w * ((Kc @ V_mat) @ Kd.T)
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


def run_2pass_matern_poly_gp(R_obs, n_passes=2, noise0=0.085, cp=1.35):
    """
    Wide-Scale + Matérn-3/2 + Poly-2 + Rational-Quadratic Hetero-GP!
    Also returns exact EM conditional std (N, P) for downstream uncertainty features!
    """
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    mu_k, S_k, _ = fit_student_t_em(R_obs, em_shrink=0.10, n_iter=16, nu=35.0)
    Sc_k = clean_cov_power(S_k, corr_power=cp)
    P_cur, loo_err, cond_std = exact_loo_std_and_pred(R_obs, mu_k, Sc_k)

    global_mse = np.nanmean(loo_err ** 2)
    d_cnt = np.sum(~np.isnan(loo_err), axis=0)
    c_cnt = np.sum(~np.isnan(loo_err), axis=1)
    d_mse = (np.nansum(loo_err ** 2, axis=0) + 25.0 * global_mse) / (d_cnt + 25.0)
    c_mse = (np.nansum(loo_err ** 2, axis=1) + 25.0 * global_mse) / (c_cnt + 25.0)
    psi_rel = d_mse / np.mean(d_mse)
    tau_rel = c_mse / np.mean(c_mse)
    w_d = (1.0 / np.sqrt(np.maximum(d_mse, 0.05)))
    w_d /= np.mean(w_d)
    w_c = (1.0 / np.sqrt(np.maximum(c_mse, 0.05)))
    w_c /= np.mean(w_c)

    Kd_cov = Sc_k / np.mean(np.diag(Sc_k))
    mu_mat = np.broadcast_to(mu_k[None, :], (N, P))
    nmat = noise0 * np.outer(tau_rel ** 0.4, psi_rel ** 0.95)

    for ps in range(n_passes):
        Y_clean = np.where(M, R_obs, P_cur)
        Yw_c = Y_clean * w_d[None, :]
        Yw_d = (Y_clean * w_c[:, None]).T

        Yc_d = Y_clean - Y_clean.mean(axis=0, keepdims=True)
        S_emp = 0.92 * ((Yc_d.T @ Yc_d) / N) + 0.08 * np.diag(np.diag((Yc_d.T @ Yc_d) / N))
        Kd_emp = clean_cov_power(S_emp, corr_power=cp)
        Kd_emp /= np.mean(np.diag(Kd_emp))

        Kd_base = 0.65 * Kd_cov + 0.35 * Kd_emp if ps > 0 else Kd_cov
        terms = [
            (0.65, None, Kd_base),
            (0.18, None, rbf_k(Yw_d, 1.8)),       # wide smooth RBF!
            (0.18, None, matern32_k(Yw_d, 1.3)),  # Matérn-3/2!
            (0.14, None, poly2_k(Yw_d, 1.2)),     # Poly-2 (captures nonlinear multiplicative/tail interaction!)
            (0.12, None, rq_k(Yw_d, 1.2, 1.0)),   # Rational Quadratic!
            (0.15, lin_k(Yw_c), None),
            (0.18, rbf_k(Yw_c, 1.8), None),
            (0.18, matern32_k(Yw_c, 1.3), None),
            (0.14, poly2_k(Yw_c, 1.2), None),
            (0.12, rq_k(Yw_c, 1.2, 1.0), None),
            (0.28, K_cell_omics, None),
            (0.04, None, K_drug_fp),
        ]
        P_cur, _ = solve_gp(R_obs, mu_mat, terms, nmat, max_iter=200)
    return P_cur, cond_std


# =====================================================================
# MODEL 1: WIDE MATÉRN-3/2 + POLY-2 + RQ HETERO-GP (m29_gp_v4_matern_poly)
# =====================================================================
print("=== MODEL 1: WIDE MATÉRN-3/2 + POLY-2 + RQ HETERO-GP ===", flush=True)
t0 = time.time()
oof_gp4 = np.zeros(len(train))
oof_cstd = np.zeros(len(train))
for f in range(5):
    R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
    P_k, cstd_k = run_2pass_matern_poly_gp(R_tr, n_passes=2, noise0=0.095, cp=1.35)
    m = folds == f
    oof_gp4[m] = P_k[tr_c[m], tr_d[m]]
    oof_cstd[m] = cstd_k[tr_c[m], tr_d[m]]
P_gp4_f, cstd_f = run_2pass_matern_poly_gp(R_full, n_passes=2, noise0=0.095, cp=1.35)
val_gp4 = P_gp4_f[va_c, va_d]
val_cstd = cstd_f[va_c, va_d]
print(f"GP_v4 (Wide Matérn+Poly2+RQ): 5F OOF={rmse(y_train, oof_gp4):.5f}, Valid={rmse(y_valid, val_gp4):.5f} ({time.time()-t0:.1f}s)", flush=True)
save_preds("m29_gp_v4_matern_poly", oof_gp4, val_gp4, {"oof": rmse(y_train, oof_gp4), "valid": rmse(y_valid, val_gp4)})
save_preds("aux_em_cond_std", oof_cstd, val_cstd)


# =====================================================================
# MODEL 2: COPULA MULTI-KERNEL HETERO-GP WITH EXACT GAUSS-HERMITE QUADRATURE!
# Directly fixes heavy negative tails on targeted drugs (D164, D215, D070)!
# =====================================================================
print("\n=== MODEL 2: GAUSSIAN COPULA MULTI-KERNEL HETERO-GP ===", flush=True)
gh_x, gh_w = np.polynomial.hermite.hermgauss(17)
gh_z = np.sqrt(2.0) * gh_x
gh_w = gh_w / np.sqrt(np.pi)

def run_copula_hetero_gp(R_obs):
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    Z_obs = np.full_like(R_obs, np.nan)
    sorted_z, sorted_v = [], []
    for d in range(P):
        obs = M[:, d]
        vals = R_obs[obs, d]
        u = (rankdata(vals) - 0.375) / (len(vals) + 0.25)
        z = norm.ppf(u)
        Z_obs[obs, d] = z
        order = np.argsort(z)
        sorted_z.append(z[order])
        sorted_v.append(vals[order])

    # Run 2-pass Matérn+Poly2 Hetero-GP in Gaussian Copula space Z!
    Z_mu, Z_sd = run_2pass_matern_poly_gp(Z_obs, n_passes=2, noise0=0.095, cp=1.35)
    # Calibrate conditional std slightly (GP uses cell+drug so Z_sd from drug-only EM is ~5% wider)
    Z_sd = Z_sd * 0.94

    P_hat = R_obs.copy()
    for d in range(P):
        U_c = np.where(~M[:, d])[0]
        if len(U_c) == 0: continue
        sz, sv = sorted_z[d], sorted_v[d]
        kt = max(5, len(sz) // 10)
        slo = (sv[kt] - sv[0]) / max(sz[kt] - sz[0], 1e-3)
        shi = (sv[-1] - sv[-1 - kt]) / max(sz[-1] - sz[-1 - kt], 1e-3)
        zq = Z_mu[U_c, d][:, None] + Z_sd[U_c, d][:, None] * gh_z[None, :]
        vq = np.interp(zq, sz, sv)
        b = zq < sz[0]
        a = zq > sz[-1]
        if b.any(): vq[b] = sv[0] + slo * (zq[b] - sz[0])
        if a.any(): vq[a] = sv[-1] + shi * (zq[a] - sz[-1])
        P_hat[U_c, d] = vq @ gh_w
    return P_hat

t0 = time.time()
oof_cgp = np.zeros(len(train))
for f in range(5):
    R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
    P_k = run_copula_hetero_gp(R_tr)
    m = folds == f
    oof_cgp[m] = P_k[tr_c[m], tr_d[m]]
val_cgp = run_copula_hetero_gp(R_full)[va_c, va_d]
print(f"Copula-Hetero-GP: 5F OOF={rmse(y_train, oof_cgp):.5f}, Valid={rmse(y_valid, val_cgp):.5f} ({time.time()-t0:.1f}s)", flush=True)
save_preds("m28_copula_hetero_gp", oof_cgp, val_cgp, {"oof": rmse(y_train, oof_cgp), "valid": rmse(y_valid, val_cgp)})


# =====================================================================
# MODEL 3: PER-DRUG NONLINEAR RBF-SVR ON OBSERVED RESPONSES + ALL 160 OMICS PCs!
# Each drug d gets its OWN nonlinear SVR (robust to outliers + custom biomarker weights)!
# =====================================================================
print("\n=== MODEL 3: PER-DRUG NONLINEAR RBF-SVR (ALL 231 OTHER DRUGS + ALL 160 OMICS PCs) ===", flush=True)
def run_perdrug_svr(R_obs):
    """
    For each drug d: build a strictly leak-free per-cell feature vector using ONLY
    the OTHER 231 drugs (imputed with cell mean, zero target leakage from column d!)
    + cell omics (both PCA-scaled AND unit-scaled 160 PCs + tissue) -> fit nonlinear RBF SVR!
    """
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    Y0 = np.where(M, R_obs, 0.0)
    c_cnt = np.maximum(M.sum(axis=1), 1.0)
    c_mean = Y0.sum(axis=1) / c_cnt

    # Cell-centered matrix (zeros on missing -> zero leak between drugs!)
    Y_res = np.where(M, R_obs - c_mean[:, None], 0.0)
    # Precompute base omics kernel & linear matrix
    # For each drug d, compute cell-cell similarity strictly excluding column d!
    # Fast trick: total dot product Y_res @ Y_res.T MINUS outer(Y_res[:, d], Y_res[:, d])!
    G_all = Y_res @ Y_res.T  # (N, N)
    sq_all = np.sum(Y_res ** 2, axis=1)  # (N,)
    om_k = K_cell_omics

    P_hat = R_obs.copy()
    for d in range(P):
        obs = np.where(M[:, d])[0]
        mis = np.where(~M[:, d])[0]
        if len(mis) == 0: continue
        # Strictly remove column d from G_all and sq_all!
        yd = Y_res[:, d]
        G_no_d = G_all - np.outer(yd, yd)
        sq_no_d = np.maximum(sq_all - yd ** 2, 1e-6)
        # Also remove column d from cell_mean!
        cm_no_d = np.where(M[:, d], (Y0.sum(axis=1) - Y0[:, d]) / np.maximum(c_cnt - 1.0, 1.0), c_mean)
        # Squared Euclidean distance on strictly other 231 drugs + cell mean term!
        d2_res = np.maximum(sq_no_d[:, None] + sq_no_d[None, :] - 2.0 * G_no_d, 0.0)
        d2_cm = (cm_no_d[:, None] - cm_no_d[None, :]) ** 2
        K_d_rbf = np.exp(-d2_res / (np.median(d2_res) * 1.4 + 1e-8))
        K_d_cm = np.exp(-d2_cm / (np.median(d2_cm) * 2.0 + 1e-8))
        K_d_lin = G_no_d / (np.mean(sq_no_d) + 1e-8) + np.outer(cm_no_d, cm_no_d) / (np.mean(cm_no_d**2) + 1e-8)

        # Combine into custom per-drug precomputed nonlinear kernel!
        K_tot = 0.35 * K_d_lin + 0.35 * K_d_rbf + 0.12 * K_d_cm + 0.18 * om_k
        svr = SVR(kernel="precomputed", C=1.6, epsilon=0.12)
        svr.fit(K_tot[np.ix_(obs, obs)], R_obs[obs, d])
        P_hat[mis, d] = svr.predict(K_tot[np.ix_(mis, obs)])
    return P_hat

t0 = time.time()
oof_svr = np.zeros(len(train))
for f in range(5):
    R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
    P_k = run_perdrug_svr(R_tr)
    m = folds == f
    oof_svr[m] = P_k[tr_c[m], tr_d[m]]
val_svr = run_perdrug_svr(R_full)[va_c, va_d]
print(f"PerDrug-Nonlinear-SVR: 5F OOF={rmse(y_train, oof_svr):.5f}, Valid={rmse(y_valid, val_svr):.5f} ({time.time()-t0:.1f}s)", flush=True)
save_preds("m27_perdrug_svr", oof_svr, val_svr, {"oof": rmse(y_train, oof_svr), "valid": rmse(y_valid, val_svr)})
