import os
import sys
import json
import time
import warnings
warnings.filterwarnings("ignore")

PROJECT_DIR = r"C:\Users\17507\.gemini\antigravity\scratch\cs3308-drug-response"
sys.path.insert(0, os.path.join(PROJECT_DIR, "py_pkgs"))
sys.path.insert(0, PROJECT_DIR)

CACHE_DIR = os.path.join(PROJECT_DIR, "data_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.stats import norm, rankdata
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse, save_preds, load_preds

t_global = time.time()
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

# Stratified 10-fold split inside train.csv (58.5% density = 119 drugs/cell, close to valid's 65%!)
# Note: 2 cells have 7 & 9 drugs; StratifiedKFold handles cleanly by placing 1 per fold.
folds_10 = get_known_cell_folds(train, n_splits=10, seed=42)
folds_5 = get_known_cell_folds(train, n_splits=5, seed=42)
R_full = build_matrix(train, N_CELLS, N_DRUGS)

# =====================================================================
# Static Omics & Drug Fingerprint Matrices
# =====================================================================
expr_cols = [c for c in kcells.columns if c.startswith("expr_")]
cnv_cols = [c for c in kcells.columns if c.startswith("cnv_")]
mut_cols = [c for c in kcells.columns if c.startswith("mut_")]
all_num_cols = expr_cols + cnv_cols + mut_cols

def norm_block(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    return Xc / (np.sqrt(np.mean(np.sum(Xc**2, axis=1))) + 1e-8)

X_expr_raw = kcells[expr_cols].values.astype(np.float64)
X_cnv_raw = kcells[cnv_cols].values.astype(np.float64)
X_mut_raw = kcells[mut_cols].values.astype(np.float64)
X_expr = norm_block(X_expr_raw)
X_cnv = norm_block(X_cnv_raw)
X_mut = norm_block(X_mut_raw)
tissue_codes = pd.Categorical(kcells["tissue_id"]).codes.astype(np.int32)
X_tis = pd.get_dummies(kcells["tissue_id"], dtype=np.float64).values

X_160_raw = kcells[all_num_cols].values.astype(np.float64)
X_160_std = (X_160_raw - X_160_raw.mean(0)) / (X_160_raw.std(0) + 1e-8)
X_187_std = np.hstack([X_160_std, (X_tis - X_tis.mean(0)) / (X_tis.std(0) + 1e-8)])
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

K_cell_omics = (
    0.18 * lin_k(X_expr)
    + 0.24 * rbf_k(X_expr, 1.0)
    + 0.14 * matern32_k(X_expr, 1.2)
    + 0.12 * poly2_k(X_expr, 1.0)
    + 0.10 * lap_k(X_expr, 1.0)
    + 0.06 * rbf_k(X_160_std_blk, 1.2)
    + 0.04 * rbf_k(X_cnv, 1.0)
    + 0.04 * rbf_k(X_mut, 1.0)
    + 0.08 * (X_tis @ X_tis.T)
)
K_cell_omics = 0.5 * (K_cell_omics + K_cell_omics.T)
K_cell_std160 = 0.5 * rbf_k(X_160_std_blk, 1.0) + 0.5 * lin_k(X_160_std_blk)

SIM_EXPR = rbf_k(X_expr, 1.0)
np.fill_diagonal(SIM_EXPR, -1.0)
SIM_MUTCNV = rbf_k(np.hstack([X_cnv, X_mut]), 1.0)
np.fill_diagonal(SIM_MUTCNV, -1.0)
SAME_TIS = (tissue_codes[:, None] == tissue_codes[None, :])
np.fill_diagonal(SAME_TIS, False)

fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
FP = drugs[fp_cols].values.astype(np.float64)
dot_fp = FP @ FP.T
n_fp = FP.sum(axis=1)
K_tanimoto = dot_fp / np.maximum(n_fp[:, None] + n_fp[None, :] - dot_fp, 1e-8)
K_drug_fp = 0.65 * K_tanimoto + 0.35 * rbf_k(FP, 1.0)
K_drug_fp = 0.5 * (K_drug_fp + K_drug_fp.T)
SIM_TAN = K_tanimoto.copy()
np.fill_diagonal(SIM_TAN, -1.0)
U_fp, s_fp, _ = np.linalg.svd(FP - FP.mean(0), full_matrices=False)
FP_PCA = U_fp[:, :12] * s_fp[:12]
FP_DENS = FP.mean(axis=1)

# =====================================================================
# Core Probabilistic & Kernel Engines
# =====================================================================
def fit_student_t_em(R_obs, em_shrink=0.10, n_iter=15, nu=35.0):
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


def solve_gp(R_obs, mu_mat, terms, noise_mat, max_iter=180, tol=1e-6):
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
    return mu_mat + matvec_full(x)


def fit_dual_cell_em(R_obs, em_shrink=0.20, omics_prior=0.25, n_iter=7, corr_power=1.25):
    Z = R_obs.T  # (P, N)
    P, N = Z.shape
    M = ~np.isnan(Z)
    mu = np.nan_to_num(np.nanmean(Z, axis=0), nan=0.0)
    Y0 = np.where(M, Z - mu, 0.0)
    C_cnt = M.T.astype(np.float64) @ M.astype(np.float64)
    Sigma = (Y0.T @ Y0) / np.maximum(C_cnt, 1.0)
    Sigma = 0.5 * (Sigma + Sigma.T)
    ev, ec = np.linalg.eigh(Sigma)
    Sigma = (ec * np.maximum(ev, 1e-3)) @ ec.T
    d_std = np.sqrt(np.maximum(np.diag(Sigma), 1e-6))
    Kom_sc = K_cell_omics * (d_std[:, None] * d_std[None, :])
    Sigma = (1.0 - em_shrink - omics_prior) * Sigma + em_shrink * np.diag(np.diag(Sigma)) + omics_prior * Kom_sc
    obs_list = [np.where(M[d])[0] for d in range(P)]
    mis_list = [np.where(~M[d])[0] for d in range(P)]
    for _ in range(n_iter):
        Z_t = np.where(M, Z, 0.0)
        C_acc = np.zeros((N, N), dtype=np.float64)
        for d in range(P):
            O, U = obs_list[d], mis_list[d]
            if len(U) == 0: continue
            cf = cho_factor(Sigma[np.ix_(O, O)], lower=True, check_finite=False)
            S_uo = Sigma[np.ix_(U, O)]
            W = cho_solve(cf, S_uo.T, check_finite=False)
            Z_t[d, U] = mu[U] + W.T @ (Z[d, O] - mu[O])
            C_acc[np.ix_(U, U)] += Sigma[np.ix_(U, U)] - S_uo @ W
        mu = Z_t.mean(axis=0)
        Zc = Z_t - mu
        S_new = (Zc.T @ Zc + C_acc) / P
        S_new = 0.5 * (S_new + S_new.T)
        d_std = np.sqrt(np.maximum(np.diag(S_new), 1e-6))
        Kom_sc = K_cell_omics * (d_std[:, None] * d_std[None, :])
        Sigma = (1.0 - em_shrink - omics_prior) * S_new + em_shrink * np.diag(np.diag(S_new)) + omics_prior * Kom_sc
    S_pred = clean_cov_power(Sigma, corr_power=corr_power)
    P_T = Z.copy()
    for d in range(P):
        O, U = obs_list[d], mis_list[d]
        if len(U) == 0: continue
        cf = cho_factor(S_pred[np.ix_(O, O)], lower=True, check_finite=False)
        P_T[d, U] = mu[U] + S_pred[np.ix_(U, O)] @ cho_solve(cf, Z[d, O] - mu[O], check_finite=False)
    return P_T.T


gh_x, gh_w = np.polynomial.hermite.hermgauss(15)
gh_z = np.sqrt(2.0) * gh_x
gh_w = gh_w / np.sqrt(np.pi)

def fit_copula_gp_fast(R_obs):
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    Z_obs = np.full_like(R_obs, np.nan)
    sz_list, sv_list = [], []
    for d in range(P):
        obs = M[:, d]
        vals = R_obs[obs, d]
        u = (rankdata(vals) - 0.375) / (len(vals) + 0.25)
        z = norm.ppf(u)
        Z_obs[obs, d] = z
        od = np.argsort(z)
        sz_list.append(z[od])
        sv_list.append(vals[od])
    mu_z, S_z, _ = fit_student_t_em(Z_obs, em_shrink=0.10, n_iter=12, nu=35.0)
    Sc_z = clean_cov_power(S_z, corr_power=1.35)
    # 1-pass Hetero GP in Z space
    Z_em = Z_obs.copy()
    Z_sd = np.ones((N, P)) * 0.6
    for i in range(N):
        O, U = np.where(M[i])[0], np.where(~M[i])[0]
        if len(U) == 0: continue
        cf = cho_factor(Sc_z[np.ix_(O, O)], lower=True, check_finite=False)
        S_uo = Sc_z[np.ix_(U, O)]
        Z_em[i, U] = mu_z[U] + S_uo @ cho_solve(cf, Z_obs[i, O] - mu_z[O], check_finite=False)
        W = cho_solve(cf, S_uo.T, check_finite=False)
        Z_sd[i, U] = np.sqrt(np.maximum(np.diag(Sc_z)[U] - np.sum(S_uo * W.T, axis=1), 1e-4)) * 0.94
    Yc = np.where(M, Z_obs, Z_em)
    Kd_z = Sc_z / np.mean(np.diag(Sc_z))
    terms = [
        (0.75, None, Kd_z), (0.18, None, rbf_k(Yc.T, 1.0)), (0.15, None, lap_k(Yc.T, 1.0)),
        (0.20, lin_k(Yc), None), (0.18, rbf_k(Yc, 1.0), None), (0.15, lap_k(Yc, 1.0), None),
        (0.25, K_cell_omics, None), (0.04, None, K_drug_fp),
    ]
    Z_mu = solve_gp(Z_obs, np.broadcast_to(mu_z[None, :], (N, P)), terms, np.full((N, P), 0.10), max_iter=150)
    P_hat = R_obs.copy()
    for d in range(P):
        Uc = np.where(~M[:, d])[0]
        if len(Uc) == 0: continue
        sz, sv = sz_list[d], sv_list[d]
        kt = max(5, len(sz) // 10)
        slo = (sv[kt] - sv[0]) / max(sz[kt] - sz[0], 1e-3)
        shi = (sv[-1] - sv[-1 - kt]) / max(sz[-1] - sz[-1 - kt], 1e-3)
        zq = Z_mu[Uc, d][:, None] + Z_sd[Uc, d][:, None] * gh_z[None, :]
        vq = np.interp(zq, sz, sv)
        b, a = zq < sz[0], zq > sz[-1]
        if b.any(): vq[b] = sv[0] + slo * (zq[b] - sz[0])
        if a.any(): vq[a] = sv[-1] + shi * (zq[a] - sz[-1])
        P_hat[Uc, d] = vq @ gh_w
    return P_hat


def shrunk_corr(Mat, m_shrink=18.0):
    Mm = ~np.isnan(Mat)
    mu = np.nan_to_num(np.nanmean(Mat, axis=0), nan=0.0)
    Yc = np.where(Mm, Mat - mu, 0.0)
    cnt = Mm.T.astype(np.float64) @ Mm.astype(np.float64)
    cov = Yc.T @ Yc
    var_i = (Yc ** 2).T @ Mm.astype(np.float64)
    corr = cov / np.sqrt(np.maximum(var_i * var_i.T, 1e-8))
    corr = corr * (cnt / (cnt + m_shrink))
    np.fill_diagonal(corr, -2.0)
    return np.nan_to_num(corr, nan=0.0)


def weighted_median_rows(vals, weights):
    """Vectorized weighted median across axis=1 for small K (e.g. K=7 or K=15)."""
    order = np.argsort(vals, axis=1)
    vs = np.take_along_axis(vals, order, axis=1)
    ws = np.take_along_axis(weights, order, axis=1)
    wsum = np.maximum(ws.sum(axis=1, keepdims=True), 1e-12)
    cdf = np.cumsum(ws, axis=1) / wsum
    idx = np.argmax(cdf >= 0.5, axis=1)
    return vs[np.arange(len(vals)), idx]


# =====================================================================
# MASTER OUT-OF-CONTEXT FEATURE + MULTI-MODEL EXTRACTOR FOR ONE SPLIT!
# =====================================================================
def extract_super_block(R_ctx, c_arr, d_arr, drug_clusters_dict, cell_clusters_dict):
    """
    Given strictly observed context R_ctx (pairs (c_arr, d_arr) MUST NOT be in R_ctx!),
    fits ALL 9 distinct probabilistic/kernel models + extracts exact Schur Kriging decompositions,
    outlier-robust medians/Winsorized features, hierarchical 2D co-cluster features,
    all-160-PC rare-oncogene per-drug biomarker projections, and rich neighbor features!
    """
    N, P = R_ctx.shape
    M = ~np.isnan(R_ctx)
    Y0 = np.where(M, R_ctx, 0.0)
    n_rows = len(c_arr)

    # --- A. Student-t EM (nu=35, sh=0.10) + Exact Schur Decomposition & LOO Noise ---
    mu_em, S_em, _ = fit_student_t_em(R_ctx, em_shrink=0.10, n_iter=15, nu=35.0)
    Sc_em = clean_cov_power(S_em, corr_power=1.35)
    Sc_raw = S_em.copy()

    # Exact LOO residuals on R_ctx + Exact Kriging predictions & Schur Weight Decompositions on (c_arr, d_arr)!
    P_stem = R_ctx.copy()
    P_stem_raw = R_ctx.copy()
    loo_err = np.full((N, P), np.nan, dtype=np.float64)
    cond_std_mat = np.full((N, P), 0.6, dtype=np.float64)

    # Pre-group target pairs by cell c for exact Schur Kriging weight decomposition!
    order_c = np.argsort(c_arr)
    c_sorted = c_arr[order_c]
    c_splits = np.searchsorted(c_sorted, np.arange(N + 1))

    krig_feats = {k: np.zeros(n_rows, dtype=np.float64) for k in [
        "krig_top1_w", "krig_top2_w", "krig_top3_w",
        "krig_top1_val", "krig_top2_val", "krig_top3_val",
        "krig_top1_contrib", "krig_top2_contrib", "krig_top3_contrib",
        "krig_max_pos_c", "krig_min_neg_c", "krig_sum_pos_c", "krig_sum_neg_c",
        "krig_sum_abs_w", "krig_herf", "krig_top12_diff",
        "krig_wmed7", "krig_winsor_pred",
    ]}

    for i in range(N):
        O = np.where(M[i])[0]
        U = np.where(~M[i])[0]
        if len(O) == 0: continue
        S_oo = Sc_em[np.ix_(O, O)]
        cf = cho_factor(S_oo, lower=True, check_finite=False)
        diff_o = R_ctx[i, O] - mu_em[O]
        z_o = cho_solve(cf, diff_o, check_finite=False)
        S_oo_inv = cho_solve(cf, np.eye(len(O)), check_finite=False)
        p_diag = np.maximum(np.diag(S_oo_inv), 1e-8)
        loo_err[i, O] = z_o / p_diag
        cond_std_mat[i, O] = np.sqrt(1.0 / p_diag)
        if len(U) > 0:
            S_uo = Sc_em[np.ix_(U, O)]
            W_uo = cho_solve(cf, S_uo.T, check_finite=False)  # (|O|, |U|)
            P_stem[i, U] = mu_em[U] + S_uo @ z_o
            cond_std_mat[i, U] = np.sqrt(np.maximum(np.diag(Sc_em)[U] - np.sum(S_uo * W_uo.T, axis=1), 1e-5))
            # Un-powered raw cov prediction
            cf_raw = cho_factor(Sc_raw[np.ix_(O, O)], lower=True, check_finite=False)
            P_stem_raw[i, U] = mu_em[U] + Sc_raw[np.ix_(U, O)] @ cho_solve(cf_raw, diff_o, check_finite=False)

            # Extract exact Schur Kriging weight decompositions ONLY for queried pairs (i, d) in (c_arr, d_arr)!
            p0, p1 = c_splits[i], c_splits[i + 1]
            if p0 < p1:
                ridx = order_c[p0:p1]
                ds_q = d_arr[ridx]
                # Map ds_q into positions in U
                u_pos = np.searchsorted(U, ds_q)
                Wq = W_uo[:, u_pos].T  # (n_q, |O|) exact Kriging weights for each target drug!
                yo_vals = R_ctx[i, O]  # (|O|,)
                yo_diff = diff_o
                yo_win = np.clip(diff_o, -2.2, 2.2)
                contribs = Wq * yo_diff[None, :]  # (n_q, |O|)

                krig_feats["krig_winsor_pred"][ridx] = mu_em[ds_q] + (Wq @ yo_win)
                krig_feats["krig_sum_abs_w"][ridx] = np.abs(Wq).sum(axis=1)
                krig_feats["krig_herf"][ridx] = (Wq ** 2).sum(axis=1)
                krig_feats["krig_max_pos_c"][ridx] = contribs.max(axis=1)
                krig_feats["krig_min_neg_c"][ridx] = contribs.min(axis=1)
                krig_feats["krig_sum_pos_c"][ridx] = np.maximum(contribs, 0.0).sum(axis=1)
                krig_feats["krig_sum_neg_c"][ridx] = np.minimum(contribs, 0.0).sum(axis=1)

                # Sort observed drugs by |weight| descending (or positive weight descending!)
                w_ord = np.argsort(Wq, axis=1)[:, ::-1]  # largest positive Kriging weights!
                k7 = min(7, len(O))
                top7 = w_ord[:, :k7]
                w7 = np.maximum(np.take_along_axis(Wq, top7, axis=1), 1e-6)
                v7 = yo_vals[top7]
                c7 = np.take_along_axis(contribs, top7, axis=1)
                krig_feats["krig_wmed7"][ridx] = weighted_median_rows(v7, w7)
                for kk in range(min(3, k7)):
                    krig_feats[f"krig_top{kk+1}_w"][ridx] = np.take_along_axis(Wq, top7[:, kk:kk+1], axis=1)[:, 0]
                    krig_feats[f"krig_top{kk+1}_val"][ridx] = v7[:, kk]
                    krig_feats[f"krig_top{kk+1}_contrib"][ridx] = c7[:, kk]
                if k7 >= 2:
                    krig_feats["krig_top12_diff"][ridx] = np.abs(v7[:, 0] - v7[:, 1])

    # Heteroscedastic noise estimates from exact LOO!
    global_mse = np.nanmean(loo_err ** 2)
    d_cnt_l = np.sum(~np.isnan(loo_err), axis=0)
    c_cnt_l = np.sum(~np.isnan(loo_err), axis=1)
    d_mse = (np.nansum(loo_err ** 2, axis=0) + 25.0 * global_mse) / (d_cnt_l + 25.0)
    c_mse = (np.nansum(loo_err ** 2, axis=1) + 25.0 * global_mse) / (c_cnt_l + 25.0)
    psi_rel = d_mse / np.mean(d_mse)
    tau_rel = c_mse / np.mean(c_mse)
    w_d = 1.0 / np.sqrt(np.maximum(d_mse, 0.05)); w_d /= np.mean(w_d)
    w_c = 1.0 / np.sqrt(np.maximum(c_mse, 0.05)); w_c /= np.mean(w_c)

    # --- B. 3-Pass Hetero Multi-Kernel GP + Specialized GP Variants! ---
    Kd_cov = Sc_em / np.mean(np.diag(Sc_em))
    mu_mat = np.broadcast_to(mu_em[None, :], (N, P))
    nmat = 0.09 * np.outer(tau_rel ** 0.4, psi_rel ** 0.95)
    P_gp = P_stem.copy()
    for ps in range(3):
        Y_cl = np.where(M, R_ctx, P_gp)
        Yw_c = Y_cl * w_d[None, :]
        Yw_d = (Y_cl * w_c[:, None]).T
        Yc_d = Y_cl - Y_cl.mean(axis=0, keepdims=True)
        S_emp = 0.92 * ((Yc_d.T @ Yc_d) / N) + 0.08 * np.diag(np.diag((Yc_d.T @ Yc_d) / N))
        Kd_emp = clean_cov_power(S_emp, corr_power=1.35)
        Kd_emp /= np.mean(np.diag(Kd_emp))
        Kd_main = 0.65 * Kd_cov + 0.35 * Kd_emp if ps > 0 else Kd_cov
        terms = [
            (0.75, None, Kd_main), (0.20, None, rbf_k(Yw_d, 1.0)), (0.20, None, lap_k(Yw_d, 1.0)),
            (0.20, lin_k(Yw_c), None), (0.20, rbf_k(Yw_c, 1.0), None), (0.15, lap_k(Yw_c, 1.0), None),
            (0.26, K_cell_omics, None), (0.04, None, K_drug_fp),
        ]
        P_gp = solve_gp(R_ctx, mu_mat, terms, nmat, max_iter=180)

    # Build specialized GP variants from Pass-3 cleaned Y_cl (blazingly fast, ~0.4s each!)
    Y_cl = np.where(M, R_ctx, P_gp)
    Yw_c = Y_cl * w_d[None, :]
    Yw_d = (Y_cl * w_c[:, None]).T
    Yc_d = Y_cl - Y_cl.mean(axis=0, keepdims=True)
    S_emp = 0.92 * ((Yc_d.T @ Yc_d) / N) + 0.08 * np.diag(np.diag((Yc_d.T @ Yc_d) / N))
    Kd_emp = clean_cov_power(S_emp, corr_power=1.35); Kd_emp /= np.mean(np.diag(Kd_emp))
    Kd_main = 0.65 * Kd_cov + 0.35 * Kd_emp

    # 1. Wide Matérn + Poly2 GP
    P_gp_wide = solve_gp(R_ctx, mu_mat, [
        (0.65, None, Kd_main), (0.18, None, rbf_k(Yw_d, 1.8)), (0.18, None, matern32_k(Yw_d, 1.3)), (0.14, None, poly2_k(Yw_d, 1.2)),
        (0.15, lin_k(Yw_c), None), (0.18, rbf_k(Yw_c, 1.8), None), (0.18, matern32_k(Yw_c, 1.3), None), (0.14, poly2_k(Yw_c, 1.2), None),
        (0.28, K_cell_omics, None), (0.04, None, K_drug_fp),
    ], nmat, max_iter=160)

    # 2. Sharp Local GP (captures sharp pockets!)
    P_gp_sharp = solve_gp(R_ctx, mu_mat, [
        (0.25, None, Kd_main), (0.40, None, rbf_k(Yw_d, 0.40)), (0.40, None, lap_k(Yw_d, 0.45)),
        (0.10, lin_k(Yw_c), None), (0.35, rbf_k(Yw_c, 0.40), None), (0.35, lap_k(Yw_c, 0.45), None),
        (0.30, K_cell_omics, None), (0.05, None, K_drug_fp),
    ], nmat * 1.2, max_iter=140)

    # 3. Pure Drug-Side GP & Pure Cell-Side GP (disentangles drug vs cell signal!)
    P_gp_drug = solve_gp(R_ctx, mu_mat, [
        (0.80, None, Kd_main), (0.20, None, rbf_k(Yw_d, 1.0)), (0.20, None, lap_k(Yw_d, 1.0)), (0.05, None, K_drug_fp),
    ], nmat, max_iter=120)
    P_gp_cell = solve_gp(R_ctx, mu_mat, [
        (0.30, lin_k(Yw_c), None), (0.30, rbf_k(Yw_c, 1.0), None), (0.25, lap_k(Yw_c, 1.0), None), (0.35, K_cell_omics, None),
    ], nmat * 1.4, max_iter=140)

    # 4. Dual Cell-Side EM & Copula-GP!
    P_dual_cem = fit_dual_cell_em(R_ctx, em_shrink=0.20, omics_prior=0.25, n_iter=7, corr_power=1.25)
    P_cop_gp = fit_copula_gp_fast(R_ctx)

    # 5. Cell-Blind Omics Multi-Kernel KRR (both PCA-scaled AND all-160 standardized rare-oncogene kernel!)
    P_om_krr = np.zeros((N, P))
    P_om_std = np.zeros((N, P))
    for d in range(P):
        obs = np.where(M[:, d])[0]
        mu_d = R_ctx[obs, d].mean()
        cf1 = cho_factor(K_cell_omics[np.ix_(obs, obs)] + 1.2 * np.eye(len(obs)), lower=True, check_finite=False)
        P_om_krr[:, d] = mu_d + K_cell_omics[:, obs] @ cho_solve(cf1, R_ctx[obs, d] - mu_d, check_finite=False)
        cf2 = cho_factor(K_cell_std160[np.ix_(obs, obs)] + 2.5 * np.eye(len(obs)), lower=True, check_finite=False)
        P_om_std[:, d] = mu_d + K_cell_std160[:, obs] @ cho_solve(cf2, R_ctx[obs, d] - mu_d, check_finite=False)

    # --- C. ALL-160-PC RARE-ONCOGENE PER-DRUG BIOMARKER RESIDUAL PROJECTIONS (ZERO LEAK!) ---
    # Using exact LOO residuals of Student-t EM inside R_ctx -> select top-K rare oncogene PCs per drug!
    P_bio_top5 = np.zeros((N, P))
    P_bio_top15 = np.zeros((N, P))
    P_bio_all = np.zeros((N, P))
    I187 = np.eye(X_187_std.shape[1])
    for d in range(P):
        obs = np.where(M[:, d] & (~np.isnan(loo_err[:, d])))[0]
        if len(obs) < 20: continue
        Xo = X_187_std[obs]
        yo = loo_err[obs, d]
        yc = yo - yo.mean()
        Xc = Xo - Xo.mean(0)
        rs = np.abs((Xc.T @ yc) / (np.sqrt((Xc**2).sum(0) * (yc**2).sum()) + 1e-8))
        # Top-5 sparse oncogene Ridge
        t5 = np.argsort(rs)[-5:]
        X5 = X_187_std[:, t5]
        w5 = np.linalg.solve(X5[obs].T @ X5[obs] + 35.0 * np.eye(5), X5[obs].T @ yc)
        P_bio_top5[:, d] = X5 @ w5
        # Top-15 Ridge
        t15 = np.argsort(rs)[-15:]
        X15 = X_187_std[:, t15]
        w15 = np.linalg.solve(X15[obs].T @ X15[obs] + 90.0 * np.eye(15), X15[obs].T @ yc)
        P_bio_top15[:, d] = X15 @ w15
        # All 187 heavy Ridge
        wa = np.linalg.solve(Xo.T @ Xo + 400.0 * I187, Xo.T @ yc)
        P_bio_all[:, d] = X_187_std @ wa

    # --- D. Rich Neighbor, Outlier-Robust Median/IQR, and 2D Co-Cluster Features! ---
    c_cnt_all = np.maximum(M.sum(axis=1).astype(np.float64), 1.0)
    c_mean_all = Y0.sum(axis=1) / c_cnt_all
    c_std_all = np.sqrt(np.maximum((Y0 ** 2).sum(axis=1) / c_cnt_all - c_mean_all ** 2, 1e-5))
    c_skew_all = pd.DataFrame(R_ctx).skew(axis=1).fillna(0.0).values
    c_fneg15 = ((R_ctx < -1.5) & M).sum(axis=1) / c_cnt_all
    c_fneg25 = ((R_ctx < -2.5) & M).sum(axis=1) / c_cnt_all
    c_fpos15 = ((R_ctx > 1.5) & M).sum(axis=1) / c_cnt_all
    c_q05 = np.nanpercentile(R_ctx, 5, axis=1)
    c_q10 = np.nanpercentile(R_ctx, 10, axis=1)
    c_q90 = np.nanpercentile(R_ctx, 90, axis=1)
    c_q95 = np.nanpercentile(R_ctx, 95, axis=1)

    d_cnt_all = np.maximum(M.sum(axis=0).astype(np.float64), 1.0)
    d_skew_all = pd.DataFrame(R_ctx).skew(axis=0).fillna(0.0).values
    d_kurt_all = pd.DataFrame(R_ctx).kurt(axis=0).fillna(0.0).values
    d_q05 = np.nanpercentile(R_ctx, 5, axis=0)
    d_q10 = np.nanpercentile(R_ctx, 10, axis=0)
    d_q90 = np.nanpercentile(R_ctx, 90, axis=0)
    d_q95 = np.nanpercentile(R_ctx, 95, axis=0)

    R_res = R_ctx - c_mean_all[:, None]
    CORR_RAW = shrunk_corr(R_ctx, m_shrink=18.0)
    CORR_RES = shrunk_corr(R_res, m_shrink=18.0)
    CORR_CELL = shrunk_corr(R_res.T, m_shrink=22.0)
    CORR_CRAW = shrunk_corr(R_ctx.T, m_shrink=22.0)

    ord_draw = np.argsort(CORR_RAW, axis=1)[:, ::-1]
    ord_dres = np.argsort(CORR_RES, axis=1)[:, ::-1]
    ord_dneg = np.argsort(CORR_RES, axis=1)
    ord_dtan = np.argsort(SIM_TAN, axis=1)[:, ::-1]
    ord_cresp = np.argsort(CORR_CELL, axis=1)[:, ::-1]
    ord_craw = np.argsort(CORR_CRAW, axis=1)[:, ::-1]
    ord_cexpr = np.argsort(SIM_EXPR, axis=1)[:, ::-1]
    ord_cmut = np.argsort(SIM_MUTCNV, axis=1)[:, ::-1]

    # Fast Pass-3 SVD embeddings
    U_s, s_s, Vt_s = np.linalg.svd(Y_cl - Y_cl.mean(axis=1, keepdims=True), full_matrices=False)
    U_emb = U_s[:, :16] * np.sqrt(s_s[:16])[None, :]
    V_emb = Vt_s[:16].T * np.sqrt(s_s[:16])[None, :]

    feats = {
        "drug_id": d_arr.astype(np.int32),
        "cell_id": c_arr.astype(np.int32),
        "tissue_id": tissue_codes[c_arr],
        "d_clus_12": drug_clusters_dict[12][d_arr],
        "d_clus_28": drug_clusters_dict[28][d_arr],
        "d_clus_60": drug_clusters_dict[60][d_arr],
        "c_clus_12": cell_clusters_dict[12][c_arr],
        "c_clus_28": cell_clusters_dict[28][c_arr],
        "c_clus_60": cell_clusters_dict[60][c_arr],
        # Base model predictions (all strictly out-of-context!)
        "m_gp3": P_gp[c_arr, d_arr],
        "m_gp_wide": P_gp_wide[c_arr, d_arr],
        "m_gp_sharp": P_gp_sharp[c_arr, d_arr],
        "m_gp_drug": P_gp_drug[c_arr, d_arr],
        "m_gp_cell": P_gp_cell[c_arr, d_arr],
        "m_stem": P_stem[c_arr, d_arr],
        "m_stem_raw": P_stem_raw[c_arr, d_arr],
        "m_dual_cem": P_dual_cem[c_arr, d_arr],
        "m_cop_gp": P_cop_gp[c_arr, d_arr],
        "m_om_krr": P_om_krr[c_arr, d_arr],
        "m_om_std160": P_om_std[c_arr, d_arr],
        "em_cond_std": cond_std_mat[c_arr, d_arr],
        "d_psi_est": psi_rel[d_arr],
        "c_tau_est": tau_rel[c_arr],
        "bio_top5": P_bio_top5[c_arr, d_arr],
        "bio_top15": P_bio_top15[c_arr, d_arr],
        "bio_all187": P_bio_all[c_arr, d_arr],
        # Cell & drug distributional stats
        "c_mean": c_mean_all[c_arr], "c_std": c_std_all[c_arr], "c_skew": c_skew_all[c_arr],
        "c_cnt_frac": c_cnt_all[c_arr] / float(P),
        "c_fneg15": c_fneg15[c_arr], "c_fneg25": c_fneg25[c_arr], "c_fpos15": c_fpos15[c_arr],
        "c_q05": c_q05[c_arr], "c_q10": c_q10[c_arr], "c_q90": c_q90[c_arr], "c_q95": c_q95[c_arr],
        "d_cnt_frac": d_cnt_all[d_arr] / float(N),
        "d_skew": d_skew_all[d_arr], "d_kurt": d_kurt_all[d_arr],
        "d_q05": d_q05[d_arr], "d_q10": d_q10[d_arr], "d_q90": d_q90[d_arr], "d_q95": d_q95[d_arr],
        "fp_dens": FP_DENS[d_arr],
        "svd_dot8": np.sum(U_emb[c_arr, :8] * V_emb[d_arr, :8], axis=1),
        "svd_dot16": np.sum(U_emb[c_arr, :16] * V_emb[d_arr, :16], axis=1),
    }
    feats.update(krig_feats)

    # Hierarchical 2D Co-Cluster OOC stats!
    for K in [12, 28, 60]:
        dc = drug_clusters_dict[K]
        cc = cell_clusters_dict[K]
        # Cell c's stats on drug d's pathway cluster (pairs not in R_ctx so automatically OOC!)
        d_cl_mean = np.zeros(n_rows)
        d_cl_med = np.zeros(n_rows)
        d_cl_min = np.zeros(n_rows)
        d_cl_std = np.zeros(n_rows)
        for g in range(1, K + 1):
            cols_g = np.where(dc == g)[0]
            sel_rows = np.where(dc[d_arr] == g)[0]
            if len(sel_rows) == 0 or len(cols_g) == 0: continue
            sub = R_ctx[c_arr[sel_rows][:, None], cols_g[None, :]]  # NaN on missing & target!
            cnt_g = np.sum(~np.isnan(sub), axis=1)
            has_g = cnt_g > 0
            d_cl_mean[sel_rows] = np.where(has_g, np.nan_to_num(np.nanmean(sub, axis=1), nan=0.0), c_mean_all[c_arr[sel_rows]])
            d_cl_med[sel_rows] = np.where(has_g, np.nan_to_num(np.nanmedian(sub, axis=1), nan=0.0), c_mean_all[c_arr[sel_rows]])
            d_cl_min[sel_rows] = np.where(has_g, np.nan_to_num(np.nanmin(sub, axis=1), nan=0.0), c_mean_all[c_arr[sel_rows]])
            d_cl_std[sel_rows] = np.where(cnt_g > 1, np.nan_to_num(np.nanstd(sub, axis=1), nan=0.5), 0.5)
        feats[f"dcl{K}_mean"] = d_cl_mean
        feats[f"dcl{K}_med"] = d_cl_med
        feats[f"dcl{K}_min"] = d_cl_min
        if K == 28:
            feats[f"dcl{K}_std"] = d_cl_std

        # Drug d's stats on cell c's subtype cluster!
        c_cl_mean = np.zeros(n_rows)
        c_cl_med = np.zeros(n_rows)
        c_cl_min = np.zeros(n_rows)
        for g in range(1, K + 1):
            rows_g = np.where(cc == g)[0]
            sel_rows = np.where(cc[c_arr] == g)[0]
            if len(sel_rows) == 0 or len(rows_g) == 0: continue
            sub = R_ctx[rows_g[:, None], d_arr[sel_rows][None, :]].T  # (n_sel, n_rows_g)
            cnt_g = np.sum(~np.isnan(sub), axis=1)
            has_g = cnt_g > 0
            c_cl_mean[sel_rows] = np.where(has_g, np.nan_to_num(np.nanmean(sub, axis=1), nan=0.0), 0.0)
            c_cl_med[sel_rows] = np.where(has_g, np.nan_to_num(np.nanmedian(sub, axis=1), nan=0.0), 0.0)
            c_cl_min[sel_rows] = np.where(has_g, np.nan_to_num(np.nanmin(sub, axis=1), nan=0.0), 0.0)
        feats[f"ccl{K}_mean"] = c_cl_mean
        feats[f"ccl{K}_med"] = c_cl_med
        if K == 28:
            feats[f"ccl{K}_min"] = c_cl_min

    # Neighbor features (with Outlier-Robust Medians, Pow-9, Top-1..3!)
    nbr_names = [
        "raw_top1_v", "raw_top1_r", "raw_top2_v", "raw_top2_r", "raw_top3_v", "raw_top3_r",
        "raw_k5_wm", "raw_k5_med", "raw_k5_min", "raw_k5_max", "raw_k5_std", "raw_k5_mr",
        "raw_k12_wm", "raw_k12_med", "raw_pow3_wm", "raw_pow6_wm", "raw_pow9_wm",
        "res_top1_v", "res_top1_r", "res_top2_v", "res_top2_r", "res_top3_v", "res_top3_r",
        "res_k5_wm", "res_k5_med", "res_k5_min", "res_k5_max", "res_k5_std",
        "res_k12_wm", "res_pow3_wm", "res_pow6_wm", "res_pow9_wm", "res_global_top1_obs", "res_global_top2_obs",
        "neg_k5_wm", "neg_top1_v", "tan_top1_v", "tan_top1_s", "tan_k5_wm",
        "cell_res_k5_wm", "cell_res_k7_med", "cell_res_k15_wm", "cell_res_k30_wm",
        "cell_res_k5_min", "cell_res_k5_max", "cell_res_k5_std", "cell_res_top1_r",
        "cell_raw_k5_wm", "cell_raw_k15_wm", "cell_expr_k5_wm", "cell_expr_k15_wm", "cell_mut_k10_wm",
        "same_tis_mean", "same_tis_med", "same_tis_std", "same_tis_min", "same_tis_cnt",
    ]
    out_n = {k: np.zeros(n_rows, dtype=np.float64) for k in nbr_names}

    order_d = np.argsort(d_arr)
    d_sorted = d_arr[order_d]
    d_splits = np.searchsorted(d_sorted, np.arange(P + 1))

    for d in range(P):
        i0, i1 = d_splits[d], d_splits[d + 1]
        if i0 == i1: continue
        ridx = order_d[i0:i1]
        cs = c_arr[ridx]
        mc_sub = M[cs].copy()
        mc_sub[:, d] = False
        yc_sub = np.where(mc_sub, Y0[cs], 0.0)
        cm_sub = c_mean_all[cs][:, None]
        yres_sub = np.where(mc_sub, yc_sub - cm_sub, 0.0)

        od = ord_draw[d]
        rd = CORR_RAW[d, od]
        m_o = mc_sub[:, od]
        v_o = yc_sub[:, od]
        rk = np.cumsum(m_o, axis=1) * m_o
        for ki, kn in [(1, "raw_top1"), (2, "raw_top2"), (3, "raw_top3")]:
            sel = (rk == ki)
            has = sel.any(axis=1)
            out_n[f"{kn}_v"][ridx] = np.where(has, (v_o * sel).sum(axis=1), cm_sub[:, 0])
            out_n[f"{kn}_r"][ridx] = np.where(has, (rd[None, :] * sel).sum(axis=1), 0.0)
        rp = np.maximum(rd, 0.0)[None, :]
        for K, tag in [(5, "k5"), (12, "k12")]:
            sel = (rk >= 1) & (rk <= K)
            w = rp * sel
            out_n[f"raw_{tag}_wm"][ridx] = (w * v_o).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-8)
            vm = np.where(sel, v_o, np.nan)
            out_n[f"raw_{tag}_med"][ridx] = np.nan_to_num(np.nanmedian(vm, axis=1), nan=0.0)
            if K == 5:
                out_n["raw_k5_min"][ridx] = np.nan_to_num(np.nanmin(vm, axis=1), nan=0.0)
                out_n["raw_k5_max"][ridx] = np.nan_to_num(np.nanmax(vm, axis=1), nan=0.0)
                out_n["raw_k5_std"][ridx] = np.nan_to_num(np.nanstd(vm, axis=1), nan=0.0)
                out_n["raw_k5_mr"][ridx] = w.sum(axis=1) / np.maximum(sel.sum(axis=1), 1.0)
        for pw in [3, 6, 9]:
            w = (rp ** pw) * m_o
            out_n[f"raw_pow{pw}_wm"][ridx] = (w * v_o).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-8)

        orr = ord_dres[d]
        rrd = CORR_RES[d, orr]
        mr_o = mc_sub[:, orr]
        vr_o = yres_sub[:, orr]
        rkr = np.cumsum(mr_o, axis=1) * mr_o
        out_n["res_global_top1_obs"][ridx] = mr_o[:, 0].astype(np.float64)
        out_n["res_global_top2_obs"][ridx] = mr_o[:, 1].astype(np.float64)
        for ki, kn in [(1, "res_top1"), (2, "res_top2"), (3, "res_top3")]:
            sel = (rkr == ki)
            has = sel.any(axis=1)
            out_n[f"{kn}_v"][ridx] = np.where(has, (vr_o * sel).sum(axis=1), 0.0)
            out_n[f"{kn}_r"][ridx] = np.where(has, (rrd[None, :] * sel).sum(axis=1), 0.0)
        rrp = np.maximum(rrd, 0.0)[None, :]
        for K, tag in [(5, "k5"), (12, "k12")]:
            sel = (rkr >= 1) & (rkr <= K)
            w = rrp * sel
            out_n[f"res_{tag}_wm"][ridx] = (w * vr_o).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-8)
            if K == 5:
                vm = np.where(sel, vr_o, np.nan)
                out_n["res_k5_med"][ridx] = np.nan_to_num(np.nanmedian(vm, axis=1), nan=0.0)
                out_n["res_k5_min"][ridx] = np.nan_to_num(np.nanmin(vm, axis=1), nan=0.0)
                out_n["res_k5_max"][ridx] = np.nan_to_num(np.nanmax(vm, axis=1), nan=0.0)
                out_n["res_k5_std"][ridx] = np.nan_to_num(np.nanstd(vm, axis=1), nan=0.0)
        for pw in [3, 6, 9]:
            w = (rrp ** pw) * mr_o
            out_n[f"res_pow{pw}_wm"][ridx] = (w * vr_o).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-8)

        on = ord_dneg[d]
        rn = CORR_RES[d, on]
        mn = mc_sub[:, on]
        vn = yres_sub[:, on]
        rkn = np.cumsum(mn, axis=1) * mn
        wn = np.maximum(-rn, 0.0)[None, :] * ((rkn >= 1) & (rkn <= 5))
        out_n["neg_k5_wm"][ridx] = (wn * vn).sum(axis=1) / np.maximum(wn.sum(axis=1), 1e-8)
        out_n["neg_top1_v"][ridx] = (vn * (rkn == 1)).sum(axis=1)

        ot = ord_dtan[d]
        st = np.maximum(SIM_TAN[d, ot], 0.0)
        mt = mc_sub[:, ot]
        vt = yres_sub[:, ot]
        rkt = np.cumsum(mt, axis=1) * mt
        out_n["tan_top1_v"][ridx] = (vt * (rkt == 1)).sum(axis=1)
        out_n["tan_top1_s"][ridx] = (st[None, :] * (rkt == 1)).sum(axis=1)
        wt = (st[None, :] ** 2) * ((rkt >= 1) & (rkt <= 5))
        out_n["tan_k5_wm"][ridx] = (wt * vt).sum(axis=1) / np.maximum(wt.sum(axis=1), 1e-8)

        obs_c_d = M[:, d]
        y_col = np.where(obs_c_d, Y0[:, d], 0.0)
        yres_col = np.where(obs_c_d, R_res[:, d], 0.0)
        tis_m = SAME_TIS[cs] & obs_c_d[None, :]
        t_cnt = tis_m.sum(axis=1)
        out_n["same_tis_cnt"][ridx] = t_cnt
        out_n["same_tis_mean"][ridx] = np.where(t_cnt > 0, (tis_m * y_col[None, :]).sum(axis=1) / np.maximum(t_cnt, 1.0), 0.0)
        tm_v = np.where(tis_m, y_col[None, :], np.nan)
        out_n["same_tis_med"][ridx] = np.nan_to_num(np.nanmedian(tm_v, axis=1), nan=0.0)
        out_n["same_tis_std"][ridx] = np.nan_to_num(np.nanstd(tm_v, axis=1), nan=1.0)
        out_n["same_tis_min"][ridx] = np.nan_to_num(np.nanmin(tm_v, axis=1), nan=0.0)

        co = ord_cresp[cs]
        csim = np.take_along_axis(CORR_CELL[cs], co, axis=1)
        cm_f = obs_c_d[co] & (co != cs[:, None])
        cv = yres_col[co]
        crk = np.cumsum(cm_f, axis=1) * cm_f
        cp = np.maximum(csim, 0.0)
        out_n["cell_res_top1_r"][ridx] = (csim * (crk == 1)).sum(axis=1)
        for K, tag in [(5, "k5"), (15, "k15"), (30, "k30")]:
            sel = (crk >= 1) & (crk <= K)
            w = (cp ** 2) * sel
            out_n[f"cell_res_{tag}_wm"][ridx] = (w * cv).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-8)
            if K == 5:
                vm = np.where(sel, cv, np.nan)
                out_n["cell_res_k5_min"][ridx] = np.nan_to_num(np.nanmin(vm, axis=1), nan=0.0)
                out_n["cell_res_k5_max"][ridx] = np.nan_to_num(np.nanmax(vm, axis=1), nan=0.0)
                out_n["cell_res_k5_std"][ridx] = np.nan_to_num(np.nanstd(vm, axis=1), nan=0.0)
        vm7 = np.where((crk >= 1) & (crk <= 7), cv, np.nan)
        out_n["cell_res_k7_med"][ridx] = np.nan_to_num(np.nanmedian(vm7, axis=1), nan=0.0)

        cor = ord_craw[cs]
        csimr = np.maximum(np.take_along_axis(CORR_CRAW[cs], cor, axis=1), 0.0)
        cmr = obs_c_d[cor] & (cor != cs[:, None])
        cvr = y_col[cor]
        crkr = np.cumsum(cmr, axis=1) * cmr
        for K, tag in [(5, "k5"), (15, "k15")]:
            w = (csimr ** 2) * ((crkr >= 1) & (crkr <= K))
            out_n[f"cell_raw_{tag}_wm"][ridx] = (w * cvr).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-8)

        coe = ord_cexpr[cs]
        csime = np.maximum(np.take_along_axis(SIM_EXPR[cs], coe, axis=1), 0.0)
        cme = obs_c_d[coe] & (coe != cs[:, None])
        cve = y_col[coe]
        crke = np.cumsum(cme, axis=1) * cme
        for K, tag in [(5, "k5"), (15, "k15")]:
            w = csime * ((crke >= 1) & (crke <= K))
            out_n[f"cell_expr_{tag}_wm"][ridx] = (w * cve).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-8)

        com = ord_cmut[cs]
        csimm = np.maximum(np.take_along_axis(SIM_MUTCNV[cs], com, axis=1), 0.0)
        cmm = obs_c_d[com] & (com != cs[:, None])
        cvm = y_col[com]
        crkm = np.cumsum(cmm, axis=1) * cmm
        w = csimm * ((crkm >= 1) & (crkm <= 10))
        out_n["cell_mut_k10_wm"][ridx] = (w * cvm).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-8)

    feats.update(out_n)

    # Rich derived interactions & outlier/tail detectors
    gpv = feats["m_gp3"]
    pm = np.column_stack([feats["m_gp3"], feats["m_gp_wide"], feats["m_gp_sharp"], feats["m_gp_drug"],
                          feats["m_gp_cell"], feats["m_stem"], feats["m_dual_cem"], feats["m_cop_gp"]])
    feats["m_std"] = pm.std(axis=1)
    feats["m_range"] = pm.max(axis=1) - pm.min(axis=1)
    feats["m_med"] = np.median(pm, axis=1)
    feats["d_gp_stem"] = gpv - feats["m_stem"]
    feats["d_gp_stemraw"] = gpv - feats["m_stem_raw"]
    feats["d_gp_cem"] = gpv - feats["m_dual_cem"]
    feats["d_gp_cop"] = feats["m_cop_gp"] - gpv
    feats["d_gp_sharp"] = gpv - feats["m_gp_sharp"]
    feats["d_gp_wide"] = gpv - feats["m_gp_wide"]
    feats["d_gp_drug"] = gpv - feats["m_gp_drug"]
    feats["d_gp_cell"] = gpv - feats["m_gp_cell"]
    feats["d_drug_cell"] = feats["m_gp_drug"] - feats["m_gp_cell"]
    feats["d_gp_omics"] = gpv - feats["m_om_krr"]
    feats["d_stem_cem"] = feats["m_stem"] - feats["m_dual_cem"]
    feats["d_stem_winsor"] = feats["m_stem"] - feats["krig_winsor_pred"]
    feats["d_krig_wmed"] = feats["krig_wmed7"] - gpv
    feats["top1_minus_gp"] = feats["raw_top1_v"] - gpv
    feats["krig_top1_minus_gp"] = feats["krig_top1_val"] - gpv
    feats["k5min_minus_gp"] = feats["raw_k5_min"] - gpv
    feats["k5max_minus_gp"] = feats["raw_k5_max"] - gpv
    feats["k5med_minus_gp"] = feats["raw_k5_med"] - gpv
    feats["dcl28_minus_gp"] = feats["dcl28_mean"] - gpv
    feats["ccl28_minus_gp"] = feats["ccl28_mean"] - gpv
    feats["top1_sig"] = feats["res_top1_v"] * feats["res_top1_r"]
    feats["top2_sig"] = feats["res_top2_v"] * feats["res_top2_r"]
    # Explicit asymmetric negative-tail & skewness interactions!
    feats["gp_neg10"] = np.minimum(gpv + 1.0, 0.0)
    feats["gp_neg15"] = np.minimum(gpv + 1.5, 0.0)
    feats["gp_neg20"] = np.minimum(gpv + 2.0, 0.0)
    feats["gp_pos15"] = np.maximum(gpv - 1.5, 0.0)
    feats["gp_sq_signed"] = gpv * np.abs(gpv)
    feats["gp_cube"] = gpv ** 3
    feats["gp_div_cstd"] = gpv / (feats["em_cond_std"] + 0.05)
    feats["gp_x_dskew"] = gpv * feats["d_skew"]
    feats["gp_x_dkurt"] = gpv * feats["d_kurt"]
    feats["gp_x_dq05"] = gpv * feats["d_q05"]
    feats["gp_x_cstd"] = gpv * feats["c_std"]
    feats["gp_x_mstd"] = gpv * feats["m_std"]
    feats["gp_x_herf"] = gpv * feats["krig_herf"]
    feats["res_plus_cm_k5"] = feats["c_mean"] + feats["res_k5_wm"]
    feats["res_plus_cm_p6"] = feats["c_mean"] + feats["res_pow6_wm"]
    feats["cell_res_plus_cm_k15"] = feats["c_mean"] + feats["cell_res_k15_wm"]

    # Explicit top omics & FP PCs + SVD factors
    for k in range(32):
        feats[f"expr_{k}"] = X_expr_raw[c_arr, k]
    for k in range(12):
        feats[f"cnv_{k}"] = X_cnv_raw[c_arr, k]
        feats[f"mut_{k}"] = X_mut_raw[c_arr, k]
        feats[f"fp_pc_{k}"] = FP_PCA[d_arr, k]
    for k in range(8):
        feats[f"u_svd_{k}"] = U_emb[c_arr, k]
        feats[f"v_svd_{k}"] = V_emb[d_arr, k]

    return pd.DataFrame(feats)


# =====================================================================
# Precompute Stable Canonical Hierarchical Clusters on train.csv ONLY
# (using Ward clustering on R_full + X_expr + FP; stable IDs across folds!)
# =====================================================================
print("=== 0. COMPUTING HIERARCHICAL PATHWAY & SUBTYPE CLUSTERS (TRAIN ONLY) ===", flush=True)
C_d = shrunk_corr(R_full, m_shrink=15.0)
np.fill_diagonal(C_d, 1.0)
dist_d = np.clip(1.0 - (0.85 * C_d + 0.15 * K_tanimoto), 0.0, 2.0)
np.fill_diagonal(dist_d, 0.0)
Zd = linkage(squareform(0.5 * (dist_d + dist_d.T)), method="ward")
drug_clusters = {K: fcluster(Zd, K, criterion="maxclust").astype(np.int32) for K in [12, 28, 60]}

R_full_res = R_full - np.nanmean(R_full, axis=1, keepdims=True)
C_c = shrunk_corr(R_full_res.T, m_shrink=20.0)
np.fill_diagonal(C_c, 1.0)
K_erbf = rbf_k(X_expr, 1.0)
dist_c = np.clip(1.0 - (0.65 * C_c + 0.35 * K_erbf), 0.0, 2.0)
np.fill_diagonal(dist_c, 0.0)
Zc = linkage(squareform(0.5 * (dist_c + dist_c.T)), method="ward")
cell_clusters = {K: fcluster(Zc, K, criterion="maxclust").astype(np.int32) for K in [12, 28, 60]}


# =====================================================================
# BUILD 10-FOLD OOF SUPER-FEATURES + VALID SUPER-FEATURES!
# =====================================================================
print("=== 1. BUILDING 10-FOLD OOF SUPER-FEATURE TABLE (58.5% DENSITY!) ===", flush=True)
parts = []
for f in range(10):
    tf0 = time.time()
    R_tr = build_matrix(train[folds_10 != f], N_CELLS, N_DRUGS)
    m = folds_10 == f
    df_f = extract_super_block(R_tr, tr_c[m], tr_d[m], drug_clusters, cell_clusters)
    parts.append((np.where(m)[0], df_f))
    print(f"  10F Fold {f}: GP3={rmse(y_train[m], df_f['m_gp3']):.5f}, Wide={rmse(y_train[m], df_f['m_gp_wide']):.5f}, StEM={rmse(y_train[m], df_f['m_stem']):.5f}, DualCEM={rmse(y_train[m], df_f['m_dual_cem']):.5f}, CopGP={rmse(y_train[m], df_f['m_cop_gp']):.5f} ({time.time()-tf0:.1f}s)", flush=True)

cols = list(parts[0][1].columns)
X_tr_10f = pd.DataFrame(index=np.arange(len(train)), columns=cols)
for idxs, sdf in parts:
    X_tr_10f.iloc[idxs] = sdf.values
int_cols = ["drug_id", "cell_id", "tissue_id", "d_clus_12", "d_clus_28", "d_clus_60", "c_clus_12", "c_clus_28", "c_clus_60"]
for c in cols:
    X_tr_10f[c] = X_tr_10f[c].astype(np.int32 if c in int_cols else np.float32)

print("\n=== 2. BUILDING VALID SUPER-FEATURE TABLE (65.0% FULL TRAIN DENSITY!) ===", flush=True)
tf0 = time.time()
X_va_10f = extract_super_block(R_full, va_c, va_d, drug_clusters, cell_clusters)
for c in cols:
    X_va_10f[c] = X_va_10f[c].astype(np.int32 if c in int_cols else np.float32)

# Add our already-trained diverse paradigms (DualNbrTransformer & PerDrug-SVR) cleanly!
oof_dtf, val_dtf = load_preds("m18_dual_nbr_transformer")
oof_svr, val_svr = load_preds("m27_perdrug_svr")
X_tr_10f["m_dual_tf"] = oof_dtf.astype(np.float32)
X_va_10f["m_dual_tf"] = val_dtf.astype(np.float32)
X_tr_10f["d_gp_dtf"] = (X_tr_10f["m_gp3"] - X_tr_10f["m_dual_tf"]).astype(np.float32)
X_va_10f["d_gp_dtf"] = (X_va_10f["m_gp3"] - X_va_10f["m_dual_tf"]).astype(np.float32)
X_tr_10f["m_svr"] = oof_svr.astype(np.float32)
X_va_10f["m_svr"] = val_svr.astype(np.float32)
X_tr_10f["d_gp_svr"] = (X_tr_10f["m_gp3"] - X_tr_10f["m_svr"]).astype(np.float32)
X_va_10f["d_gp_svr"] = (X_va_10f["m_gp3"] - X_va_10f["m_svr"]).astype(np.float32)

# Add explicit composite categorical IDs for high-order co-cluster interactions!
for df_x in [X_tr_10f, X_va_10f]:
    df_x["drug_x_tis"] = (df_x["drug_id"] * 32 + df_x["tissue_id"]).astype(np.int32)
    df_x["dclus28_x_cell"] = (df_x["d_clus_28"] * 512 + df_x["cell_id"]).astype(np.int32)
    df_x["drug_x_cclus28"] = (df_x["drug_id"] * 32 + df_x["c_clus_28"]).astype(np.int32)

print("\n=== SUMMARY OF 10-FOLD OOF vs VALID BASE MODELS ===", flush=True)
for mcol in ["m_gp3", "m_gp_wide", "m_gp_sharp", "m_gp_drug", "m_gp_cell", "m_stem", "m_stem_raw", "m_dual_cem", "m_cop_gp", "m_om_krr", "m_dual_tf", "m_svr"]:
    print(f"  {mcol:14s}: 10F OOF={rmse(y_train, X_tr_10f[mcol].values):.5f} | Valid={rmse(y_valid, X_va_10f[mcol].values):.5f}", flush=True)

# Save clean 10-fold base predictions too!
for mcol in ["m_gp3", "m_gp_wide", "m_gp_sharp", "m_gp_drug", "m_gp_cell", "m_stem", "m_stem_raw", "m_dual_cem", "m_cop_gp", "m_om_krr"]:
    save_preds(f"base10f_{mcol}", X_tr_10f[mcol].values, X_va_10f[mcol].values)

# Save full super-feature tables to parquet/pickle for instant loading by ALL downstream models!
X_tr_10f.to_pickle(os.path.join(CACHE_DIR, "X_tr_10f.pkl"))
X_va_10f.to_pickle(os.path.join(CACHE_DIR, "X_va_10f.pkl"))
print(f"\nSaved X_tr_10f {X_tr_10f.shape} and X_va_10f {X_va_10f.shape} in {time.time()-t_global:.1f}s total!", flush=True)
