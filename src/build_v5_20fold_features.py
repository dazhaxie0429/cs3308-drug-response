import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "py_pkgs"))
sys.path.insert(0, PROJECT_DIR)
CACHE_DIR = os.path.join(PROJECT_DIR, "data_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.stats import norm
from numpy.polynomial.hermite import hermgauss
from sklearn.model_selection import StratifiedKFold
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse, save_preds, load_preds

t0_all = time.time()
data = load_data()
train, valid, kcells, drugs = data["train"], data["valid"], data["kcells"], data["drugs"]
N, P = len(data["known_cell_ids"]), len(data["drug_ids"])
y_tr = train["target"].values.astype(np.float64)
y_va = valid["target"].values.astype(np.float64)
tr_c, tr_d = train["kc_idx"].values, train["d_idx"].values
va_c, va_d = valid["kc_idx"].values, valid["d_idx"].values
R_full = build_matrix(train, N, P)

# Build EXACT NESTED 20-FOLD PARTITION: folds_20 // 2 == folds_10 identically!
folds_10 = get_known_cell_folds(train, n_splits=10, seed=42)
folds_20 = np.zeros(len(train), dtype=np.int32)
for f in range(10):
    idx_f = np.where(folds_10 == f)[0]
    skf2 = StratifiedKFold(n_splits=2, shuffle=True, random_state=100 + f)
    sub_c = tr_c[idx_f]
    for sub_k, (_, va_sub) in enumerate(skf2.split(idx_f, sub_c)):
        folds_20[idx_f[va_sub]] = 2 * f + sub_k
assert np.all((folds_20 // 2) == folds_10), "Nested 20-fold alignment check failed!"
np.save(os.path.join(CACHE_DIR, "folds_20.npy"), folds_20)
print(f"Built exact nested 20-fold split (95% context = 125.6 drugs/cell; folds_20 // 2 == folds_10)!", flush=True)

# =====================================================================
# Static Omics & Drug Fingerprint Kernels
# =====================================================================
expr_cols = [c for c in kcells.columns if c.startswith("expr_")]
cnv_cols = [c for c in kcells.columns if c.startswith("cnv_")]
mut_cols = [c for c in kcells.columns if c.startswith("mut_")]
all_om_cols = expr_cols + cnv_cols + mut_cols

def norm_block(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    return Xc / (np.sqrt(np.mean(np.sum(Xc**2, axis=1))) + 1e-8)

X_expr = norm_block(kcells[expr_cols].values.astype(np.float64))
X_cnv = norm_block(kcells[cnv_cols].values.astype(np.float64))
X_mut = norm_block(kcells[mut_cols].values.astype(np.float64))
tissue_codes = pd.Categorical(kcells["tissue_id"]).codes.astype(np.int32)
X_tis = pd.get_dummies(kcells["tissue_id"], dtype=np.float64).values

X_160_raw = kcells[all_om_cols].values.astype(np.float64)
X_160_std = (X_160_raw - X_160_raw.mean(0)) / (X_160_raw.std(0) + 1e-8)
X_160_std_blk = norm_block(X_160_std)
X_187_std = np.hstack([X_160_std, (X_tis - X_tis.mean(0)) / (X_tis.std(0) + 1e-8)])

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

def make_psd(K, floor=1e-4):
    K = 0.5 * (K + K.T)
    ev, ec = np.linalg.eigh(K)
    return (ec * np.maximum(ev, floor)) @ ec.T

K_cell_omics = (
    0.18 * lin_k(X_expr) + 0.22 * rbf_k(X_expr, 1.0) + 0.14 * matern32_k(X_expr, 1.2)
    + 0.12 * poly2_k(X_expr, 1.0) + 0.10 * lap_k(X_expr, 1.0)
    + 0.08 * rbf_k(X_160_std_blk, 1.2) + 0.04 * rbf_k(X_cnv, 1.0)
    + 0.04 * rbf_k(X_mut, 1.0) + 0.08 * (X_tis @ X_tis.T)
)
K_cell_omics = 0.5 * (K_cell_omics + K_cell_omics.T)
K_cell_std160 = 0.5 * rbf_k(X_160_std_blk, 1.0) + 0.5 * lin_k(X_160_std_blk)
K_cell_om_pos = np.clip(K_cell_omics, 0.0, 1.0)
SIM_EXPR = rbf_k(X_expr, 1.0); np.fill_diagonal(SIM_EXPR, -1.0)
SIM_MUTCNV = rbf_k(np.hstack([X_cnv, X_mut]), 1.0); np.fill_diagonal(SIM_MUTCNV, -1.0)

fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
FP = drugs[fp_cols].values.astype(np.float64)
dot_fp = FP @ FP.T
n_fp = FP.sum(axis=1)
K_tanimoto = dot_fp / np.maximum(n_fp[:, None] + n_fp[None, :] - dot_fp, 1e-8)
K_drug_fp = 0.65 * K_tanimoto + 0.35 * rbf_k(FP, 1.0)
K_drug_fp = 0.5 * (K_drug_fp + K_drug_fp.T)
SIM_TAN = K_tanimoto.copy(); np.fill_diagonal(SIM_TAN, -1.0)
U_fp, s_fp, _ = np.linalg.svd(FP - FP.mean(0), full_matrices=False)
FP_PCA = U_fp[:, :12] * s_fp[:12]
FP_DENS = FP.mean(axis=1)

# 21-point Gauss-Hermite nodes/weights
GH_X, GH_W = hermgauss(21)
GH_Z = np.sqrt(2.0) * GH_X
GH_P = GH_W / np.sqrt(np.pi)


# =====================================================================
# Core Mathematical Engines
# =====================================================================
def clean_cov_power(Sigma, cp=1.35):
    d_std = np.sqrt(np.maximum(np.diag(Sigma), 1e-8))
    C = Sigma / (d_std[:, None] * d_std[None, :])
    C = np.sign(C) * (np.abs(C) ** cp)
    np.fill_diagonal(C, 1.0)
    ev, ec = np.linalg.eigh(C)
    C = (ec * np.maximum(ev, 1e-4)) @ ec.T
    S = C * (d_std[:, None] * d_std[None, :])
    return 0.5 * (S + S.T)


def fit_student_t_em(R_obs, em_shrink=0.10, n_iter=12, nu=35.0):
    M = ~np.isnan(R_obs)
    mu = np.nan_to_num(np.nanmean(R_obs, axis=0), nan=0.0)
    Y0 = np.where(M, R_obs - mu, 0.0)
    cnt = M.T.astype(np.float64) @ M.astype(np.float64)
    Sigma = (Y0.T @ Y0) / np.maximum(cnt, 1.0)
    Sigma = 0.5 * (Sigma + Sigma.T)
    ev, ec = np.linalg.eigh(Sigma)
    Sigma = (ec * np.maximum(ev, 1e-3)) @ ec.T
    Sigma = (1.0 - em_shrink) * Sigma + em_shrink * np.diag(np.diag(Sigma))
    obs_list = [np.where(M[i])[0] for i in range(N)]
    mis_list = [np.where(~M[i])[0] for i in range(N)]
    for _ in range(n_iter):
        Yt = np.where(M, R_obs, 0.0)
        Cacc = np.zeros((P, P), dtype=np.float64)
        taus = np.ones(N, dtype=np.float64)
        for i in range(N):
            O, U = obs_list[i], mis_list[i]
            if len(O) == 0: continue
            cf = cho_factor(Sigma[np.ix_(O, O)], lower=True, check_finite=False)
            do = R_obs[i, O] - mu[O]
            so = cho_solve(cf, do, check_finite=False)
            taus[i] = (nu + len(O)) / (nu + float(do @ so))
            if len(U) > 0:
                Suo = Sigma[np.ix_(U, O)]
                W = cho_solve(cf, Suo.T, check_finite=False)
                Yt[i, U] = mu[U] + Suo @ so
                Cacc[np.ix_(U, U)] += Sigma[np.ix_(U, U)] - Suo @ W
        mu = (taus[:, None] * Yt).sum(axis=0) / taus.sum()
        Yc = Yt - mu
        Sn = 0.5 * (((taus[:, None] * Yc).T @ Yc + Cacc) / N + (((taus[:, None] * Yc).T @ Yc + Cacc) / N).T)
        Sigma = (1.0 - em_shrink) * Sn + em_shrink * np.diag(np.diag(Sn))
    return mu, Sigma


def solve_gp(R_obs, mu_mat, terms, noise_mat, max_iter=170, tol=1e-6):
    M = ~np.isnan(R_obs)
    r_obs = np.where(M, R_obs - mu_mat, 0.0)

    def matvec(V):
        out = np.zeros((N, P), dtype=np.float64)
        for w, Kc, Kd in terms:
            if w <= 1e-9: continue
            if Kc is None: out += w * (V @ Kd.T)
            elif Kd is None: out += w * (Kc @ V)
            else: out += w * ((Kc @ V) @ Kd.T)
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
    for _ in range(max_iter):
        Ap = np.where(M, matvec(p) + noise_mat * p, 0.0)
        pAp = np.sum(p * Ap)
        if pAp <= 1e-20: break
        alpha = rz_old / pAp
        x += alpha * p
        r -= alpha * Ap
        if np.sqrt(np.sum(r * r)) / b_norm < tol: break
        z = inv_diag * r
        rz_new = np.sum(r * z)
        p = z + (rz_new / (rz_old + 1e-20)) * p
        rz_old = rz_new
    return mu_mat + matvec(x)


def solve_2d_kron_residual(E_obs, S_c, S_d, lam=1.2):
    M = ~np.isnan(E_obs)
    r_obs = np.where(M, E_obs, 0.0)
    Sc_pos = np.maximum(S_c, 0.0)
    Sd_pos = np.maximum(S_d, 0.0)
    terms = [
        (0.3, make_psd(Sc_pos ** 2), make_psd(Sd_pos ** 2)),
        (0.6, make_psd(Sc_pos ** 4), make_psd(Sd_pos ** 4)),
        (0.6, make_psd(Sc_pos ** 8), make_psd(Sd_pos ** 8)),
    ]

    def matvec(V):
        out = np.zeros_like(V)
        for w, Kc, Kd in terms:
            out += w * ((Kc @ V) @ Kd.T)
        return out

    diag_K = np.zeros((N, P))
    for w, Kc, Kd in terms:
        diag_K += w * np.outer(np.diag(Kc), np.diag(Kd))
    inv_d = np.where(M, 1.0 / (diag_K + lam), 0.0)

    x = np.zeros((N, P), dtype=np.float64)
    r = r_obs.copy()
    z = inv_d * r
    p = z.copy()
    rz_old = np.sum(r * z)
    b_norm = np.sqrt(np.sum(r_obs * r_obs)) + 1e-12
    for _ in range(65):
        Ap = np.where(M, matvec(p) + lam * p, 0.0)
        pAp = np.sum(p * Ap)
        if pAp <= 1e-20: break
        alpha = rz_old / pAp
        x += alpha * p
        r -= alpha * Ap
        if np.sqrt(np.sum(r * r)) / b_norm < 1e-5: break
        z = inv_d * r
        rz_new = np.sum(r * z)
        p = z + (rz_new / (rz_old + 1e-20)) * p
        rz_old = rz_new
    return matvec(x)


def weighted_median_rows(vals, weights):
    order = np.argsort(vals, axis=1)
    vs = np.take_along_axis(vals, order, axis=1)
    ws = np.take_along_axis(weights, order, axis=1)
    cdf = np.cumsum(ws, axis=1) / np.maximum(ws.sum(axis=1, keepdims=True), 1e-12)
    idx = np.argmax(cdf >= 0.5, axis=1)
    return vs[np.arange(len(vals)), idx]


def shrunk_corr(Mat, m_shrink=18.0):
    Mm = ~np.isnan(Mat)
    mu = np.nan_to_num(np.nanmean(Mat, axis=0), nan=0.0)
    Yc = np.where(Mm, Mat - mu, 0.0)
    cnt = Mm.T.astype(np.float64) @ Mm.astype(np.float64)
    var_i = (Yc ** 2).T @ Mm.astype(np.float64)
    corr = (Yc.T @ Yc) / np.sqrt(np.maximum(var_i * var_i.T, 1e-8))
    corr = corr * (cnt / (cnt + m_shrink))
    np.fill_diagonal(corr, -2.0)
    return np.nan_to_num(corr, nan=0.0)


class DrugQuantileWarp:
    def __init__(self, R_ctx):
        self.P = R_ctx.shape[1]
        self.z_grids, self.y_grids = [], []
        self.lo_slopes = np.zeros(self.P)
        self.hi_slopes = np.zeros(self.P)
        self.Z_ctx = np.full_like(R_ctx, np.nan, dtype=np.float64)
        for d in range(self.P):
            obs_idx = np.where(~np.isnan(R_ctx[:, d]))[0]
            ys = R_ctx[obs_idx, d]
            n = len(ys)
            order = np.argsort(ys)
            y_srt = ys[order]
            u = (np.arange(1, n + 1, dtype=np.float64) - 0.375) / (n + 0.25)
            z_srt = norm.ppf(u)
            z_obs = np.empty(n, dtype=np.float64)
            z_obs[order] = z_srt
            self.Z_ctx[obs_idx, d] = z_obs
            k = max(8, int(0.10 * n))
            self.lo_slopes[d] = np.clip((y_srt[k] - y_srt[0]) / max(z_srt[k] - z_srt[0], 0.15), 0.25, 2.8)
            self.hi_slopes[d] = np.clip((y_srt[-1] - y_srt[-1 - k]) / max(z_srt[-1] - z_srt[-1 - k], 0.15), 0.25, 2.5)
            self.z_grids.append(z_srt)
            self.y_grids.append(y_srt)

    def inv_drug(self, d, z_arr):
        zg, yg = self.z_grids[d], self.y_grids[d]
        out = np.interp(z_arr, zg, yg)
        lo_m = z_arr < zg[0]
        if np.any(lo_m): out[lo_m] = yg[0] + self.lo_slopes[d] * (z_arr[lo_m] - zg[0])
        hi_m = z_arr > zg[-1]
        if np.any(hi_m): out[hi_m] = yg[-1] + self.hi_slopes[d] * (z_arr[hi_m] - zg[-1])
        return out


# =====================================================================
# MASTER V5 ULTRA-CLEAN OUT-OF-CONTEXT FEATURE EXTRACTOR
# =====================================================================
def extract_v5_block(R_ctx, c_arr, d_arr):
    M = ~np.isnan(R_ctx)
    Y0 = np.where(M, R_ctx, 0.0)
    M_f = M.astype(np.float64)
    n_rows = len(c_arr)

    # --- 1. Drug-Side Student-t EM (nu=35) + Exact Schur Kriging Weight Decompositions ---
    mu_em, S_em = fit_student_t_em(R_ctx, em_shrink=0.10, n_iter=12, nu=35.0)
    Sc_em = clean_cov_power(S_em, cp=1.35)
    Sc_raw = S_em.copy()
    P_stem = R_ctx.copy()
    P_stem_raw = R_ctx.copy()
    loo_err = np.full((N, P), np.nan, dtype=np.float64)
    cond_std_mat = np.full((N, P), 0.6, dtype=np.float64)

    ord_c = np.argsort(c_arr)
    c_sp = np.searchsorted(c_arr[ord_c], np.arange(N + 1))

    krig_feats = {k: np.zeros(n_rows, dtype=np.float64) for k in [
        "krig_top1_w", "krig_top2_w", "krig_top3_w",
        "krig_top1_val", "krig_top2_val", "krig_top3_val",
        "krig_top1_contrib", "krig_top2_contrib", "krig_top3_contrib",
        "krig_max_pos_c", "krig_min_neg_c", "krig_sum_pos_c", "krig_sum_neg_c",
        "krig_sum_abs_w", "krig_herf", "krig_top12_diff",
        "krig_wmed7", "krig_winsor_pred",
    ]}

    for i in range(N):
        O, U = np.where(M[i])[0], np.where(~M[i])[0]
        if len(O) == 0: continue
        cf = cho_factor(Sc_em[np.ix_(O, O)], lower=True, check_finite=False)
        diff_o = R_ctx[i, O] - mu_em[O]
        z_o = cho_solve(cf, diff_o, check_finite=False)
        S_inv = cho_solve(cf, np.eye(len(O)), check_finite=False)
        p_diag = np.maximum(np.diag(S_inv), 1e-8)
        loo_err[i, O] = z_o / p_diag
        cond_std_mat[i, O] = np.sqrt(1.0 / p_diag)
        if len(U) > 0:
            S_uo = Sc_em[np.ix_(U, O)]
            W_uo = cho_solve(cf, S_uo.T, check_finite=False)
            P_stem[i, U] = mu_em[U] + S_uo @ z_o
            cond_std_mat[i, U] = np.sqrt(np.maximum(np.diag(Sc_em)[U] - np.sum(S_uo * W_uo.T, axis=1), 1e-5))
            cf_raw = cho_factor(Sc_raw[np.ix_(O, O)], lower=True, check_finite=False)
            P_stem_raw[i, U] = mu_em[U] + Sc_raw[np.ix_(U, O)] @ cho_solve(cf_raw, diff_o, check_finite=False)

            p0, p1 = c_sp[i], c_sp[i + 1]
            if p0 < p1:
                ridx = ord_c[p0:p1]
                ds_q = d_arr[ridx]
                u_pos = np.searchsorted(U, ds_q)
                Wq = W_uo[:, u_pos].T  # (nq, |O|)
                yo_vals = R_ctx[i, O]
                contribs = Wq * diff_o[None, :]
                yo_win = np.clip(diff_o, -2.2, 2.2)

                krig_feats["krig_winsor_pred"][ridx] = mu_em[ds_q] + (Wq @ yo_win)
                krig_feats["krig_sum_abs_w"][ridx] = np.abs(Wq).sum(axis=1)
                krig_feats["krig_herf"][ridx] = (Wq ** 2).sum(axis=1)
                krig_feats["krig_max_pos_c"][ridx] = contribs.max(axis=1)
                krig_feats["krig_min_neg_c"][ridx] = contribs.min(axis=1)
                krig_feats["krig_sum_pos_c"][ridx] = np.maximum(contribs, 0.0).sum(axis=1)
                krig_feats["krig_sum_neg_c"][ridx] = np.minimum(contribs, 0.0).sum(axis=1)

                w_ord = np.argsort(Wq, axis=1)[:, ::-1]
                k7 = min(7, len(O))
                top7 = w_ord[:, :k7]
                w7 = np.maximum(np.take_along_axis(Wq, top7, axis=1), 1e-6)
                v7 = yo_vals[top7]
                c7 = np.take_along_axis(contribs, top7, axis=1)
                krig_feats["krig_wmed7"][ridx] = weighted_median_rows(v7, w7)
                krig_feats["krig_top1_w"][ridx] = np.take_along_axis(Wq, top7[:, 0:1], axis=1)[:, 0]
                krig_feats["krig_top2_w"][ridx] = np.take_along_axis(Wq, top7[:, 1:2], axis=1)[:, 0]
                krig_feats["krig_top3_w"][ridx] = np.take_along_axis(Wq, top7[:, 2:3], axis=1)[:, 0]
                krig_feats["krig_top1_val"][ridx] = v7[:, 0]
                krig_feats["krig_top2_val"][ridx] = v7[:, 1]
                krig_feats["krig_top3_val"][ridx] = v7[:, 2]
                krig_feats["krig_top1_contrib"][ridx] = c7[:, 0]
                krig_feats["krig_top2_contrib"][ridx] = c7[:, 1]
                krig_feats["krig_top3_contrib"][ridx] = c7[:, 2]
                krig_feats["krig_top12_diff"][ridx] = np.abs(v7[:, 0] - v7[:, 1])

    # Normalize krig_sum_abs_w cleanly to remove fold-density scale shift!
    krig_feats["krig_sum_abs_w"] = krig_feats["krig_sum_abs_w"] / (np.mean(krig_feats["krig_sum_abs_w"]) + 1e-8)

    # Exact heteroscedastic noise parameters
    global_mse = np.nanmean(loo_err ** 2)
    d_cnt_l = np.sum(~np.isnan(loo_err), axis=0)
    c_cnt_l = np.sum(~np.isnan(loo_err), axis=1)
    d_mse = (np.nansum(loo_err ** 2, axis=0) + 25.0 * global_mse) / (d_cnt_l + 25.0)
    c_mse = (np.nansum(loo_err ** 2, axis=1) + 25.0 * global_mse) / (c_cnt_l + 25.0)
    psi_rel = d_mse / np.mean(d_mse)
    tau_rel = c_mse / np.mean(c_mse)
    w_d = 1.0 / np.sqrt(np.maximum(d_mse, 0.05)); w_d /= np.mean(w_d)
    w_c = 1.0 / np.sqrt(np.maximum(c_mse, 0.05)); w_c /= np.mean(w_c)

    # --- 2. 3-Pass Winning Multi-Kernel GP + Specialized GP Variants + Entry-Wise Student-t IRLS GP! ---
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
        Kd_emp = clean_cov_power(S_emp, cp=1.35); Kd_emp /= np.mean(np.diag(Kd_emp))
        Kd_main = 0.65 * Kd_cov + 0.35 * Kd_emp if ps > 0 else Kd_cov
        terms_main = [
            (0.75, None, Kd_main), (0.20, None, rbf_k(Yw_d, 1.0)), (0.20, None, lap_k(Yw_d, 1.0)),
            (0.20, lin_k(Yw_c), None), (0.20, rbf_k(Yw_c, 1.0), None), (0.15, lap_k(Yw_c, 1.0), None),
            (0.26, K_cell_omics, None), (0.04, None, K_drug_fp),
        ]
        P_gp = solve_gp(R_ctx, mu_mat, terms_main, nmat, max_iter=170)

    # Specialized GP views on Pass-3 cleaned Y_cl
    Y_cl = np.where(M, R_ctx, P_gp)
    Yw_c = Y_cl * w_d[None, :]
    Yw_d = (Y_cl * w_c[:, None]).T
    Yc_d = Y_cl - Y_cl.mean(axis=0, keepdims=True)
    S_emp = 0.92 * ((Yc_d.T @ Yc_d) / N) + 0.08 * np.diag(np.diag((Yc_d.T @ Yc_d) / N))
    Kd_emp = clean_cov_power(S_emp, cp=1.35); Kd_emp /= np.mean(np.diag(Kd_emp))
    Kd_main = 0.65 * Kd_cov + 0.35 * Kd_emp
    terms_p3 = [
        (0.75, None, Kd_main), (0.20, None, rbf_k(Yw_d, 1.0)), (0.20, None, lap_k(Yw_d, 1.0)),
        (0.20, lin_k(Yw_c), None), (0.20, rbf_k(Yw_c, 1.0), None), (0.15, lap_k(Yw_c, 1.0), None),
        (0.26, K_cell_omics, None), (0.04, None, K_drug_fp),
    ]

    P_gp_wide = solve_gp(R_ctx, mu_mat, [
        (0.65, None, Kd_main), (0.18, None, rbf_k(Yw_d, 1.8)), (0.18, None, matern32_k(Yw_d, 1.3)), (0.14, None, poly2_k(Yw_d, 1.2)),
        (0.15, lin_k(Yw_c), None), (0.18, rbf_k(Yw_c, 1.8), None), (0.18, matern32_k(Yw_c, 1.3), None), (0.14, poly2_k(Yw_c, 1.2), None),
        (0.28, K_cell_omics, None), (0.04, None, K_drug_fp),
    ], nmat, max_iter=150)

    P_gp_sharp = solve_gp(R_ctx, mu_mat, [
        (0.25, None, Kd_main), (0.40, None, rbf_k(Yw_d, 0.40)), (0.40, None, lap_k(Yw_d, 0.45)),
        (0.10, lin_k(Yw_c), None), (0.35, rbf_k(Yw_c, 0.40), None), (0.35, lap_k(Yw_c, 0.45), None),
        (0.30, K_cell_omics, None), (0.05, None, K_drug_fp),
    ], nmat * 1.2, max_iter=140)

    P_gp_drug = solve_gp(R_ctx, mu_mat, [
        (0.80, None, Kd_main), (0.20, None, rbf_k(Yw_d, 1.0)), (0.20, None, lap_k(Yw_d, 1.0)), (0.05, None, K_drug_fp),
    ], nmat, max_iter=120)

    P_gp_cell = solve_gp(R_ctx, mu_mat, [
        (0.30, lin_k(Yw_c), None), (0.30, rbf_k(Yw_c, 1.0), None), (0.25, lap_k(Yw_c, 1.0), None), (0.35, K_cell_omics, None),
    ], nmat * 1.4, max_iter=140)

    # Entry-Wise Bayesian Student-t & Asymmetric Robust IRLS GP!
    sig_entry = np.sqrt(np.maximum(np.outer(tau_rel ** 0.5, d_mse), 0.06))
    z_loo = np.where(M, np.nan_to_num(loo_err, nan=0.0) / sig_entry, 0.0)
    z_cur = z_loo.copy()
    for _ in range(2):
        mult4 = np.clip((4.0 + z_cur ** 2) / 5.0, 0.70, 12.0)
        P_irls4 = solve_gp(R_ctx, mu_mat, terms_p3, nmat * mult4, max_iter=140)
        z_cur = 0.5 * z_loo + 0.5 * np.where(M, (R_ctx - P_irls4) * 2.4 / sig_entry, 0.0)
    mult2 = np.clip((1.8 + z_loo ** 2) / 2.8, 0.60, 20.0)
    P_irls2 = solve_gp(R_ctx, mu_mat, terms_p3, nmat * mult2, max_iter=140)
    mult_asym = np.clip((3.0 + np.where(z_loo > 0, 1.4, 0.8) * (z_loo ** 2)) / 4.0, 0.65, 16.0)
    confirmed_neg = M & (P_gp < -1.0) & (R_ctx < -1.0) & (np.abs(z_loo) < 1.8)
    P_irls_asym = solve_gp(R_ctx, mu_mat, terms_p3, nmat * np.where(confirmed_neg, mult_asym * 0.60, mult_asym), max_iter=140)
    cell_out_frac = np.nanmean(np.where(M, (np.abs(z_loo) > 2.2).astype(float), np.nan), axis=1)
    drug_out_frac = np.nanmean(np.where(M, (np.abs(z_loo) > 2.2).astype(float), np.nan), axis=0)

    # Within-fold 2D Kronecker Residual GP directly on m_gp3!
    Yd_n = (Y_cl - Y_cl.mean(0)) / (Y_cl.std(0) + 1e-8)
    Sd_corr = np.clip((Yd_n.T @ Yd_n) / N, -1.0, 1.0)
    Yc_n = (Y_cl - Y_cl.mean(1, keepdims=True)) / (Y_cl.std(1, keepdims=True) + 1e-8)
    Sc_corr = np.clip((Yc_n @ Yc_n.T) / P, -1.0, 1.0)
    E_gp_in = np.where(M, (R_ctx - P_gp) * 2.5, np.nan)
    P_gp3_2dkron = P_gp + solve_2d_kron_residual(E_gp_in, Sc_corr, Sd_corr, lam=1.2)

    # --- 3. Full 3-Pass Multi-Kernel + 2D Kronecker Gaussian Copula GP v4! ---
    warp = DrugQuantileWarp(R_ctx)
    Z_ctx = warp.Z_ctx
    mu_z, S_z = fit_student_t_em(Z_ctx, em_shrink=0.10, n_iter=10, nu=35.0)
    Sc_z = clean_cov_power(S_z, cp=1.35)
    Z_p0 = Z_ctx.copy()
    loo_z = np.full((N, P), np.nan, dtype=np.float64)
    z_cstd = np.ones((N, P), dtype=np.float64)
    for i in range(N):
        O, U = np.where(M[i])[0], np.where(~M[i])[0]
        if len(O) == 0: continue
        cf = cho_factor(Sc_z[np.ix_(O, O)], lower=True, check_finite=False)
        zo = cho_solve(cf, Z_ctx[i, O] - mu_z[O], check_finite=False)
        Si = cho_solve(cf, np.eye(len(O)), check_finite=False)
        pd_z = np.maximum(np.diag(Si), 1e-8)
        loo_z[i, O] = zo / pd_z
        z_cstd[i, O] = np.sqrt(1.0 / pd_z)
        if len(U) > 0:
            Suo = Sc_z[np.ix_(U, O)]
            W = cho_solve(cf, Suo.T, check_finite=False)
            Z_p0[i, U] = mu_z[U] + Suo @ zo
            z_cstd[i, U] = np.sqrt(np.maximum(np.diag(Sc_z)[U] - np.sum(Suo * W.T, axis=1), 1e-4))
    gm_z = np.nanmean(loo_z ** 2)
    dm_z = (np.nansum(loo_z ** 2, axis=0) + 25.0 * gm_z) / (d_cnt_l + 25.0)
    cm_z = (np.nansum(loo_z ** 2, axis=1) + 25.0 * gm_z) / (c_cnt_l + 25.0)
    wd_z = 1.0 / np.sqrt(np.maximum(dm_z, 0.05)); wd_z /= np.mean(wd_z)
    wc_z = 1.0 / np.sqrt(np.maximum(cm_z, 0.05)); wc_z /= np.mean(wc_z)
    Kd_zcov = Sc_z / np.mean(np.diag(Sc_z))
    nmat_z = 0.09 * np.outer((cm_z / np.mean(cm_z)) ** 0.4, (dm_z / np.mean(dm_z)) ** 0.95)
    Z_cur = Z_p0
    for ps in range(3):
        Zc = np.where(M, Z_ctx, Z_cur)
        Zwc, Zwd = Zc * wd_z[None, :], (Zc * wc_z[:, None]).T
        Zcd = Zc - Zc.mean(axis=0, keepdims=True)
        Sz_emp = 0.92 * ((Zcd.T @ Zcd) / N) + 0.08 * np.diag(np.diag((Zcd.T @ Zcd) / N))
        Kd_zemp = clean_cov_power(Sz_emp, cp=1.35); Kd_zemp /= np.mean(np.diag(Kd_zemp))
        Kd_zm = 0.65 * Kd_zcov + 0.35 * Kd_zemp if ps > 0 else Kd_zcov
        tz = [
            (0.75, None, Kd_zm), (0.20, None, rbf_k(Zwd, 1.0)), (0.20, None, lap_k(Zwd, 1.0)),
            (0.20, lin_k(Zwc), None), (0.20, rbf_k(Zwc, 1.0), None), (0.15, lap_k(Zwc, 1.0), None),
            (0.26, K_cell_omics, None), (0.04, None, K_drug_fp),
        ]
        Z_cur = solve_gp(Z_ctx, np.broadcast_to(mu_z[None, :], (N, P)), tz, nmat_z, max_iter=155)
    Zc_f = np.where(M, Z_ctx, Z_cur)
    Zd_n = (Zc_f - Zc_f.mean(0)) / (Zc_f.std(0) + 1e-8)
    Zc_n = (Zc_f - Zc_f.mean(1, keepdims=True)) / (Zc_f.std(1, keepdims=True) + 1e-8)
    Z_2d = Z_cur + solve_2d_kron_residual(np.where(M, (Z_ctx - Z_cur) * 2.5, np.nan),
                                          np.clip((Zc_n @ Zc_n.T) / P, -1, 1),
                                          np.clip((Zd_n.T @ Zd_n) / N, -1, 1), lam=1.2)

    cop_f = {k: np.zeros(n_rows, dtype=np.float64) for k in [
        "cop4_mean", "cop4_mean_2d", "cop4_mean_s085", "cop4_med", "cop4_jensen",
        "cop4_std_y", "cop4_q10", "cop4_q90", "cop4_iqr",
        "cop4_p_neg15", "cop4_p_neg25", "cop4_p_pos15",
        "cop4_z_hat", "cop4_z_2d", "cop4_z_std",
    ]}
    ord_d = np.argsort(d_arr)
    d_sp = np.searchsorted(d_arr[ord_d], np.arange(P + 1))
    for d in range(P):
        p0, p1 = d_sp[d], d_sp[d + 1]
        if p0 == p1: continue
        ridx = ord_d[p0:p1]
        cs = c_arr[ridx]
        z1, z2 = Z_cur[cs, d], Z_2d[cs, d]
        sz = np.clip(z_cstd[cs, d], 0.12, 1.25)
        sig1, sig2 = 0.94 * sz, 0.85 * sz
        yq1 = warp.inv_drug(d, z1[:, None] + sig1[:, None] * GH_Z[None, :])
        yq2 = warp.inv_drug(d, z2[:, None] + (0.94 * sz)[:, None] * GH_Z[None, :])
        y85 = warp.inv_drug(d, z2[:, None] + sig2[:, None] * GH_Z[None, :])
        m2 = yq2 @ GH_P
        m85 = y85 @ GH_P
        med = warp.inv_drug(d, z2)
        q10 = warp.inv_drug(d, z2 - 1.2816 * sig2)
        q90 = warp.inv_drug(d, z2 + 1.2816 * sig2)
        zg, yg = warp.z_grids[d], warp.y_grids[d]
        cop_f["cop4_mean"][ridx] = yq1 @ GH_P
        cop_f["cop4_mean_2d"][ridx] = m2
        cop_f["cop4_mean_s085"][ridx] = m85
        cop_f["cop4_med"][ridx] = med
        cop_f["cop4_jensen"][ridx] = m85 - med
        cop_f["cop4_std_y"][ridx] = np.sqrt(np.maximum(((y85 ** 2) @ GH_P) - m85 ** 2, 1e-6))
        cop_f["cop4_q10"][ridx] = q10
        cop_f["cop4_q90"][ridx] = q90
        cop_f["cop4_iqr"][ridx] = q90 - q10
        cop_f["cop4_p_neg15"][ridx] = norm.cdf((np.interp(-1.5, yg, zg) - z2) / sig2)
        cop_f["cop4_p_neg25"][ridx] = norm.cdf((np.interp(-2.5, yg, zg) - z2) / sig2)
        cop_f["cop4_p_pos15"][ridx] = 1.0 - norm.cdf((np.interp(1.5, yg, zg) - z2) / sig2)
        cop_f["cop4_z_hat"][ridx] = z1
        cop_f["cop4_z_2d"][ridx] = z2
        cop_f["cop4_z_std"][ridx] = sz

    # --- 4. Dual Cell-EM + Cell-Side Exact Schur Kriging Decompositions! ---
    Z_t = R_ctx.T; Mz = M.T
    mu_c = np.nan_to_num(np.nanmean(Z_t, axis=0), nan=0.0)
    Z0 = np.where(Mz, Z_t - mu_c, 0.0)
    cnt_c = Mz.T.astype(np.float64) @ Mz.astype(np.float64)
    Sc_c = (Z0.T @ Z0) / np.maximum(cnt_c, 1.0)
    Sc_c = 0.5 * (Sc_c + Sc_c.T)
    ev, ec = np.linalg.eigh(Sc_c)
    Sc_c = (ec * np.maximum(ev, 1e-3)) @ ec.T
    dsc = np.sqrt(np.maximum(np.diag(Sc_c), 1e-6))
    Sc_c = 0.55 * Sc_c + 0.20 * np.diag(np.diag(Sc_c)) + 0.25 * (K_cell_omics * (dsc[:, None] * dsc[None, :]))
    for _ in range(5):
        Zt_i = np.where(Mz, Z_t, 0.0)
        Cacc = np.zeros((N, N))
        for d in range(P):
            O, U = np.where(Mz[d])[0], np.where(~Mz[d])[0]
            if len(U) == 0: continue
            cf = cho_factor(Sc_c[np.ix_(O, O)], lower=True, check_finite=False)
            Suo = Sc_c[np.ix_(U, O)]
            W = cho_solve(cf, Suo.T, check_finite=False)
            Zt_i[d, U] = mu_c[U] + W.T @ (Z_t[d, O] - mu_c[O])
            Cacc[np.ix_(U, U)] += Sc_c[np.ix_(U, U)] - Suo @ W
        mu_c = Zt_i.mean(axis=0)
        Zc = Zt_i - mu_c
        Sn = 0.5 * (((Zc.T @ Zc + Cacc) / P) + ((Zc.T @ Zc + Cacc) / P).T)
        dsc = np.sqrt(np.maximum(np.diag(Sn), 1e-6))
        Sc_c = 0.55 * Sn + 0.20 * np.diag(np.diag(Sn)) + 0.25 * (K_cell_omics * (dsc[:, None] * dsc[None, :]))
    Sc_cp = clean_cov_power(Sc_c, cp=1.25)

    ckrig = {k: np.zeros(n_rows, dtype=np.float64) for k in [
        "ckrig_top1_w", "ckrig_top2_w", "ckrig_top1_val", "ckrig_top2_val",
        "ckrig_top1_c", "ckrig_top2_c", "ckrig_max_pos_c", "ckrig_min_neg_c",
        "ckrig_sum_pos_c", "ckrig_sum_neg_c", "ckrig_herf", "ckrig_top12_diff",
        "ckrig_wmed7", "ckrig_winsor_pred", "ckrig_cond_std", "ckrig_pred",
    ]}
    for d in range(P):
        p0, p1 = d_sp[d], d_sp[d + 1]
        if p0 == p1: continue
        ridx = ord_d[p0:p1]
        cs_q = c_arr[ridx]
        O = np.where(Mz[d])[0]
        if len(O) < 2: continue
        cf = cho_factor(Sc_cp[np.ix_(O, O)], lower=True, check_finite=False)
        yo_vals = Z_t[d, O]
        diff_o = yo_vals - mu_c[O]
        yo_win = np.clip(diff_o, -2.2, 2.2)
        S_qo = Sc_cp[np.ix_(cs_q, O)]
        Wq = cho_solve(cf, S_qo.T, check_finite=False).T
        contribs = Wq * diff_o[None, :]
        ckrig["ckrig_pred"][ridx] = mu_c[cs_q] + (Wq @ diff_o)
        ckrig["ckrig_winsor_pred"][ridx] = mu_c[cs_q] + (Wq @ yo_win)
        ckrig["ckrig_cond_std"][ridx] = np.sqrt(np.maximum(np.diag(Sc_cp)[cs_q] - np.sum(S_qo * Wq, axis=1), 1e-5))
        ckrig["ckrig_herf"][ridx] = (Wq ** 2).sum(axis=1)
        ckrig["ckrig_max_pos_c"][ridx] = contribs.max(axis=1)
        ckrig["ckrig_min_neg_c"][ridx] = contribs.min(axis=1)
        ckrig["ckrig_sum_pos_c"][ridx] = np.maximum(contribs, 0.0).sum(axis=1)
        ckrig["ckrig_sum_neg_c"][ridx] = np.minimum(contribs, 0.0).sum(axis=1)
        w_ord = np.argsort(Wq, axis=1)[:, ::-1]
        k7 = min(7, len(O))
        top7 = w_ord[:, :k7]
        w7 = np.maximum(np.take_along_axis(Wq, top7, axis=1), 1e-6)
        v7 = yo_vals[top7]
        c7 = np.take_along_axis(contribs, top7, axis=1)
        ckrig["ckrig_wmed7"][ridx] = weighted_median_rows(v7, w7)
        ckrig["ckrig_top1_w"][ridx] = np.take_along_axis(Wq, top7[:, 0:1], axis=1)[:, 0]
        ckrig["ckrig_top2_w"][ridx] = np.take_along_axis(Wq, top7[:, 1:2], axis=1)[:, 0]
        ckrig["ckrig_top1_val"][ridx] = v7[:, 0]
        ckrig["ckrig_top2_val"][ridx] = v7[:, 1]
        ckrig["ckrig_top1_c"][ridx] = c7[:, 0]
        ckrig["ckrig_top2_c"][ridx] = c7[:, 1]
        ckrig["ckrig_top12_diff"][ridx] = np.abs(v7[:, 0] - v7[:, 1])

    # --- 5. Soft-Impute + Heavy-Tail StEM (nu=8, cp=1.65) + Omics KRR + Rare Biomarkers ---
    X_si = Y0.copy()
    for _ in range(40):
        U, s, Vt = np.linalg.svd(X_si, full_matrices=False)
        X_si = np.where(M, Y0, (U * np.maximum(s - 5.5, 0.0)) @ Vt)
    U, s, Vt = np.linalg.svd(X_si, full_matrices=False)
    P_si = (U * np.maximum(s - 5.5, 0.0)) @ Vt

    mu_8, S_8 = fit_student_t_em(R_ctx, em_shrink=0.10, n_iter=9, nu=8.0)
    S_8p = clean_cov_power(S_8, cp=1.65)
    P_st8 = R_ctx.copy()
    for i in range(N):
        O, U = np.where(M[i])[0], np.where(~M[i])[0]
        if len(U) == 0: continue
        cf = cho_factor(S_8p[np.ix_(O, O)], lower=True, check_finite=False)
        P_st8[i, U] = mu_8[U] + S_8p[np.ix_(U, O)] @ cho_solve(cf, R_ctx[i, O] - mu_8[O], check_finite=False)

    P_om_krr = np.zeros((N, P))
    P_om_std = np.zeros((N, P))
    P_bio5 = np.zeros((N, P)); P_bio15 = np.zeros((N, P)); P_bioall = np.zeros((N, P))
    rare_s1 = np.zeros((N, P)); rare_s2 = np.zeros((N, P)); rare_sum3 = np.zeros((N, P)); rare_maxr = np.zeros(P)
    I187 = np.eye(X_187_std.shape[1])
    for d in range(P):
        obs = np.where(M[:, d])[0]
        mu_d = R_ctx[obs, d].mean()
        cf1 = cho_factor(K_cell_omics[np.ix_(obs, obs)] + 1.2 * np.eye(len(obs)), lower=True, check_finite=False)
        P_om_krr[:, d] = mu_d + K_cell_omics[:, obs] @ cho_solve(cf1, R_ctx[obs, d] - mu_d, check_finite=False)
        cf2 = cho_factor(K_cell_std160[np.ix_(obs, obs)] + 2.5 * np.eye(len(obs)), lower=True, check_finite=False)
        P_om_std[:, d] = mu_d + K_cell_std160[:, obs] @ cho_solve(cf2, R_ctx[obs, d] - mu_d, check_finite=False)
        ob2 = np.where(M[:, d] & (~np.isnan(loo_err[:, d])))[0]
        if len(ob2) >= 20:
            Xo = X_187_std[ob2]; yo = loo_err[ob2, d]
            yc = yo - yo.mean(); Xc = Xo - Xo.mean(0)
            rs_s = (Xc.T @ yc) / (np.sqrt((Xc**2).sum(0) * (yc**2).sum()) + 1e-8)
            rs = np.abs(rs_s)
            t5 = np.argsort(rs)[-5:]
            X5 = X_187_std[:, t5]
            P_bio5[:, d] = X5 @ np.linalg.solve(X5[ob2].T @ X5[ob2] + 35.0 * np.eye(5), X5[ob2].T @ yc)
            t15 = np.argsort(rs)[-15:]
            X15 = X_187_std[:, t15]
            P_bio15[:, d] = X15 @ np.linalg.solve(X15[ob2].T @ X15[ob2] + 90.0 * np.eye(15), X15[ob2].T @ yc)
            P_bioall[:, d] = X_187_std @ np.linalg.solve(Xo.T @ Xo + 400.0 * I187, Xo.T @ yc)
            # Signed top-3 rare oncogene hits
            top3 = np.argsort(rs)[-3:][::-1]
            rare_maxr[d] = rs[top3[0]]
            rare_s1[:, d] = X_187_std[:, top3[0]] * rs_s[top3[0]]
            rare_s2[:, d] = X_187_std[:, top3[1]] * rs_s[top3[1]]
            rare_sum3[:, d] = sum(X_187_std[:, j] * rs_s[j] for j in top3)

    # --- 6. Zero-Leak Exact-LOO 2D Localized Bicluster Smoothers (nw2d_eloo!) ---
    c_cnt_all = np.maximum(M.sum(axis=1).astype(np.float64), 1.0)
    c_mean_all = Y0.sum(axis=1) / c_cnt_all
    c_std_all = np.sqrt(np.maximum((Y0 ** 2).sum(axis=1) / c_cnt_all - c_mean_all ** 2, 1e-5))
    c_skew_all = pd.DataFrame(R_ctx).skew(axis=1).fillna(0.0).values
    c_fneg15 = ((R_ctx < -1.5) & M).sum(axis=1) / c_cnt_all
    c_fneg25 = ((R_ctx < -2.5) & M).sum(axis=1) / c_cnt_all
    c_fpos15 = ((R_ctx > 1.5) & M).sum(axis=1) / c_cnt_all
    c_q05 = np.nanpercentile(R_ctx, 5, axis=1); c_q10 = np.nanpercentile(R_ctx, 10, axis=1)
    c_q90 = np.nanpercentile(R_ctx, 90, axis=1); c_q95 = np.nanpercentile(R_ctx, 95, axis=1)

    d_cnt_all = np.maximum(M.sum(axis=0).astype(np.float64), 1.0)
    d_skew_all = pd.DataFrame(R_ctx).skew(axis=0).fillna(0.0).values
    d_kurt_all = pd.DataFrame(R_ctx).kurt(axis=0).fillna(0.0).values
    d_q05 = np.nanpercentile(R_ctx, 5, axis=0); d_q10 = np.nanpercentile(R_ctx, 10, axis=0)
    d_q90 = np.nanpercentile(R_ctx, 90, axis=0); d_q95 = np.nanpercentile(R_ctx, 95, axis=0)

    R_res = R_ctx - c_mean_all[:, None]
    Y_res0 = np.where(M, R_res, 0.0)
    E_loo0 = np.where(M, np.nan_to_num(loo_err, nan=0.0), 0.0)

    CORR_RAW = shrunk_corr(R_ctx, m_shrink=18.0)
    CORR_RES = shrunk_corr(R_res, m_shrink=18.0)
    CORR_CELL = shrunk_corr(R_res.T, m_shrink=22.0)
    CORR_CRAW = shrunk_corr(R_ctx.T, m_shrink=22.0)

    Sd_pos = np.maximum(0.45 * np.maximum(CORR_RAW, 0.0) + 0.45 * np.maximum(CORR_RES, 0.0) + 0.10 * K_tanimoto, 0.0)
    np.fill_diagonal(Sd_pos, 1.0)
    Sc_pos = np.maximum(0.45 * np.maximum(CORR_CELL, 0.0) + 0.25 * np.maximum(CORR_CRAW, 0.0) + 0.30 * K_cell_om_pos, 0.0)
    np.fill_diagonal(Sc_pos, 1.0)
    Sd_off = Sd_pos.copy(); np.fill_diagonal(Sd_off, 0.0)
    Sc_off = Sc_pos.copy(); np.fill_diagonal(Sc_off, 0.0)

    nw2d = {}
    for pw in [4, 6, 10, 16]:
        Wc = Sc_pos ** pw; Wd = Sd_pos ** pw
        den = (Wc @ M_f) @ Wd + 1e-6
        nw2d[f"nw2d_eloo_p{pw}"] = (((Wc @ E_loo0) @ Wd) / den)[c_arr, d_arr]
        if pw <= 10:
            nw2d[f"nw2d_raw_p{pw}"] = (((Wc @ Y0) @ Wd) / den)[c_arr, d_arr]
            nw2d[f"nw2d_res_p{pw}"] = (((Wc @ Y_res0) @ Wd) / den)[c_arr, d_arr]
        if pw in [4, 6]:
            Wco = Sc_off ** pw; Wdo = Sd_off ** pw
            deno = (Wco @ M_f) @ Wdo + 1e-6
            nw2d[f"nw2d_off_eloo_p{pw}"] = (((Wco @ E_loo0) @ Wdo) / deno)[c_arr, d_arr]
            nw2d[f"nw2d_off_raw_p{pw}"] = (((Wco @ Y0) @ Wdo) / deno)[c_arr, d_arr]
    Wom4 = K_cell_om_pos ** 4; Wd4 = Sd_pos ** 4
    den_om = (Wom4 @ M_f) @ Wd4 + 1e-6
    nw2d["nw2d_omics_drug_p4"] = (((Wom4 @ Y0) @ Wd4) / den_om)[c_arr, d_arr]
    nw2d["nw2d_omics_eloo_p4"] = (((Wom4 @ E_loo0) @ Wd4) / den_om)[c_arr, d_arr]

    # --- 7. Tail Co-Sensitivity (S_tail_d, S_deep_d, S_tail_c) & ECDF Ranks! ---
    H_neg = np.where(M, np.maximum(0.0, -R_ctx - 0.8), 0.0)
    H_deep = np.where(M, np.maximum(0.0, -R_ctx - 1.5), 0.0)
    H_pos = np.where(M, np.maximum(0.0, R_ctx - 0.8), 0.0)
    nd_neg = np.sqrt((H_neg ** 2).sum(0)) + 0.4; S_tail_d = (H_neg.T @ H_neg) / (nd_neg[:, None] * nd_neg[None, :]); np.fill_diagonal(S_tail_d, 0.0)
    nd_deep = np.sqrt((H_deep ** 2).sum(0)) + 0.3; S_deep_d = (H_deep.T @ H_deep) / (nd_deep[:, None] * nd_deep[None, :]); np.fill_diagonal(S_deep_d, 0.0)
    nd_pos = np.sqrt((H_pos ** 2).sum(0)) + 0.4; S_pos_d = (H_pos.T @ H_pos) / (nd_pos[:, None] * nd_pos[None, :]); np.fill_diagonal(S_pos_d, 0.0)
    nc_neg = np.sqrt((H_neg ** 2).sum(1)) + 0.4; S_tail_c = (H_neg @ H_neg.T) / (nc_neg[:, None] * nc_neg[None, :]); np.fill_diagonal(S_tail_c, 0.0)
    nc_deep = np.sqrt((H_deep ** 2).sum(1)) + 0.3; S_deep_c = (H_deep @ H_deep.T) / (nc_deep[:, None] * nc_deep[None, :]); np.fill_diagonal(S_deep_c, 0.0)

    gpv = P_gp[c_arr, d_arr]
    Sd2, Sd4, Sdp2, Sp2 = S_tail_d ** 2, S_tail_d ** 4, S_deep_d ** 2, S_pos_d ** 2
    Sc2, Sc4, Scp2 = S_tail_c ** 2, S_tail_c ** 4, S_deep_c ** 2
    tail_d_wm2 = ((Y0 @ Sd2) / (M_f @ Sd2 + 1e-4))[c_arr, d_arr]
    tail_d_wm4 = ((Y0 @ Sd4) / (M_f @ Sd4 + 1e-5))[c_arr, d_arr]
    tail_d_hit = ((H_neg @ Sd2) / (M_f @ Sd2 + 0.15))[c_arr, d_arr]
    deep_d_hit = ((H_deep @ Sdp2) / (M_f @ Sdp2 + 0.08))[c_arr, d_arr]
    pos_d_hit  = ((H_pos @ Sp2) / (M_f @ Sp2 + 0.15))[c_arr, d_arr]
    tail_c_wm2 = ((Sc2 @ Y0) / (Sc2 @ M_f + 1e-4))[c_arr, d_arr]
    tail_c_wm4 = ((Sc4 @ Y0) / (Sc4 @ M_f + 1e-5))[c_arr, d_arr]
    tail_c_hit = ((Sc2 @ H_neg) / (Sc2 @ M_f + 0.15))[c_arr, d_arr]
    deep_c_hit = ((Scp2 @ H_deep) / (Scp2 @ M_f + 0.08))[c_arr, d_arr]

    tail_d_top1_v = np.zeros(n_rows); tail_d_top1_s = np.zeros(n_rows); tail_d_top1_h = np.zeros(n_rows)
    ecdf_in_cell = np.zeros(n_rows); dist_c_min = np.zeros(n_rows)
    for i in range(N):
        p0, p1 = c_sp[i], c_sp[i + 1]
        if p0 == p1: continue
        ridx = ord_c[p0:p1]; ds_q = d_arr[ridx]; O = np.where(M[i])[0]
        if len(O) == 0: continue
        yo = R_ctx[i, O]; ho = H_neg[i, O]; S_sub = S_tail_d[np.ix_(ds_q, O)]
        t1 = np.argmax(S_sub, axis=1)
        tail_d_top1_v[ridx] = yo[t1]
        tail_d_top1_s[ridx] = S_sub[np.arange(len(ds_q)), t1]
        tail_d_top1_h[ridx] = np.max(S_sub * ho[None, :], axis=1)
        gp_q = gpv[ridx]
        ecdf_in_cell[ridx] = np.mean(yo[None, :] <= gp_q[:, None], axis=1)
        dist_c_min[ridx] = gp_q - yo.min()

    ecdf_in_drug = np.zeros(n_rows); dist_d_min = np.zeros(n_rows); tail_c_top1_h = np.zeros(n_rows)
    for d in range(P):
        p0, p1 = d_sp[d], d_sp[d + 1]
        if p0 == p1: continue
        ridx = ord_d[p0:p1]; cs_q = c_arr[ridx]; O = np.where(M[:, d])[0]
        if len(O) == 0: continue
        yo = R_ctx[O, d]; ho = H_neg[O, d]; S_sub = S_tail_c[np.ix_(cs_q, O)]
        tail_c_top1_h[ridx] = np.max(S_sub * ho[None, :], axis=1)
        gp_q = gpv[ridx]
        ecdf_in_drug[ridx] = np.mean(yo[None, :] <= gp_q[:, None], axis=1)
        dist_d_min[ridx] = gp_q - yo.min()

    # --- 8. Rich Neighbor Summaries (NO same_tis, NO clusters!) ---
    ord_draw = np.argsort(CORR_RAW, axis=1)[:, ::-1]
    ord_dres = np.argsort(CORR_RES, axis=1)[:, ::-1]
    ord_dneg = np.argsort(CORR_RES, axis=1)
    ord_dtan = np.argsort(SIM_TAN, axis=1)[:, ::-1]
    ord_cresp = np.argsort(CORR_CELL, axis=1)[:, ::-1]
    ord_craw = np.argsort(CORR_CRAW, axis=1)[:, ::-1]
    ord_cexpr = np.argsort(SIM_EXPR, axis=1)[:, ::-1]
    ord_cmut = np.argsort(SIM_MUTCNV, axis=1)[:, ::-1]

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
    ]
    out_n = {k: np.zeros(n_rows, dtype=np.float64) for k in nbr_names}
    for d in range(P):
        i0, i1 = d_sp[d], d_sp[d + 1]
        if i0 == i1: continue
        ridx = ord_d[i0:i1]; cs = c_arr[ridx]
        mc_sub = M[cs].copy(); mc_sub[:, d] = False
        yc_sub = np.where(mc_sub, Y0[cs], 0.0)
        cm_sub = c_mean_all[cs][:, None]
        yres_sub = np.where(mc_sub, yc_sub - cm_sub, 0.0)

        od = ord_draw[d]; rd = CORR_RAW[d, od]; m_o = mc_sub[:, od]; v_o = yc_sub[:, od]
        rk = np.cumsum(m_o, axis=1) * m_o
        for ki, kn in [(1, "raw_top1"), (2, "raw_top2"), (3, "raw_top3")]:
            sel = (rk == ki); has = sel.any(axis=1)
            out_n[f"{kn}_v"][ridx] = np.where(has, (v_o * sel).sum(axis=1), cm_sub[:, 0])
            out_n[f"{kn}_r"][ridx] = np.where(has, (rd[None, :] * sel).sum(axis=1), 0.0)
        rp = np.maximum(rd, 0.0)[None, :]
        for K, tag in [(5, "k5"), (12, "k12")]:
            sel = (rk >= 1) & (rk <= K); w = rp * sel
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

        orr = ord_dres[d]; rrd = CORR_RES[d, orr]; mr_o = mc_sub[:, orr]; vr_o = yres_sub[:, orr]
        rkr = np.cumsum(mr_o, axis=1) * mr_o
        out_n["res_global_top1_obs"][ridx] = mr_o[:, 0].astype(np.float64)
        out_n["res_global_top2_obs"][ridx] = mr_o[:, 1].astype(np.float64)
        for ki, kn in [(1, "res_top1"), (2, "res_top2"), (3, "res_top3")]:
            sel = (rkr == ki); has = sel.any(axis=1)
            out_n[f"{kn}_v"][ridx] = np.where(has, (vr_o * sel).sum(axis=1), 0.0)
            out_n[f"{kn}_r"][ridx] = np.where(has, (rrd[None, :] * sel).sum(axis=1), 0.0)
        rrp = np.maximum(rrd, 0.0)[None, :]
        for K, tag in [(5, "k5"), (12, "k12")]:
            sel = (rkr >= 1) & (rkr <= K); w = rrp * sel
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

        on = ord_dneg[d]; rn = CORR_RES[d, on]; mn = mc_sub[:, on]; vn = yres_sub[:, on]
        rkn = np.cumsum(mn, axis=1) * mn
        wn = np.maximum(-rn, 0.0)[None, :] * ((rkn >= 1) & (rkn <= 5))
        out_n["neg_k5_wm"][ridx] = (wn * vn).sum(axis=1) / np.maximum(wn.sum(axis=1), 1e-8)
        out_n["neg_top1_v"][ridx] = (vn * (rkn == 1)).sum(axis=1)

        ot = ord_dtan[d]; st = np.maximum(SIM_TAN[d, ot], 0.0); mt = mc_sub[:, ot]; vt = yres_sub[:, ot]
        rkt = np.cumsum(mt, axis=1) * mt
        out_n["tan_top1_v"][ridx] = (vt * (rkt == 1)).sum(axis=1)
        out_n["tan_top1_s"][ridx] = (st[None, :] * (rkt == 1)).sum(axis=1)
        wt = (st[None, :] ** 2) * ((rkt >= 1) & (rkt <= 5))
        out_n["tan_k5_wm"][ridx] = (wt * vt).sum(axis=1) / np.maximum(wt.sum(axis=1), 1e-8)

        obs_c_d = M[:, d]; y_col = np.where(obs_c_d, Y0[:, d], 0.0); yres_col = np.where(obs_c_d, R_res[:, d], 0.0)
        co = ord_cresp[cs]; csim = np.take_along_axis(CORR_CELL[cs], co, axis=1)
        cm_f = obs_c_d[co] & (co != cs[:, None]); cv = yres_col[co]; crk = np.cumsum(cm_f, axis=1) * cm_f; cp_s = np.maximum(csim, 0.0)
        out_n["cell_res_top1_r"][ridx] = (csim * (crk == 1)).sum(axis=1)
        for K, tag in [(5, "k5"), (15, "k15"), (30, "k30")]:
            sel = (crk >= 1) & (crk <= K); w = (cp_s ** 2) * sel
            out_n[f"cell_res_{tag}_wm"][ridx] = (w * cv).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-8)
            if K == 5:
                vm = np.where(sel, cv, np.nan)
                out_n["cell_res_k5_min"][ridx] = np.nan_to_num(np.nanmin(vm, axis=1), nan=0.0)
                out_n["cell_res_k5_max"][ridx] = np.nan_to_num(np.nanmax(vm, axis=1), nan=0.0)
                out_n["cell_res_k5_std"][ridx] = np.nan_to_num(np.nanstd(vm, axis=1), nan=0.0)
        out_n["cell_res_k7_med"][ridx] = np.nan_to_num(np.nanmedian(np.where((crk >= 1) & (crk <= 7), cv, np.nan), axis=1), nan=0.0)

        cor = ord_craw[cs]; csimr = np.maximum(np.take_along_axis(CORR_CRAW[cs], cor, axis=1), 0.0)
        cmr = obs_c_d[cor] & (cor != cs[:, None]); cvr = y_col[cor]; crkr = np.cumsum(cmr, axis=1) * cmr
        for K, tag in [(5, "k5"), (15, "k15")]:
            w = (csimr ** 2) * ((crkr >= 1) & (crkr <= K))
            out_n[f"cell_raw_{tag}_wm"][ridx] = (w * cvr).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-8)

        coe = ord_cexpr[cs]; csime = np.maximum(np.take_along_axis(SIM_EXPR[cs], coe, axis=1), 0.0)
        cme = obs_c_d[coe] & (coe != cs[:, None]); cve = y_col[coe]; crke = np.cumsum(cme, axis=1) * cme
        for K, tag in [(5, "k5"), (15, "k15")]:
            w = csime * ((crke >= 1) & (crke <= K))
            out_n[f"cell_expr_{tag}_wm"][ridx] = (w * cve).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-8)

        com = ord_cmut[cs]; csimm = np.maximum(np.take_along_axis(SIM_MUTCNV[cs], com, axis=1), 0.0)
        cmm = obs_c_d[com] & (com != cs[:, None]); cvm = y_col[com]; crkm = np.cumsum(cmm, axis=1) * cmm
        w = csimm * ((crkm >= 1) & (crkm <= 10))
        out_n["cell_mut_k10_wm"][ridx] = (w * cvm).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-8)

    # Pass-3 SVD dot products & drug V embeddings (NO cell U embeddings!)
    U_s, s_s, Vt_s = np.linalg.svd(Y_cl - Y_cl.mean(axis=1, keepdims=True), full_matrices=False)
    U_emb = U_s[:, :16] * np.sqrt(s_s[:16])[None, :]
    V_emb = Vt_s[:16].T * np.sqrt(s_s[:16])[None, :]

    # Assemble clean feature dict
    feats = {
        "drug_id": d_arr.astype(np.int32),
        "tissue_id": tissue_codes[c_arr],
        # Level-1 models (20-fold density!)
        "m_gp3": gpv,
        "m_gp_wide": P_gp_wide[c_arr, d_arr],
        "m_gp_sharp": P_gp_sharp[c_arr, d_arr],
        "m_gp_drug": P_gp_drug[c_arr, d_arr],
        "m_gp_cell": P_gp_cell[c_arr, d_arr],
        "m_gp3_2dkron": P_gp3_2dkron[c_arr, d_arr],
        "irls_st4_p3": P_irls4[c_arr, d_arr],
        "irls_st2": P_irls2[c_arr, d_arr],
        "irls_asym": P_irls_asym[c_arr, d_arr],
        "m_stem": P_stem[c_arr, d_arr],
        "m_stem_raw": P_stem_raw[c_arr, d_arr],
        "m_stem_nu8_cp165": P_st8[c_arr, d_arr],
        "m_dual_cem": ckrig["ckrig_pred"],
        "m_soft_impute": P_si[c_arr, d_arr],
        "m_om_krr": P_om_krr[c_arr, d_arr],
        "m_om_std160": P_om_std[c_arr, d_arr],
        "em_cond_std": cond_std_mat[c_arr, d_arr],
        "d_psi_est": psi_rel[d_arr],
        "c_tau_est": tau_rel[c_arr],
        "cell_out_frac": cell_out_frac[c_arr],
        "drug_out_frac": drug_out_frac[d_arr],
        "bio_top5": P_bio5[c_arr, d_arr],
        "bio_top15": P_bio15[c_arr, d_arr],
        "bio_all187": P_bioall[c_arr, d_arr],
        "rare_bio_sig1": rare_s1[c_arr, d_arr],
        "rare_bio_sig2": rare_s2[c_arr, d_arr],
        "rare_bio_sum3": rare_sum3[c_arr, d_arr],
        "rare_bio_maxr": rare_maxr[d_arr],
        # Shift-free normalized density + marginal stats
        "c_mean": c_mean_all[c_arr], "c_std": c_std_all[c_arr], "c_skew": c_skew_all[c_arr],
        "c_cnt_rel": c_cnt_all[c_arr] / (np.mean(c_cnt_all) + 1e-8),
        "c_fneg15": c_fneg15[c_arr], "c_fneg25": c_fneg25[c_arr], "c_fpos15": c_fpos15[c_arr],
        "c_q05": c_q05[c_arr], "c_q10": c_q10[c_arr], "c_q90": c_q90[c_arr], "c_q95": c_q95[c_arr],
        "d_cnt_rel": d_cnt_all[d_arr] / (np.mean(d_cnt_all) + 1e-8),
        "d_skew": d_skew_all[d_arr], "d_kurt": d_kurt_all[d_arr],
        "d_q05": d_q05[d_arr], "d_q10": d_q10[d_arr], "d_q90": d_q90[d_arr], "d_q95": d_q95[d_arr],
        "fp_dens": FP_DENS[d_arr],
        "svd_dot8": np.sum(U_emb[c_arr, :8] * V_emb[d_arr, :8], axis=1),
        "svd_dot16": np.sum(U_emb[c_arr, :16] * V_emb[d_arr, :16], axis=1),
        # Tail co-sensitivity & ECDF ranks
        "tail_d_wm2": tail_d_wm2, "tail_d_wm4": tail_d_wm4, "tail_d_hit": tail_d_hit,
        "deep_d_hit": deep_d_hit, "pos_d_hit": pos_d_hit,
        "tail_d_top1_v": tail_d_top1_v, "tail_d_top1_s": tail_d_top1_s, "tail_d_top1_h": tail_d_top1_h,
        "tail_c_wm2": tail_c_wm2, "tail_c_wm4": tail_c_wm4, "tail_c_hit": tail_c_hit,
        "deep_c_hit": deep_c_hit, "tail_c_top1_h": tail_c_top1_h,
        "tail_d_minus_gp": tail_d_wm4 - gpv, "tail_c_minus_gp": tail_c_wm4 - gpv,
        "tail_dc_hit_prod": tail_d_hit * tail_c_hit, "deep_dc_hit_prod": deep_d_hit * deep_c_hit,
        "ecdf_in_cell": ecdf_in_cell, "ecdf_in_drug": ecdf_in_drug,
        "dist_c_min": dist_c_min, "dist_d_min": dist_d_min,
    }
    feats.update(krig_feats)
    feats.update(ckrig)
    feats.update(cop_f)
    feats.update(nw2d)
    feats.update(out_n)

    # Static FP PCs & Drug SVD V
    for j in range(12):
        feats[f"fp_pc_{j}"] = FP_PCA[d_arr, j]
    for j in range(8):
        feats[f"v_svd_{j}"] = V_emb[d_arr, j]

    # Rich cross-model disagreements & nonlinear tail interactions
    pm = np.column_stack([gpv, feats["m_gp_wide"], feats["m_gp_sharp"], feats["m_gp_drug"],
                          feats["m_gp_cell"], feats["m_stem"], feats["ckrig_pred"], feats["cop4_mean_s085"],
                          feats["irls_st4_p3"], feats["m_gp3_2dkron"]])
    feats["m_std"] = pm.std(axis=1)
    feats["m_range"] = pm.max(axis=1) - pm.min(axis=1)
    feats["m_med"] = np.median(pm, axis=1)
    feats["d_gp_stem"] = gpv - feats["m_stem"]
    feats["d_gp_stemraw"] = gpv - feats["m_stem_raw"]
    feats["d_gp_cem"] = gpv - feats["ckrig_pred"]
    feats["d_gp_cop4_s85"] = feats["cop4_mean_s085"] - gpv
    feats["d_gp_cop4_2d"] = feats["cop4_mean_2d"] - gpv
    feats["d_gp_cop4_med"] = feats["cop4_med"] - gpv
    feats["d_gp_irls4"] = gpv - feats["irls_st4_p3"]
    feats["d_gp_irls2"] = gpv - feats["irls_st2"]
    feats["d_gp_asym"] = gpv - feats["irls_asym"]
    feats["d_gp_2dkron"] = feats["m_gp3_2dkron"] - gpv
    feats["d_gp_sharp"] = gpv - feats["m_gp_sharp"]
    feats["d_gp_wide"] = gpv - feats["m_gp_wide"]
    feats["d_gp_drug"] = gpv - feats["m_gp_drug"]
    feats["d_gp_cell"] = gpv - feats["m_gp_cell"]
    feats["d_drug_cell"] = feats["m_gp_drug"] - feats["m_gp_cell"]
    feats["d_gp_omics"] = gpv - feats["m_om_krr"]
    feats["d_gp_si"] = gpv - feats["m_soft_impute"]
    feats["d_gp_st8"] = gpv - feats["m_stem_nu8_cp165"]
    feats["d_stem_cem"] = feats["m_stem"] - feats["ckrig_pred"]
    feats["d_stem_winsor"] = feats["m_stem"] - feats["krig_winsor_pred"]
    feats["d_krig_wmed"] = feats["krig_wmed7"] - gpv
    feats["d_ckrig_wmed"] = feats["ckrig_wmed7"] - gpv
    feats["d_ckrig_winsor"] = feats["ckrig_pred"] - feats["ckrig_winsor_pred"]
    feats["top1_minus_gp"] = feats["raw_top1_v"] - gpv
    feats["krig_top1_minus_gp"] = feats["krig_top1_val"] - gpv
    feats["ckrig_top1_minus_gp"] = feats["ckrig_top1_val"] - gpv
    feats["k5min_minus_gp"] = feats["raw_k5_min"] - gpv
    feats["k5max_minus_gp"] = feats["raw_k5_max"] - gpv
    feats["k5med_minus_gp"] = feats["raw_k5_med"] - gpv
    feats["nw2d_p6_minus_gp"] = feats["nw2d_raw_p6"] - gpv
    feats["nw2d_p10_minus_gp"] = feats["nw2d_raw_p10"] - gpv
    feats["nw2d_om_minus_gp"] = feats["nw2d_omics_drug_p4"] - gpv
    feats["krig_vs_ckrig_wmed"] = feats["krig_wmed7"] - feats["ckrig_wmed7"]
    feats["krig_plus_ckrig_wmed"] = 0.5 * (feats["krig_wmed7"] + feats["ckrig_wmed7"])
    feats["krig_vs_ckrig_cstd"] = feats["em_cond_std"] / (feats["ckrig_cond_std"] + 0.05)
    feats["tot_cond_std"] = np.sqrt(feats["em_cond_std"] ** 2 + feats["ckrig_cond_std"] ** 2)
    feats["ckrig_div_cstd"] = feats["ckrig_pred"] / (feats["ckrig_cond_std"] + 0.05)
    feats["top1_sig"] = feats["res_top1_v"] * feats["res_top1_r"]
    feats["top2_sig"] = feats["res_top2_v"] * feats["res_top2_r"]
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
    feats["res_plus_cm_k5"] = feats["res_k5_wm"] + feats["c_mean"]
    feats["res_plus_cm_p6"] = feats["res_pow6_wm"] + feats["c_mean"]
    feats["cell_res_plus_cm_k15"] = feats["cell_res_k15_wm"] + feats["c_mean"]

    df_out = pd.DataFrame(feats)
    for col in df_out.columns:
        if col in ["drug_id", "tissue_id"]:
            df_out[col] = df_out[col].astype(np.int32)
        else:
            df_out[col] = df_out[col].astype(np.float32)
    return df_out


if __name__ == "__main__":
    print("\n=== BUILDING 20-FOLD V5 MASTER FEATURE TABLE (95% DENSITY = 125.6 DRUGS/CELL!) ===", flush=True)
    parts = []
    for f in range(20):
        tf0 = time.time()
        R_tr = build_matrix(train[folds_20 != f], N, P)
        m = folds_20 == f
        df_f = extract_v5_block(R_tr, tr_c[m], tr_d[m])
        parts.append((np.where(m)[0], df_f))
        print(f"  20F Fold {f:2d}: gp3={rmse(y_tr[m], df_f['m_gp3']):.5f} | irls4={rmse(y_tr[m], df_f['irls_st4_p3']):.5f} | 2dkron={rmse(y_tr[m], df_f['m_gp3_2dkron']):.5f} | cop4={rmse(y_tr[m], df_f['cop4_mean_s085']):.5f} ({time.time()-tf0:.1f}s)", flush=True)

    cols = list(parts[0][1].columns)
    X_tr = pd.DataFrame(index=np.arange(len(train)), columns=cols)
    for idxs, sdf in parts:
        X_tr.iloc[idxs] = sdf.values
    for c in cols:
        X_tr[c] = X_tr[c].astype(np.int32 if c in ["drug_id", "tissue_id"] else np.float32)

    tfv = time.time()
    X_va = extract_v5_block(R_full, va_c, va_d)
    print(f"  Valid block built in {time.time()-tfv:.1f}s!", flush=True)

    # Merge clean standalone deep learning & SVR features (m_dual_tf, m_svr)
    dtf_o, dtf_v = load_preds("m18_dual_nbr_transformer")
    svr_o, svr_v = load_preds("m27_perdrug_svr")
    X_tr["m_dual_tf"] = dtf_o.astype(np.float32); X_va["m_dual_tf"] = dtf_v.astype(np.float32)
    X_tr["d_gp_dtf"]  = (X_tr["m_gp3"].values - dtf_o).astype(np.float32)
    X_va["d_gp_dtf"]  = (X_va["m_gp3"].values - dtf_v).astype(np.float32)
    X_tr["m_svr"] = svr_o.astype(np.float32); X_va["m_svr"] = svr_v.astype(np.float32)
    X_tr["d_gp_svr"]  = (X_tr["m_gp3"].values - svr_o).astype(np.float32)
    X_va["d_gp_svr"]  = (X_va["m_gp3"].values - svr_v).astype(np.float32)

    print("\n=== 20-FOLD V5 LEVEL-1 MODELS SUMMARY (95% DENSITY -> VALID 100%) ===", flush=True)
    for mc in ["m_gp3", "irls_st4_p3", "m_gp3_2dkron", "cop4_mean_s085", "cop4_mean_2d", "m_gp_wide", "m_stem", "ckrig_pred", "m_soft_impute"]:
        osc, vsc = rmse(y_tr, X_tr[mc].values), rmse(y_va, X_va[mc].values)
        print(f"  {mc:18s}: 20F OOF={osc:.5f} | Valid={vsc:.5f}", flush=True)
        save_preds(f"base20f_{mc}", X_tr[mc].values, X_va[mc].values, {"oof_20f": osc, "valid": vsc})

    X_tr.to_pickle(os.path.join(CACHE_DIR, "X_tr_v5_20f.pkl"))
    X_va.to_pickle(os.path.join(CACHE_DIR, "X_va_v5_20f.pkl"))
    print(f"\nSaved X_tr_v5_20f {X_tr.shape} & X_va_v5_20f {X_va.shape} in {time.time()-t0_all:.1f}s!", flush=True)
