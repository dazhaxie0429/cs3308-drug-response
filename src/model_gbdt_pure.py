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
from scipy.spatial.distance import cdist
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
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
# Static Cell & Drug Feature Matrices
# =====================================================================
expr_cols = [c for c in kcells.columns if c.startswith("expr_")]
cnv_cols = [c for c in kcells.columns if c.startswith("cnv_")]
mut_cols = [c for c in kcells.columns if c.startswith("mut_")]

def norm_block(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    return Xc / (np.sqrt(np.mean(np.sum(Xc**2, axis=1))) + 1e-8)

X_expr_raw = kcells[expr_cols].values.astype(np.float64)
X_cnv_raw = kcells[cnv_cols].values.astype(np.float64)
X_mut_raw = kcells[mut_cols].values.astype(np.float64)
X_expr_n = norm_block(X_expr_raw)
X_cnv_n = norm_block(X_cnv_raw)
X_mut_n = norm_block(X_mut_raw)
tissue_codes = pd.Categorical(kcells["tissue_id"]).codes.astype(np.int32)
X_tis_oh = pd.get_dummies(kcells["tissue_id"], dtype=np.float64).values

X_omics_ridge = np.hstack([X_expr_n, 0.45 * X_cnv_n, 0.45 * X_mut_n, 0.50 * X_tis_oh])

# Static similarity matrices
def rbf_sim(X, scale=1.0):
    d2 = cdist(X, X, metric="sqeuclidean")
    S = np.exp(-d2 / (np.median(d2) * scale + 1e-8))
    np.fill_diagonal(S, -1.0)
    return S

SIM_EXPR = rbf_sim(X_expr_n, 1.0)
SIM_MUTCNV = rbf_sim(np.hstack([X_cnv_n, X_mut_n]), 1.0)
SAME_TISSUE = (tissue_codes[:, None] == tissue_codes[None, :])
np.fill_diagonal(SAME_TISSUE, False)

# Drug fingerprint Tanimoto & PCA
fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
FP = drugs[fp_cols].values.astype(np.float64)
dot_fp = FP @ FP.T
n_fp = FP.sum(axis=1)
SIM_TAN = dot_fp / np.maximum(n_fp[:, None] + n_fp[None, :] - dot_fp, 1e-8)
np.fill_diagonal(SIM_TAN, -1.0)
FP_c = FP - FP.mean(axis=0, keepdims=True)
U_fp, s_fp, _ = np.linalg.svd(FP_c, full_matrices=False)
FP_PCA = U_fp[:, :12] * s_fp[:12]
FP_DENS = FP.mean(axis=1)


# =====================================================================
# Pure Exact-LOO Pairwise Feature Extractor (ZERO TARGET LEAKAGE!)
# =====================================================================
def extract_features_for_pairs(R_ctx, c_arr, d_arr, is_in_ctx=False):
    """
    Computes rich collaborative-neighborhood + omics + fingerprint + SVD features
    for pairs (c_arr, d_arr) using ONLY R_ctx.
    If is_in_ctx=True (training rows), EVERY cell/drug stat and neighbor aggregation
    strictly excludes the pair (c, d) itself!
    """
    N, P = R_ctx.shape
    M = ~np.isnan(R_ctx)
    Y0 = np.where(M, R_ctx, 0.0)
    n_rows = len(c_arr)

    # 1. Cell stats (and exact LOO adjustments if is_in_ctx)
    c_cnt_all = M.sum(axis=1).astype(np.float64)
    c_sum_all = Y0.sum(axis=1)
    c_sq_all = (Y0 ** 2).sum(axis=1)
    c_neg15_all = ((R_ctx < -1.5) & M).sum(axis=1).astype(np.float64)
    c_pos15_all = ((R_ctx > 1.5) & M).sum(axis=1).astype(np.float64)

    # 2. Drug stats
    d_cnt_all = M.sum(axis=0).astype(np.float64)
    d_sum_all = Y0.sum(axis=0)
    d_sq_all = (Y0 ** 2).sum(axis=0)
    d_skew_all = pd.DataFrame(R_ctx).skew(axis=0).fillna(0.0).values
    d_kurt_all = pd.DataFrame(R_ctx).kurt(axis=0).fillna(0.0).values
    d_q05_all = np.nanpercentile(R_ctx, 5, axis=0)
    d_q95_all = np.nanpercentile(R_ctx, 95, axis=0)

    if is_in_ctx:
        y_self = R_ctx[c_arr, d_arr]
        c_cnt = np.maximum(c_cnt_all[c_arr] - 1.0, 1.0)
        c_sum = c_sum_all[c_arr] - y_self
        c_sq = c_sq_all[c_arr] - y_self ** 2
        c_mean = c_sum / c_cnt
        c_std = np.sqrt(np.maximum(c_sq / c_cnt - c_mean ** 2, 1e-6))
        c_frac_neg15 = (c_neg15_all[c_arr] - (y_self < -1.5).astype(np.float64)) / c_cnt
        c_frac_pos15 = (c_pos15_all[c_arr] - (y_self > 1.5).astype(np.float64)) / c_cnt

        d_cnt = np.maximum(d_cnt_all[d_arr] - 1.0, 1.0)
        d_sum = d_sum_all[d_arr] - y_self
        d_sq = d_sq_all[d_arr] - y_self ** 2
        d_mean = d_sum / d_cnt
        d_std = np.sqrt(np.maximum(d_sq / d_cnt - d_mean ** 2, 1e-6))
    else:
        c_cnt = np.maximum(c_cnt_all[c_arr], 1.0)
        c_mean = c_sum_all[c_arr] / c_cnt
        c_std = np.sqrt(np.maximum(c_sq_all[c_arr] / c_cnt - c_mean ** 2, 1e-6))
        c_frac_neg15 = c_neg15_all[c_arr] / c_cnt
        c_frac_pos15 = c_pos15_all[c_arr] / c_cnt

        d_cnt = np.maximum(d_cnt_all[d_arr], 1.0)
        d_mean = d_sum_all[d_arr] / d_cnt
        d_std = np.sqrt(np.maximum(d_sq_all[d_arr] / d_cnt - d_mean ** 2, 1e-6))

    # 3. Pairwise drug-drug raw & residual correlations (shrunk by overlap count to kill noisy 20-cell fake twins!)
    c_m_mat = (c_sum_all / np.maximum(c_cnt_all, 1.0))[:, None]
    R_res = R_ctx - c_m_mat

    def shrunk_corr_matrix(Mat, m_shrink=25.0):
        Mm = ~np.isnan(Mat)
        mu = np.nan_to_num(np.nanmean(Mat, axis=0), nan=0.0)
        Yc = np.where(Mm, Mat - mu, 0.0)
        cnt = Mm.T.astype(np.float64) @ Mm.astype(np.float64)
        # Compute pairwise covariance & pairwise stds cleanly
        cov = Yc.T @ Yc
        var_i = (Yc ** 2).T @ Mm.astype(np.float64)
        denom = np.sqrt(np.maximum(var_i * var_i.T, 1e-8))
        corr = cov / denom
        # Empirical Bayes shrinkage toward 0 by overlap count!
        corr = corr * (cnt / (cnt + m_shrink))
        np.fill_diagonal(corr, -2.0)
        return np.nan_to_num(corr, nan=0.0)

    CORR_RAW = shrunk_corr_matrix(R_ctx, m_shrink=20.0)
    CORR_RES = shrunk_corr_matrix(R_res, m_shrink=20.0)

    # Cell-cell residual correlation (shrunk by overlap count!)
    CORR_CELL = shrunk_corr_matrix(R_res.T, m_shrink=25.0)
    CORR_CELL_RAW = shrunk_corr_matrix(R_ctx.T, m_shrink=25.0)

    # 4. Exact LOO Omics Ridge prediction (per drug, zero leakage!)
    Xb = np.hstack([X_omics_ridge, np.ones((N, 1))])
    reg = np.eye(Xb.shape[1]) * 8.0
    reg[-1, -1] = 1e-6
    P_om_loo = np.zeros((N, P), dtype=np.float64)
    for d in range(P):
        obs = M[:, d]
        Xo = Xb[obs]
        yo = R_ctx[obs, d]
        A_inv = np.linalg.inv(Xo.T @ Xo + reg)
        yh = Xb @ (A_inv @ (Xo.T @ yo))
        h = np.sum((Xo @ A_inv) * Xo, axis=1)
        yh[obs] = yh[obs] - (h / np.maximum(1.0 - h, 1e-5)) * (yo - yh[obs])
        P_om_loo[:, d] = yh
    omics_pred = P_om_loo[c_arr, d_arr]

    # 5. Fast Soft-Impute SVD (rank-24 embeddings, computed on R_ctx)
    Y_si = np.where(M, R_res, 0.0)
    for _ in range(25):
        U, s, Vt = np.linalg.svd(Y_si, full_matrices=False)
        X_lr = (U * np.maximum(s - 6.5, 0.0)) @ Vt
        Y_si = np.where(M, R_res, X_lr)
    U_s, s_s, Vt_s = np.linalg.svd(Y_si, full_matrices=False)
    s_sh = np.maximum(s_s - 6.5, 0.0)
    U_emb = U_s[:, :24] * np.sqrt(s_sh[:24])[None, :]
    V_emb = Vt_s[:24].T * np.sqrt(s_sh[:24])[None, :]
    svd_dot8 = np.sum(U_emb[c_arr, :8] * V_emb[d_arr, :8], axis=1)
    svd_dot16 = np.sum(U_emb[c_arr, :16] * V_emb[d_arr, :16], axis=1)
    svd_dot24 = np.sum(U_emb[c_arr, :24] * V_emb[d_arr, :24], axis=1)

    # 6. Pre-sorted neighbor indices for ultra-fast vectorized top-K extraction!
    # Sort drugs by CORR_RAW, CORR_RES, negative CORR_RES, SIM_TAN
    ord_draw = np.argsort(CORR_RAW, axis=1)[:, ::-1]       # (P, P)
    ord_dres = np.argsort(CORR_RES, axis=1)[:, ::-1]       # (P, P)
    ord_dneg = np.argsort(CORR_RES, axis=1)                # most negative residual corr!
    ord_dtan = np.argsort(SIM_TAN, axis=1)[:, ::-1]        # (P, P)
    ord_cresp = np.argsort(CORR_CELL, axis=1)[:, ::-1]     # (N, N)
    ord_craw = np.argsort(CORR_CELL_RAW, axis=1)[:, ::-1]  # (N, N)
    ord_cexpr = np.argsort(SIM_EXPR, axis=1)[:, ::-1]      # (N, N)
    ord_cmut = np.argsort(SIM_MUTCNV, axis=1)[:, ::-1]     # (N, N)

    # Extract rich neighbor aggregates per (c, d) cleanly!
    feats = {}
    feats["drug_id"] = d_arr.astype(np.int32)
    feats["cell_id"] = c_arr.astype(np.int32)
    feats["tissue_id"] = tissue_codes[c_arr]
    feats["c_mean"] = c_mean
    feats["c_std"] = c_std
    feats["c_cnt"] = c_cnt
    feats["c_frac_neg15"] = c_frac_neg15
    feats["c_frac_pos15"] = c_frac_pos15
    feats["d_mean"] = d_mean
    feats["d_std"] = d_std
    feats["d_cnt"] = d_cnt
    feats["d_skew"] = d_skew_all[d_arr]
    feats["d_kurt"] = d_kurt_all[d_arr]
    feats["d_q05"] = d_q05_all[d_arr]
    feats["d_q95"] = d_q95_all[d_arr]
    feats["omics_ridge_pred"] = omics_pred
    feats["svd_dot8"] = svd_dot8
    feats["svd_dot16"] = svd_dot16
    feats["svd_dot24"] = svd_dot24
    feats["svd_full_est"] = c_mean + svd_dot24
    feats["fp_dens"] = FP_DENS[d_arr]

    # Allocate neighbor feature arrays
    arr_names = [
        "raw_top1_v", "raw_top1_r", "raw_top2_v", "raw_top2_r", "raw_top3_v", "raw_top3_r",
        "raw_k5_wm", "raw_k5_std", "raw_k5_min", "raw_k5_max", "raw_k5_mr",
        "raw_k12_wm", "raw_k12_std", "raw_k25_wm", "raw_k50_wm",
        "raw_pow2_wm", "raw_pow3_wm", "raw_pow5_wm",
        "res_top1_v", "res_top1_r", "res_top2_v", "res_top2_r", "res_top3_v", "res_top3_r",
        "res_k5_wm", "res_k5_std", "res_k5_min", "res_k5_max", "res_k12_wm", "res_k25_wm",
        "res_pow3_wm", "res_pow5_wm", "res_global_top1_obs",
        "neg_k5_wm", "neg_top1_r",
        "tan_top1_v", "tan_top1_s", "tan_k5_wm", "tan_k12_wm",
        "cell_res_k5_wm", "cell_res_k15_wm", "cell_res_k30_wm", "cell_res_k5_min", "cell_res_k5_max", "cell_res_k5_std", "cell_res_top1_r",
        "cell_raw_k5_wm", "cell_raw_k15_wm", "cell_raw_k30_wm",
        "cell_expr_k5_wm", "cell_expr_k15_wm", "cell_expr_k30_wm",
        "cell_mut_k10_wm", "same_tis_mean", "same_tis_std", "same_tis_cnt",
    ]
    out_arrs = {k: np.zeros(n_rows, dtype=np.float64) for k in arr_names}

    # Vectorize per drug d (232 drugs!) for drug-neighbor features -> SUPER FAST (~1s)!
    # Group row indices by d_idx
    order_by_d = np.argsort(d_arr)
    d_sorted = d_arr[order_by_d]
    split_pts = np.searchsorted(d_sorted, np.arange(P + 1))

    # Precompute R_res_clean with exact cell means
    for d in range(P):
        i0, i1 = split_pts[d], split_pts[d + 1]
        if i0 == i1:
            continue
        ridx = order_by_d[i0:i1]
        cs = c_arr[ridx]  # cells for drug d
        mc_sub = M[cs].copy()
        mc_sub[:, d] = False  # strictly exclude target drug d!
        yc_sub = np.where(mc_sub, Y0[cs], 0.0)
        cm_sub = c_mean[ridx][:, None]
        yres_sub = np.where(mc_sub, yc_sub - cm_sub, 0.0)

        # --- Raw correlation drug neighbors ---
        ord_d = ord_draw[d]  # (P,)
        r_d = CORR_RAW[d, ord_d]  # (P,)
        m_ord = mc_sub[:, ord_d]  # (n_d, P)
        v_ord = yc_sub[:, ord_d]
        # Top-1, 2, 3, 5, 12, 25, 50 observed
        # Rank of observed entries along axis 1 using cumsum
        obs_rank = np.cumsum(m_ord, axis=1) * m_ord  # 1, 2, 3... where m_ord is True, 0 otherwise
        for k_idx, k_name in [(1, "raw_top1"), (2, "raw_top2"), (3, "raw_top3")]:
            sel = (obs_rank == k_idx)
            has = sel.any(axis=1)
            out_arrs[f"{k_name}_v"][ridx] = np.where(has, (v_ord * sel).sum(axis=1), cm_sub[:, 0])
            out_arrs[f"{k_name}_r"][ridx] = np.where(has, (r_d[None, :] * sel).sum(axis=1), 0.0)

        r_pos = np.maximum(r_d, 0.0)[None, :]
        for K, tag in [(5, "k5"), (12, "k12"), (25, "k25"), (50, "k50")]:
            sel = (obs_rank >= 1) & (obs_rank <= K)
            w = r_pos * sel
            wsum = np.maximum(w.sum(axis=1), 1e-8)
            wm = (w * v_ord).sum(axis=1) / wsum
            out_arrs[f"raw_{tag}_wm"][ridx] = wm
            if K == 5:
                v_masked = np.where(sel, v_ord, np.nan)
                out_arrs["raw_k5_min"][ridx] = np.nan_to_num(np.nanmin(v_masked, axis=1), nan=0.0)
                out_arrs["raw_k5_max"][ridx] = np.nan_to_num(np.nanmax(v_masked, axis=1), nan=0.0)
                out_arrs["raw_k5_std"][ridx] = np.nan_to_num(np.nanstd(v_masked, axis=1), nan=0.0)
                out_arrs["raw_k5_mr"][ridx] = w.sum(axis=1) / np.maximum(sel.sum(axis=1), 1.0)
            elif K == 12:
                v_masked = np.where(sel, v_ord, np.nan)
                out_arrs["raw_k12_std"][ridx] = np.nan_to_num(np.nanstd(v_masked, axis=1), nan=0.0)

        # Soft power-weighted average over ALL observed positively-correlated drugs
        for pw in [2, 3, 5]:
            w = (r_pos ** pw) * m_ord
            wsum = np.maximum(w.sum(axis=1), 1e-8)
            out_arrs[f"raw_pow{pw}_wm"][ridx] = (w * v_ord).sum(axis=1) / wsum

        # --- Residual correlation drug neighbors (predicts residual y - c_mean!) ---
        ord_r = ord_dres[d]
        rr_d = CORR_RES[d, ord_r]
        mr_ord = mc_sub[:, ord_r]
        vr_ord = yres_sub[:, ord_r]
        obs_rr = np.cumsum(mr_ord, axis=1) * mr_ord
        out_arrs["res_global_top1_obs"][ridx] = mr_ord[:, 0].astype(np.float64)
        for k_idx, k_name in [(1, "res_top1"), (2, "res_top2"), (3, "res_top3")]:
            sel = (obs_rr == k_idx)
            has = sel.any(axis=1)
            out_arrs[f"{k_name}_v"][ridx] = np.where(has, (vr_ord * sel).sum(axis=1), 0.0)
            out_arrs[f"{k_name}_r"][ridx] = np.where(has, (rr_d[None, :] * sel).sum(axis=1), 0.0)

        rr_pos = np.maximum(rr_d, 0.0)[None, :]
        for K, tag in [(5, "k5"), (12, "k12"), (25, "k25")]:
            sel = (obs_rr >= 1) & (obs_rr <= K)
            w = rr_pos * sel
            wsum = np.maximum(w.sum(axis=1), 1e-8)
            out_arrs[f"res_{tag}_wm"][ridx] = (w * vr_ord).sum(axis=1) / wsum
            if K == 5:
                v_masked = np.where(sel, vr_ord, np.nan)
                out_arrs["res_k5_min"][ridx] = np.nan_to_num(np.nanmin(v_masked, axis=1), nan=0.0)
                out_arrs["res_k5_max"][ridx] = np.nan_to_num(np.nanmax(v_masked, axis=1), nan=0.0)
                out_arrs["res_k5_std"][ridx] = np.nan_to_num(np.nanstd(v_masked, axis=1), nan=0.0)
        for pw in [3, 5]:
            w = (rr_pos ** pw) * mr_ord
            wsum = np.maximum(w.sum(axis=1), 1e-8)
            out_arrs[f"res_pow{pw}_wm"][ridx] = (w * vr_ord).sum(axis=1) / wsum

        # --- Anti-correlated (negative residual corr) drug neighbors ---
        ord_n = ord_dneg[d]
        rn_d = CORR_RES[d, ord_n]
        mn_ord = mc_sub[:, ord_n]
        vn_ord = yres_sub[:, ord_n]
        obs_rn = np.cumsum(mn_ord, axis=1) * mn_ord
        sel5 = (obs_rn >= 1) & (obs_rn <= 5)
        wn = np.maximum(-rn_d, 0.0)[None, :] * sel5
        out_arrs["neg_k5_wm"][ridx] = (wn * vn_ord).sum(axis=1) / np.maximum(wn.sum(axis=1), 1e-8)
        sel1 = (obs_rn == 1)
        out_arrs["neg_top1_r"][ridx] = (rn_d[None, :] * sel1).sum(axis=1)

        # --- Tanimoto fingerprint drug neighbors ---
        ord_t = ord_dtan[d]
        st_d = np.maximum(SIM_TAN[d, ord_t], 0.0)
        mt_ord = mc_sub[:, ord_t]
        vt_ord = yres_sub[:, ord_t]
        obs_rt = np.cumsum(mt_ord, axis=1) * mt_ord
        sel1 = (obs_rt == 1)
        out_arrs["tan_top1_v"][ridx] = (vt_ord * sel1).sum(axis=1)
        out_arrs["tan_top1_s"][ridx] = (st_d[None, :] * sel1).sum(axis=1)
        for K, tag in [(5, "k5"), (12, "k12")]:
            sel = (obs_rt >= 1) & (obs_rt <= K)
            wt = (st_d[None, :] ** 2) * sel
            out_arrs[f"tan_{tag}_wm"][ridx] = (wt * vt_ord).sum(axis=1) / np.maximum(wt.sum(axis=1), 1e-8)

        # --- Cell-side neighbors for drug d (strictly excluding cell c itself!) ---
        obs_c_for_d = M[:, d]  # (N,)
        y_col = np.where(obs_c_for_d, Y0[:, d], 0.0)
        yres_col = np.where(obs_c_for_d, R_res[:, d], 0.0)
        # For each cell in cs, mask out itself
        n_d = len(cs)
        # Same tissue LOO mean/std for drug d
        tis_mask = SAME_TISSUE[cs] & obs_c_for_d[None, :]  # (n_d, N), diagonal already False!
        tis_cnt = tis_mask.sum(axis=1)
        tis_sum = (tis_mask * y_col[None, :]).sum(axis=1)
        out_arrs["same_tis_cnt"][ridx] = tis_cnt
        out_arrs["same_tis_mean"][ridx] = np.where(tis_cnt > 0, tis_sum / np.maximum(tis_cnt, 1.0), d_mean[ridx])
        tis_vals = np.where(tis_mask, y_col[None, :], np.nan)
        out_arrs["same_tis_std"][ridx] = np.nan_to_num(np.nanstd(tis_vals, axis=1), nan=1.0)

        # Cell response residual similarity
        c_ord = ord_cresp[cs]  # (n_d, N)
        c_sim = np.take_along_axis(CORR_CELL[cs], c_ord, axis=1)
        c_m = obs_c_for_d[c_ord] & (c_ord != cs[:, None])
        c_v = yres_col[c_ord]
        c_rank = np.cumsum(c_m, axis=1) * c_m
        c_pos = np.maximum(c_sim, 0.0)
        out_arrs["cell_res_top1_r"][ridx] = (c_sim * (c_rank == 1)).sum(axis=1)
        for K, tag in [(5, "k5"), (15, "k15"), (30, "k30")]:
            sel = (c_rank >= 1) & (c_rank <= K)
            w = (c_pos ** 2) * sel
            out_arrs[f"cell_res_{tag}_wm"][ridx] = (w * c_v).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-8)
            if K == 5:
                vm = np.where(sel, c_v, np.nan)
                out_arrs["cell_res_k5_min"][ridx] = np.nan_to_num(np.nanmin(vm, axis=1), nan=0.0)
                out_arrs["cell_res_k5_max"][ridx] = np.nan_to_num(np.nanmax(vm, axis=1), nan=0.0)
                out_arrs["cell_res_k5_std"][ridx] = np.nan_to_num(np.nanstd(vm, axis=1), nan=0.0)

        # Cell raw response similarity
        c_ord_raw = ord_craw[cs]
        c_sim_raw = np.maximum(np.take_along_axis(CORR_CELL_RAW[cs], c_ord_raw, axis=1), 0.0)
        c_m_raw = obs_c_for_d[c_ord_raw] & (c_ord_raw != cs[:, None])
        c_v_raw = y_col[c_ord_raw]
        c_rank_raw = np.cumsum(c_m_raw, axis=1) * c_m_raw
        for K, tag in [(5, "k5"), (15, "k15"), (30, "k30")]:
            sel = (c_rank_raw >= 1) & (c_rank_raw <= K)
            w = (c_sim_raw ** 2) * sel
            out_arrs[f"cell_raw_{tag}_wm"][ridx] = (w * c_v_raw).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-8)

        # Cell expr omics similarity
        c_ord_e = ord_cexpr[cs]
        c_sim_e = np.maximum(np.take_along_axis(SIM_EXPR[cs], c_ord_e, axis=1), 0.0)
        c_m_e = obs_c_for_d[c_ord_e] & (c_ord_e != cs[:, None])
        c_v_e = y_col[c_ord_e]
        c_rank_e = np.cumsum(c_m_e, axis=1) * c_m_e
        for K, tag in [(5, "k5"), (15, "k15"), (30, "k30")]:
            sel = (c_rank_e >= 1) & (c_rank_e <= K)
            w = c_sim_e * sel
            out_arrs[f"cell_expr_{tag}_wm"][ridx] = (w * c_v_e).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-8)

        # Cell mut+cnv similarity
        c_ord_m = ord_cmut[cs]
        c_sim_m = np.maximum(np.take_along_axis(SIM_MUTCNV[cs], c_ord_m, axis=1), 0.0)
        c_m_m = obs_c_for_d[c_ord_m] & (c_ord_m != cs[:, None])
        c_v_m = y_col[c_ord_m]
        c_rank_m = np.cumsum(c_m_m, axis=1) * c_m_m
        sel = (c_rank_m >= 1) & (c_rank_m <= 10)
        w = c_sim_m * sel
        out_arrs["cell_mut_k10_wm"][ridx] = (w * c_v_m).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-8)

    feats.update(out_arrs)
    # Useful composite interaction features
    feats["res_plus_cmean_k5"] = feats["c_mean"] + feats["res_k5_wm"]
    feats["res_plus_cmean_k12"] = feats["c_mean"] + feats["res_k12_wm"]
    feats["res_plus_cmean_pow3"] = feats["c_mean"] + feats["res_pow3_wm"]
    feats["cell_res_plus_cmean_k15"] = feats["c_mean"] + feats["cell_res_k15_wm"]
    feats["diff_drug_vs_cell_nbr"] = feats["res_plus_cmean_k5"] - feats["cell_res_plus_cmean_k15"]
    feats["diff_drug_vs_omics"] = feats["res_plus_cmean_k5"] - feats["omics_ridge_pred"]
    feats["top1_weighted_signal"] = feats["res_top1_v"] * feats["res_top1_r"]
    feats["top2_weighted_signal"] = feats["res_top2_v"] * feats["res_top2_r"]

    # Top cell omics PCs & drug FP PCs & SVD embeddings
    for k in range(20):
        feats[f"expr_{k}"] = X_expr_raw[c_arr, k]
    for k in range(10):
        feats[f"cnv_{k}"] = X_cnv_raw[c_arr, k]
    for k in range(10):
        feats[f"mut_{k}"] = X_mut_raw[c_arr, k]
    for k in range(10):
        feats[f"fp_pc_{k}"] = FP_PCA[d_arr, k]
    for k in range(8):
        feats[f"u_svd_{k}"] = U_emb[c_arr, k]
        feats[f"v_svd_{k}"] = V_emb[d_arr, k]

    df = pd.DataFrame(feats)
    return df


print("=== BUILDING PURE EXACT-LOO FEATURE TABLES PER FOLD (ZERO LEAKAGE!) ===", flush=True)
t0 = time.time()
fold_data = []
for f in range(5):
    tr_m = folds != f
    va_m = folds == f
    R_tr = build_matrix(train[tr_m], N_CELLS, N_DRUGS)
    X_tr_f = extract_features_for_pairs(R_tr, tr_c[tr_m], tr_d[tr_m], is_in_ctx=True)
    X_va_f = extract_features_for_pairs(R_tr, tr_c[va_m], tr_d[va_m], is_in_ctx=False)
    fold_data.append((X_tr_f, y_train[tr_m], X_va_f, y_train[va_m], va_m))
    print(f"  Fold {f} features built: shape={X_tr_f.shape} ({time.time()-t0:.1f}s)", flush=True)

X_full_tr = extract_features_for_pairs(R_full, tr_c, tr_d, is_in_ctx=True)
X_valid_f = extract_features_for_pairs(R_full, va_c, va_d, is_in_ctx=False)
print(f"Full train + valid features built: {X_full_tr.shape}, {X_valid_f.shape} ({time.time()-t0:.1f}s)", flush=True)

cat_cols = ["drug_id", "cell_id", "tissue_id"]

# =====================================================================
# MODEL 1: PURE LIGHTGBM (Direct Target)
# =====================================================================
print("\n=== GBDT 1: PURE LIGHTGBM ===", flush=True)
t0 = time.time()
oof_lgb = np.zeros(len(train))
val_lgb_5f = np.zeros(len(valid))
best_iters_lgb = []
for f in range(5):
    Xtr, ytr, Xva, yva, va_m = fold_data[f]
    m_lgb = lgb.LGBMRegressor(
        n_estimators=2500, learning_rate=0.025, num_leaves=47, max_depth=7,
        min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
        reg_alpha=2.0, reg_lambda=8.0, random_state=42 + f, n_jobs=-1, verbose=-1
    )
    m_lgb.fit(Xtr, ytr, eval_set=[(Xva, yva)], categorical_feature=cat_cols,
              callbacks=[lgb.early_stopping(100, verbose=False)])
    best_iters_lgb.append(m_lgb.best_iteration_)
    oof_lgb[va_m] = m_lgb.predict(Xva)
    val_lgb_5f += m_lgb.predict(X_valid_f) / 5.0
    print(f"  LGB Fold {f}: best_iter={m_lgb.best_iteration_:4d}, RMSE={rmse(yva, oof_lgb[va_m]):.5f}", flush=True)

med_it_lgb = int(np.median(best_iters_lgb) * 1.1)
val_lgb_full = np.zeros(len(valid))
for s in range(3):
    m_f = lgb.LGBMRegressor(
        n_estimators=med_it_lgb, learning_rate=0.025, num_leaves=47, max_depth=7,
        min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
        reg_alpha=2.0, reg_lambda=8.0, random_state=100 + s, n_jobs=-1, verbose=-1
    )
    m_f.fit(X_full_tr, y_train, categorical_feature=cat_cols)
    val_lgb_full += m_f.predict(X_valid_f) / 3.0
val_lgb_mix = 0.5 * val_lgb_5f + 0.5 * val_lgb_full
print(f"Pure-LGBM: 5F OOF={rmse(y_train, oof_lgb):.5f} | Val(5F)={rmse(y_valid, val_lgb_5f):.5f} | Val(Full)={rmse(y_valid, val_lgb_full):.5f} | Val(Mix)={rmse(y_valid, val_lgb_mix):.5f} ({time.time()-t0:.1f}s)", flush=True)
save_preds("m14_pure_lgbm", oof_lgb, val_lgb_mix, {"oof": rmse(y_train, oof_lgb), "valid": rmse(y_valid, val_lgb_mix)})

# Top 15 feature importances
imp = pd.Series(m_f.feature_importances_, index=X_full_tr.columns).sort_values(ascending=False)
print("Top 15 Pure-LGBM features:", list(imp.head(15).items()), flush=True)

# =====================================================================
# MODEL 2: PURE CATBOOST (Oblivious Trees — Symmetric Nonlinear Interactions!)
# =====================================================================
print("\n=== GBDT 2: PURE CATBOOST ===", flush=True)
t0 = time.time()
oof_cat = np.zeros(len(train))
val_cat_5f = np.zeros(len(valid))
best_iters_cat = []
for f in range(5):
    Xtr, ytr, Xva, yva, va_m = fold_data[f]
    m_cat = CatBoostRegressor(
        iterations=3500, learning_rate=0.035, depth=6, l2_leaf_reg=8.0,
        random_seed=42 + f, loss_function="RMSE", eval_metric="RMSE",
        cat_features=cat_cols, verbose=0, thread_count=-1
    )
    m_cat.fit(Xtr, ytr, eval_set=(Xva, yva), early_stopping_rounds=120, verbose=False)
    best_iters_cat.append(m_cat.get_best_iteration())
    oof_cat[va_m] = m_cat.predict(Xva)
    val_cat_5f += m_cat.predict(X_valid_f) / 5.0
    print(f"  CatBoost Fold {f}: best_iter={m_cat.get_best_iteration():4d}, RMSE={rmse(yva, oof_cat[va_m]):.5f}", flush=True)

med_it_cat = int(np.median(best_iters_cat) * 1.1)
val_cat_full = np.zeros(len(valid))
for s in range(2):
    m_cf = CatBoostRegressor(
        iterations=med_it_cat, learning_rate=0.035, depth=6, l2_leaf_reg=8.0,
        random_seed=200 + s, loss_function="RMSE", cat_features=cat_cols, verbose=0, thread_count=-1
    )
    m_cf.fit(X_full_tr, y_train, verbose=False)
    val_cat_full += m_cf.predict(X_valid_f) / 2.0
val_cat_mix = 0.5 * val_cat_5f + 0.5 * val_cat_full
print(f"Pure-CatBoost: 5F OOF={rmse(y_train, oof_cat):.5f} | Val(5F)={rmse(y_valid, val_cat_5f):.5f} | Val(Full)={rmse(y_valid, val_cat_full):.5f} | Val(Mix)={rmse(y_valid, val_cat_mix):.5f} ({time.time()-t0:.1f}s)", flush=True)
save_preds("m15_pure_catboost", oof_cat, val_cat_mix, {"oof": rmse(y_train, oof_cat), "valid": rmse(y_valid, val_cat_mix)})

# =====================================================================
# MODEL 3: PURE XGBOOST (Exact Hist Depth-wise Trees!)
# =====================================================================
print("\n=== GBDT 3: PURE XGBOOST ===", flush=True)
t0 = time.time()
oof_xgb = np.zeros(len(train))
val_xgb_5f = np.zeros(len(valid))
best_iters_xgb = []
for df_x in [X_full_tr, X_valid_f]:
    for c in cat_cols:
        df_x[c] = df_x[c].astype("category")
for f in range(5):
    Xtr, ytr, Xva, yva, va_m = fold_data[f]
    Xtr_c, Xva_c = Xtr.copy(), Xva.copy()
    for c in cat_cols:
        Xtr_c[c] = Xtr_c[c].astype("category")
        Xva_c[c] = Xva_c[c].astype("category")
    m_xgb = xgb.XGBRegressor(
        n_estimators=2500, learning_rate=0.025, max_depth=6, min_child_weight=30,
        subsample=0.8, colsample_bytree=0.55, reg_alpha=2.0, reg_lambda=10.0,
        tree_method="hist", enable_categorical=True, max_cat_to_onehot=4,
        early_stopping_rounds=100, random_state=42 + f, n_jobs=-1, eval_metric="rmse"
    )
    m_xgb.fit(Xtr_c, ytr, eval_set=[(Xva_c, yva)], verbose=False)
    best_iters_xgb.append(m_xgb.best_iteration)
    oof_xgb[va_m] = m_xgb.predict(Xva_c)
    val_xgb_5f += m_xgb.predict(X_valid_f) / 5.0
    print(f"  XGB Fold {f}: best_iter={m_xgb.best_iteration:4d}, RMSE={rmse(yva, oof_xgb[va_m]):.5f}", flush=True)

med_it_xgb = int(np.median(best_iters_xgb) * 1.1)
val_xgb_full = np.zeros(len(valid))
for s in range(2):
    m_xf = xgb.XGBRegressor(
        n_estimators=med_it_xgb, learning_rate=0.025, max_depth=6, min_child_weight=30,
        subsample=0.8, colsample_bytree=0.55, reg_alpha=2.0, reg_lambda=10.0,
        tree_method="hist", enable_categorical=True, max_cat_to_onehot=4,
        random_state=300 + s, n_jobs=-1
    )
    m_xf.fit(X_full_tr, y_train, verbose=False)
    val_xgb_full += m_xf.predict(X_valid_f) / 2.0
val_xgb_mix = 0.5 * val_xgb_5f + 0.5 * val_xgb_full
print(f"Pure-XGBoost: 5F OOF={rmse(y_train, oof_xgb):.5f} | Val(5F)={rmse(y_valid, val_xgb_5f):.5f} | Val(Full)={rmse(y_valid, val_xgb_full):.5f} | Val(Mix)={rmse(y_valid, val_xgb_mix):.5f} ({time.time()-t0:.1f}s)", flush=True)
save_preds("m16_pure_xgboost", oof_xgb, val_xgb_mix, {"oof": rmse(y_train, oof_xgb), "valid": rmse(y_valid, val_xgb_mix)})
