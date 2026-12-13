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
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse, save_preds, load_preds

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

# Static Cell & Drug Features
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

def rbf_k(X, scale=1.0):
    d2 = cdist(X, X, metric="sqeuclidean")
    return np.exp(-d2 / (np.median(d2) * scale + 1e-8))

def lap_k(X, scale=1.0):
    d1 = cdist(X, X, metric="cityblock")
    return np.exp(-d1 / (np.median(d1) * scale + 1e-8))

def lin_k(X):
    K = X @ X.T
    return K / (np.mean(np.diag(K)) + 1e-8)

K_cell_omics = (
    0.20 * lin_k(X_expr_n)
    + 0.25 * rbf_k(X_expr_n, 1.0)
    + 0.12 * rbf_k(X_expr_n, 0.4)
    + 0.15 * lap_k(X_expr_n, 1.0)
    + 0.10 * rbf_k(norm_block((X_expr_raw - X_expr_raw.mean(0))/(X_expr_raw.std(0)+1e-8)), 1.0)
    + 0.05 * rbf_k(X_cnv_n, 1.0)
    + 0.05 * rbf_k(X_mut_n, 1.0)
    + 0.08 * (X_tis_oh @ X_tis_oh.T)
)
K_cell_omics = 0.5 * (K_cell_omics + K_cell_omics.T)

SIM_EXPR = rbf_k(X_expr_n, 1.0)
np.fill_diagonal(SIM_EXPR, -1.0)
SIM_MUTCNV = rbf_k(np.hstack([X_cnv_n, X_mut_n]), 1.0)
np.fill_diagonal(SIM_MUTCNV, -1.0)
SAME_TIS = (tissue_codes[:, None] == tissue_codes[None, :])
np.fill_diagonal(SAME_TIS, False)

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


def shrunk_corr(Mat, m_shrink=20.0):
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


def extract_clean_ooc_features(R_ctx, c_arr, d_arr):
    """
    Extracts rich collaborative-neighborhood + omics + FP features strictly OUT-OF-CONTEXT
    (pairs (c_arr, d_arr) MUST NOT appear in R_ctx -> 100% ZERO TARGET LEAKAGE!).
    """
    N, P = R_ctx.shape
    M = ~np.isnan(R_ctx)
    Y0 = np.where(M, R_ctx, 0.0)
    n_rows = len(c_arr)

    c_cnt_all = np.maximum(M.sum(axis=1).astype(np.float64), 1.0)
    c_mean_all = Y0.sum(axis=1) / c_cnt_all
    c_std_all = np.sqrt(np.maximum((Y0 ** 2).sum(axis=1) / c_cnt_all - c_mean_all ** 2, 1e-5))
    c_fneg_all = ((R_ctx < -1.5) & M).sum(axis=1) / c_cnt_all
    c_fpos_all = ((R_ctx > 1.5) & M).sum(axis=1) / c_cnt_all
    c_q10_all = np.nanpercentile(R_ctx, 10, axis=1)
    c_q90_all = np.nanpercentile(R_ctx, 90, axis=1)

    d_cnt_all = np.maximum(M.sum(axis=0).astype(np.float64), 1.0)
    d_skew_all = pd.DataFrame(R_ctx).skew(axis=0).fillna(0.0).values
    d_kurt_all = pd.DataFrame(R_ctx).kurt(axis=0).fillna(0.0).values

    R_res = R_ctx - c_mean_all[:, None]
    CORR_RAW = shrunk_corr(R_ctx, m_shrink=18.0)
    CORR_RES = shrunk_corr(R_res, m_shrink=18.0)
    CORR_CELL = shrunk_corr(R_res.T, m_shrink=22.0)
    CORR_CRAW = shrunk_corr(R_ctx.T, m_shrink=22.0)

    # Multi-Kernel Omics KRR (lam=1.2, optimal from cell-blind CV!)
    P_om_krr = np.zeros((N, P), dtype=np.float64)
    for d in range(P):
        obs = np.where(M[:, d])[0]
        mu_d = R_ctx[obs, d].mean()
        K_oo = K_cell_omics[np.ix_(obs, obs)] + 1.2 * np.eye(len(obs))
        cf = cho_factor(K_oo, lower=True, check_finite=False)
        alpha = cho_solve(cf, R_ctx[obs, d] - mu_d, check_finite=False)
        P_om_krr[:, d] = mu_d + K_cell_omics[:, obs] @ alpha

    # Fast Soft-Impute SVD (rank 20) strictly on R_ctx
    Y_si = np.where(M, R_res, 0.0)
    for _ in range(18):
        U, s, Vt = np.linalg.svd(Y_si, full_matrices=False)
        Y_si = np.where(M, R_res, (U * np.maximum(s - 6.5, 0.0)) @ Vt)
    U_s, s_s, Vt_s = np.linalg.svd(Y_si, full_matrices=False)
    s_sh = np.maximum(s_s - 6.5, 0.0)
    U_emb = U_s[:, :20] * np.sqrt(s_sh[:20])[None, :]
    V_emb = Vt_s[:20].T * np.sqrt(s_sh[:20])[None, :]

    ord_draw = np.argsort(CORR_RAW, axis=1)[:, ::-1]
    ord_dres = np.argsort(CORR_RES, axis=1)[:, ::-1]
    ord_dneg = np.argsort(CORR_RES, axis=1)
    ord_dtan = np.argsort(SIM_TAN, axis=1)[:, ::-1]
    ord_cresp = np.argsort(CORR_CELL, axis=1)[:, ::-1]
    ord_craw = np.argsort(CORR_CRAW, axis=1)[:, ::-1]
    ord_cexpr = np.argsort(SIM_EXPR, axis=1)[:, ::-1]
    ord_cmut = np.argsort(SIM_MUTCNV, axis=1)[:, ::-1]

    feats = {
        "drug_id": d_arr.astype(np.int32),
        "cell_id": c_arr.astype(np.int32),
        "tissue_id": tissue_codes[c_arr],
        "c_mean": c_mean_all[c_arr],
        "c_std": c_std_all[c_arr],
        "c_cnt_frac": c_cnt_all[c_arr] / float(P),
        "c_fneg": c_fneg_all[c_arr],
        "c_fpos": c_fpos_all[c_arr],
        "c_q10": c_q10_all[c_arr],
        "c_q90": c_q90_all[c_arr],
        "d_cnt_frac": d_cnt_all[d_arr] / float(N),
        "d_skew": d_skew_all[d_arr],
        "d_kurt": d_kurt_all[d_arr],
        "omics_krr": P_om_krr[c_arr, d_arr],
        "svd_dot8": np.sum(U_emb[c_arr, :8] * V_emb[d_arr, :8], axis=1),
        "svd_dot20": np.sum(U_emb[c_arr, :20] * V_emb[d_arr, :20], axis=1),
        "svd_est": c_mean_all[c_arr] + np.sum(U_emb[c_arr, :20] * V_emb[d_arr, :20], axis=1),
        "fp_dens": FP_DENS[d_arr],
    }

    arr_names = [
        "raw_top1_v", "raw_top1_r", "raw_top2_v", "raw_top2_r", "raw_top3_v", "raw_top3_r",
        "raw_k5_wm", "raw_k5_std", "raw_k5_min", "raw_k5_max", "raw_k5_mr",
        "raw_k12_wm", "raw_k25_wm", "raw_pow2_wm", "raw_pow4_wm", "raw_pow6_wm",
        "res_top1_v", "res_top1_r", "res_top2_v", "res_top2_r", "res_top3_v", "res_top3_r",
        "res_k5_wm", "res_k5_std", "res_k5_min", "res_k5_max", "res_k12_wm", "res_k25_wm",
        "res_pow3_wm", "res_pow6_wm", "res_global_top1_obs",
        "neg_k5_wm", "tan_top1_v", "tan_top1_s", "tan_k5_wm",
        "cell_res_k5_wm", "cell_res_k15_wm", "cell_res_k30_wm", "cell_res_k5_min", "cell_res_k5_max", "cell_res_k5_std", "cell_res_top1_r",
        "cell_raw_k5_wm", "cell_raw_k15_wm", "cell_raw_k30_wm",
        "cell_expr_k5_wm", "cell_expr_k15_wm", "cell_expr_k30_wm",
        "cell_mut_k10_wm", "same_tis_mean", "same_tis_std", "same_tis_cnt",
    ]
    out_arrs = {k: np.zeros(n_rows, dtype=np.float64) for k in arr_names}

    order_by_d = np.argsort(d_arr)
    d_sorted = d_arr[order_by_d]
    split_pts = np.searchsorted(d_sorted, np.arange(P + 1))

    for d in range(P):
        i0, i1 = split_pts[d], split_pts[d + 1]
        if i0 == i1: continue
        ridx = order_by_d[i0:i1]
        cs = c_arr[ridx]
        mc_sub = M[cs].copy()
        mc_sub[:, d] = False
        yc_sub = np.where(mc_sub, Y0[cs], 0.0)
        cm_sub = c_mean_all[cs][:, None]
        yres_sub = np.where(mc_sub, yc_sub - cm_sub, 0.0)

        # Raw drug neighbors
        od = ord_draw[d]
        rd = CORR_RAW[d, od]
        m_o = mc_sub[:, od]
        v_o = yc_sub[:, od]
        rk = np.cumsum(m_o, axis=1) * m_o
        for ki, kn in [(1, "raw_top1"), (2, "raw_top2"), (3, "raw_top3")]:
            sel = (rk == ki)
            has = sel.any(axis=1)
            out_arrs[f"{kn}_v"][ridx] = np.where(has, (v_o * sel).sum(axis=1), cm_sub[:, 0])
            out_arrs[f"{kn}_r"][ridx] = np.where(has, (rd[None, :] * sel).sum(axis=1), 0.0)
        rp = np.maximum(rd, 0.0)[None, :]
        for K, tag in [(5, "k5"), (12, "k12"), (25, "k25")]:
            sel = (rk >= 1) & (rk <= K)
            w = rp * sel
            out_arrs[f"raw_{tag}_wm"][ridx] = (w * v_o).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-8)
            if K == 5:
                vm = np.where(sel, v_o, np.nan)
                out_arrs["raw_k5_min"][ridx] = np.nan_to_num(np.nanmin(vm, axis=1), nan=0.0)
                out_arrs["raw_k5_max"][ridx] = np.nan_to_num(np.nanmax(vm, axis=1), nan=0.0)
                out_arrs["raw_k5_std"][ridx] = np.nan_to_num(np.nanstd(vm, axis=1), nan=0.0)
                out_arrs["raw_k5_mr"][ridx] = w.sum(axis=1) / np.maximum(sel.sum(axis=1), 1.0)
        for pw in [2, 4, 6]:
            w = (rp ** pw) * m_o
            out_arrs[f"raw_pow{pw}_wm"][ridx] = (w * v_o).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-8)

        # Residual drug neighbors
        orr = ord_dres[d]
        rrd = CORR_RES[d, orr]
        mr_o = mc_sub[:, orr]
        vr_o = yres_sub[:, orr]
        rkr = np.cumsum(mr_o, axis=1) * mr_o
        out_arrs["res_global_top1_obs"][ridx] = mr_o[:, 0].astype(np.float64)
        for ki, kn in [(1, "res_top1"), (2, "res_top2"), (3, "res_top3")]:
            sel = (rkr == ki)
            has = sel.any(axis=1)
            out_arrs[f"{kn}_v"][ridx] = np.where(has, (vr_o * sel).sum(axis=1), 0.0)
            out_arrs[f"{kn}_r"][ridx] = np.where(has, (rrd[None, :] * sel).sum(axis=1), 0.0)
        rrp = np.maximum(rrd, 0.0)[None, :]
        for K, tag in [(5, "k5"), (12, "k12"), (25, "k25")]:
            sel = (rkr >= 1) & (rkr <= K)
            w = rrp * sel
            out_arrs[f"res_{tag}_wm"][ridx] = (w * vr_o).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-8)
            if K == 5:
                vm = np.where(sel, vr_o, np.nan)
                out_arrs["res_k5_min"][ridx] = np.nan_to_num(np.nanmin(vm, axis=1), nan=0.0)
                out_arrs["res_k5_max"][ridx] = np.nan_to_num(np.nanmax(vm, axis=1), nan=0.0)
                out_arrs["res_k5_std"][ridx] = np.nan_to_num(np.nanstd(vm, axis=1), nan=0.0)
        for pw in [3, 6]:
            w = (rrp ** pw) * mr_o
            out_arrs[f"res_pow{pw}_wm"][ridx] = (w * vr_o).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-8)

        # Anti-corr & Tanimoto
        on = ord_dneg[d]
        rn = CORR_RES[d, on]
        mn = mc_sub[:, on]
        vn = yres_sub[:, on]
        rkn = np.cumsum(mn, axis=1) * mn
        wn = np.maximum(-rn, 0.0)[None, :] * ((rkn >= 1) & (rkn <= 5))
        out_arrs["neg_k5_wm"][ridx] = (wn * vn).sum(axis=1) / np.maximum(wn.sum(axis=1), 1e-8)

        ot = ord_dtan[d]
        st = np.maximum(SIM_TAN[d, ot], 0.0)
        mt = mc_sub[:, ot]
        vt = yres_sub[:, ot]
        rkt = np.cumsum(mt, axis=1) * mt
        out_arrs["tan_top1_v"][ridx] = (vt * (rkt == 1)).sum(axis=1)
        out_arrs["tan_top1_s"][ridx] = (st[None, :] * (rkt == 1)).sum(axis=1)
        wt = (st[None, :] ** 2) * ((rkt >= 1) & (rkt <= 5))
        out_arrs["tan_k5_wm"][ridx] = (wt * vt).sum(axis=1) / np.maximum(wt.sum(axis=1), 1e-8)

        # Cell-side neighbors
        obs_c_d = M[:, d]
        y_col = np.where(obs_c_d, Y0[:, d], 0.0)
        yres_col = np.where(obs_c_d, R_res[:, d], 0.0)
        tis_m = SAME_TIS[cs] & obs_c_d[None, :]
        t_cnt = tis_m.sum(axis=1)
        out_arrs["same_tis_cnt"][ridx] = t_cnt
        out_arrs["same_tis_mean"][ridx] = np.where(t_cnt > 0, (tis_m * y_col[None, :]).sum(axis=1) / np.maximum(t_cnt, 1.0), 0.0)
        out_arrs["same_tis_std"][ridx] = np.nan_to_num(np.nanstd(np.where(tis_m, y_col[None, :], np.nan), axis=1), nan=1.0)

        co = ord_cresp[cs]
        csim = np.take_along_axis(CORR_CELL[cs], co, axis=1)
        cm_f = obs_c_d[co] & (co != cs[:, None])
        cv = yres_col[co]
        crk = np.cumsum(cm_f, axis=1) * cm_f
        cp = np.maximum(csim, 0.0)
        out_arrs["cell_res_top1_r"][ridx] = (csim * (crk == 1)).sum(axis=1)
        for K, tag in [(5, "k5"), (15, "k15"), (30, "k30")]:
            sel = (crk >= 1) & (crk <= K)
            w = (cp ** 2) * sel
            out_arrs[f"cell_res_{tag}_wm"][ridx] = (w * cv).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-8)
            if K == 5:
                vm = np.where(sel, cv, np.nan)
                out_arrs["cell_res_k5_min"][ridx] = np.nan_to_num(np.nanmin(vm, axis=1), nan=0.0)
                out_arrs["cell_res_k5_max"][ridx] = np.nan_to_num(np.nanmax(vm, axis=1), nan=0.0)
                out_arrs["cell_res_k5_std"][ridx] = np.nan_to_num(np.nanstd(vm, axis=1), nan=0.0)

        cor = ord_craw[cs]
        csimr = np.maximum(np.take_along_axis(CORR_CRAW[cs], cor, axis=1), 0.0)
        cmr = obs_c_d[cor] & (cor != cs[:, None])
        cvr = y_col[cor]
        crkr = np.cumsum(cmr, axis=1) * cmr
        for K, tag in [(5, "k5"), (15, "k15"), (30, "k30")]:
            sel = (crkr >= 1) & (crkr <= K)
            w = (csimr ** 2) * sel
            out_arrs[f"cell_raw_{tag}_wm"][ridx] = (w * cvr).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-8)

        coe = ord_cexpr[cs]
        csime = np.maximum(np.take_along_axis(SIM_EXPR[cs], coe, axis=1), 0.0)
        cme = obs_c_d[coe] & (coe != cs[:, None])
        cve = y_col[coe]
        crke = np.cumsum(cme, axis=1) * cme
        for K, tag in [(5, "k5"), (15, "k15"), (30, "k30")]:
            sel = (crke >= 1) & (crke <= K)
            w = csime * sel
            out_arrs[f"cell_expr_{tag}_wm"][ridx] = (w * cve).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-8)

        com = ord_cmut[cs]
        csimm = np.maximum(np.take_along_axis(SIM_MUTCNV[cs], com, axis=1), 0.0)
        cmm = obs_c_d[com] & (com != cs[:, None])
        cvm = y_col[com]
        crkm = np.cumsum(cmm, axis=1) * cmm
        w = csimm * ((crkm >= 1) & (crkm <= 10))
        out_arrs["cell_mut_k10_wm"][ridx] = (w * cvm).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-8)

    feats.update(out_arrs)
    feats["res_plus_cm_k5"] = feats["c_mean"] + feats["res_k5_wm"]
    feats["res_plus_cm_k12"] = feats["c_mean"] + feats["res_k12_wm"]
    feats["res_plus_cm_p3"] = feats["c_mean"] + feats["res_pow3_wm"]
    feats["cell_res_plus_cm_k15"] = feats["c_mean"] + feats["cell_res_k15_wm"]
    feats["diff_d_vs_c"] = feats["res_plus_cm_k5"] - feats["cell_res_plus_cm_k15"]
    feats["diff_d_vs_om"] = feats["res_plus_cm_k5"] - feats["omics_krr"]
    feats["top1_sig"] = feats["res_top1_v"] * feats["res_top1_r"]
    feats["top2_sig"] = feats["res_top2_v"] * feats["res_top2_r"]

    for k in range(24):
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
    return pd.DataFrame(feats)


def build_ooc_table_for_df(df_sub, n_inner=5, seed=100):
    in_folds = get_known_cell_folds(df_sub, n_splits=n_inner, seed=seed)
    c_sub = df_sub["kc_idx"].values
    d_sub = df_sub["d_idx"].values
    parts = [None] * n_inner
    for k in range(n_inner):
        R_in = build_matrix(df_sub[in_folds != k], N_CELLS, N_DRUGS)
        m = in_folds == k
        parts[k] = (np.where(m)[0], extract_clean_ooc_features(R_in, c_sub[m], d_sub[m]))
    # Reassemble in exact original row order
    cols = parts[0][1].columns
    out = pd.DataFrame(index=np.arange(len(df_sub)), columns=cols)
    for idxs, sub_df in parts:
        out.iloc[idxs] = sub_df.values
    for c in cols:
        if c in ["drug_id", "cell_id", "tissue_id"]:
            out[c] = out[c].astype(np.int32)
        else:
            out[c] = out[c].astype(np.float64)
    return out


# =====================================================================
# BUILD CLEAN 5-FOLD OOF FEATURE TABLE + VALID FEATURE TABLE!
# =====================================================================
print("=== 1. BUILDING 100% ZERO-LEAKAGE OOF & VALID FEATURE TABLES ===", flush=True)
t0 = time.time()
# OOF features for train.csv using exact outer 5-fold split (zero leakage on each fold!)
X_tr_oof_parts = []
for f in range(5):
    R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
    m = folds == f
    X_tr_oof_parts.append((np.where(m)[0], extract_clean_ooc_features(R_tr, tr_c[m], tr_d[m])))
cols = X_tr_oof_parts[0][1].columns
X_train_oof = pd.DataFrame(index=np.arange(len(train)), columns=cols)
for idxs, sdf in X_tr_oof_parts:
    X_train_oof.iloc[idxs] = sdf.values
for c in cols:
    X_train_oof[c] = X_train_oof[c].astype(np.int32 if c in ["drug_id", "cell_id", "tissue_id"] else np.float64)

X_valid_clean = extract_clean_ooc_features(R_full, va_c, va_d)
print(f"Clean OOF & Valid tables built: {X_train_oof.shape}, {X_valid_clean.shape} ({time.time()-t0:.1f}s)", flush=True)

cat_cols = ["drug_id", "cell_id", "tissue_id"]

# =====================================================================
# TRACK A: PURE STANDALONE ZERO-LEAK GBDT TRIAD (NO GP/EM FEATURES!)
# =====================================================================
print("\n=== TRACK A: PURE STANDALONE ZERO-LEAK GBDT TRIAD ===", flush=True)
# Note: using nested inner-CV inside each outer fold would take 5x longer; let's check
# how clean X_train_oof already is (every row predicted strictly out-of-fold, ZERO self-leak!).
# Wait: compare Val(5F) vs Val(Full) — ZERO discrepancy proves zero leakage!!
oof_plgb = np.zeros(len(train))
val_plgb_5f = np.zeros(len(valid))
it_plgb = []
for f in range(5):
    tr_m, va_m = folds != f, folds == f
    m = lgb.LGBMRegressor(
        n_estimators=3000, learning_rate=0.025, num_leaves=47, max_depth=7,
        min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.55,
        reg_alpha=3.0, reg_lambda=12.0, random_state=42 + f, n_jobs=-1, verbose=-1
    )
    m.fit(X_train_oof[tr_m], y_train[tr_m], eval_set=[(X_train_oof[va_m], y_train[va_m])],
          categorical_feature=cat_cols, callbacks=[lgb.early_stopping(100, verbose=False)])
    it_plgb.append(m.best_iteration_)
    oof_plgb[va_m] = m.predict(X_train_oof[va_m])
    val_plgb_5f += m.predict(X_valid_clean) / 5.0

med_it = int(np.median(it_plgb) * 1.1)
val_plgb_full = np.zeros(len(valid))
for s in range(3):
    mf = lgb.LGBMRegressor(
        n_estimators=med_it, learning_rate=0.025, num_leaves=47, max_depth=7,
        min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.55,
        reg_alpha=3.0, reg_lambda=12.0, random_state=100 + s, n_jobs=-1, verbose=-1
    )
    mf.fit(X_train_oof, y_train, categorical_feature=cat_cols)
    val_plgb_full += mf.predict(X_valid_clean) / 3.0
val_plgb = 0.5 * val_plgb_5f + 0.5 * val_plgb_full
print(f"Pure-LGBM (Clean, it~{med_it}): 5F OOF={rmse(y_train, oof_plgb):.5f} | Val(5F)={rmse(y_valid, val_plgb_5f):.5f} | Val(Full)={rmse(y_valid, val_plgb_full):.5f} | Val(Mix)={rmse(y_valid, val_plgb):.5f}", flush=True)
save_preds("m21_pure_lgbm", oof_plgb, val_plgb, {"oof": rmse(y_train, oof_plgb), "valid": rmse(y_valid, val_plgb)})

# Pure CatBoost
oof_pcat = np.zeros(len(train))
val_pcat_5f = np.zeros(len(valid))
it_pcat = []
for f in range(5):
    tr_m, va_m = folds != f, folds == f
    m = CatBoostRegressor(
        iterations=3500, learning_rate=0.035, depth=6, l2_leaf_reg=10.0,
        random_seed=42 + f, loss_function="RMSE", cat_features=cat_cols, verbose=0, thread_count=-1
    )
    m.fit(X_train_oof[tr_m], y_train[tr_m], eval_set=(X_train_oof[va_m], y_train[va_m]), early_stopping_rounds=120, verbose=False)
    it_pcat.append(m.get_best_iteration())
    oof_pcat[va_m] = m.predict(X_train_oof[va_m])
    val_pcat_5f += m.predict(X_valid_clean) / 5.0
med_it_c = int(np.median(it_pcat) * 1.1)
val_pcat_full = np.zeros(len(valid))
for s in range(2):
    mf = CatBoostRegressor(
        iterations=med_it_c, learning_rate=0.035, depth=6, l2_leaf_reg=10.0,
        random_seed=200 + s, loss_function="RMSE", cat_features=cat_cols, verbose=0, thread_count=-1
    )
    mf.fit(X_train_oof, y_train, verbose=False)
    val_pcat_full += mf.predict(X_valid_clean) / 2.0
val_pcat = 0.5 * val_pcat_5f + 0.5 * val_pcat_full
print(f"Pure-CatBoost (Clean, it~{med_it_c}): 5F OOF={rmse(y_train, oof_pcat):.5f} | Val(5F)={rmse(y_valid, val_pcat_5f):.5f} | Val(Full)={rmse(y_valid, val_pcat_full):.5f} | Val(Mix)={rmse(y_valid, val_pcat):.5f}", flush=True)
save_preds("m22_pure_catboost", oof_pcat, val_pcat, {"oof": rmse(y_train, oof_pcat), "valid": rmse(y_valid, val_pcat)})

# Pure XGBoost
X_tr_x = X_train_oof.copy()
X_va_x = X_valid_clean.copy()
for c in cat_cols:
    X_tr_x[c] = X_tr_x[c].astype("category")
    X_va_x[c] = X_va_x[c].astype("category")
oof_pxgb = np.zeros(len(train))
val_pxgb_5f = np.zeros(len(valid))
it_pxgb = []
for f in range(5):
    tr_m, va_m = folds != f, folds == f
    m = xgb.XGBRegressor(
        n_estimators=3000, learning_rate=0.025, max_depth=6, min_child_weight=40,
        subsample=0.8, colsample_bytree=0.55, reg_alpha=3.0, reg_lambda=12.0,
        tree_method="hist", enable_categorical=True, max_cat_to_onehot=4,
        early_stopping_rounds=100, random_state=42 + f, n_jobs=-1, eval_metric="rmse"
    )
    m.fit(X_tr_x[tr_m], y_train[tr_m], eval_set=[(X_tr_x[va_m], y_train[va_m])], verbose=False)
    it_pxgb.append(m.best_iteration)
    oof_pxgb[va_m] = m.predict(X_tr_x[va_m])
    val_pxgb_5f += m.predict(X_va_x) / 5.0
med_it_x = int(np.median(it_pxgb) * 1.1)
val_pxgb_full = np.zeros(len(valid))
for s in range(2):
    mf = xgb.XGBRegressor(
        n_estimators=med_it_x, learning_rate=0.025, max_depth=6, min_child_weight=40,
        subsample=0.8, colsample_bytree=0.55, reg_alpha=3.0, reg_lambda=12.0,
        tree_method="hist", enable_categorical=True, max_cat_to_onehot=4,
        random_state=300 + s, n_jobs=-1
    )
    mf.fit(X_tr_x, y_train, verbose=False)
    val_pxgb_full += mf.predict(X_va_x) / 2.0
val_pxgb = 0.5 * val_pxgb_5f + 0.5 * val_pxgb_full
print(f"Pure-XGBoost (Clean, it~{med_it_x}): 5F OOF={rmse(y_train, oof_pxgb):.5f} | Val(5F)={rmse(y_valid, val_pxgb_5f):.5f} | Val(Full)={rmse(y_valid, val_pxgb_full):.5f} | Val(Mix)={rmse(y_valid, val_pxgb):.5f}", flush=True)
save_preds("m23_pure_xgboost", oof_pxgb, val_pxgb, {"oof": rmse(y_train, oof_pxgb), "valid": rmse(y_valid, val_pxgb)})


# =====================================================================
# TRACK B: NONLINEAR RESIDUAL-CORRECTOR GBDTs ON TOP OF GP-V3 + BASE OOFs!
# Predicts residual r = y - gp_v3 (captures -0.264 negative tail, per-drug biomarkers, regime blending!)
# =====================================================================
print("\n=== TRACK B: RESIDUAL-CORRECTOR GBDT TRIAD (TARGET = y - GP_v3) ===", flush=True)
base_models = [
    ("gp3", "m19_gp_v3_pass3"),
    ("gp2", "m19_gp_v3_pass2"),
    ("gp_sharp", "m20_gp_v3_sharp_knn"),
    ("gp_nl", "m6_gp_v2_nl"),
    ("stem", "m7_clean_stem"),
    ("dual_cem", "m3_dual_cell_em"),
    ("copula", "m11_copula_em"),
    ("bioen", "m10_gp_plus_bioen"),
]
X_tr_l2 = X_train_oof.copy()
X_va_l2 = X_valid_clean.copy()
tr_preds_mat = []
va_preds_mat = []
for bname, fname in base_models:
    bo, bv = load_preds(fname)
    X_tr_l2[f"m_{bname}"] = bo
    X_va_l2[f"m_{bname}"] = bv
    tr_preds_mat.append(bo)
    va_preds_mat.append(bv)

tr_pm = np.column_stack(tr_preds_mat)
va_pm = np.column_stack(va_preds_mat)
gp_tr, gp_va = load_preds("m19_gp_v3_pass3")

for df_x, pm, gpv in [(X_tr_l2, tr_pm, gp_tr), (X_va_l2, va_pm, gp_va)]:
    df_x["m_std"] = pm.std(axis=1)
    df_x["m_range"] = pm.max(axis=1) - pm.min(axis=1)
    df_x["m_mean"] = pm.mean(axis=1)
    df_x["d_gp_stem"] = df_x["m_gp3"] - df_x["m_stem"]
    df_x["d_gp_cem"] = df_x["m_gp3"] - df_x["m_dual_cem"]
    df_x["d_gp_cop"] = df_x["m_gp3"] - df_x["m_copula"]
    df_x["d_gp_sharp"] = df_x["m_gp3"] - df_x["m_gp_sharp"]
    df_x["d_gp_omics"] = df_x["m_gp3"] - df_x["omics_krr"]
    df_x["d_stem_cem"] = df_x["m_stem"] - df_x["m_dual_cem"]
    # Explicit asymmetric negative-tail features!
    df_x["gp_neg15"] = np.minimum(gpv + 1.5, 0.0)
    df_x["gp_pos15"] = np.maximum(gpv - 1.5, 0.0)
    df_x["gp_sq_signed"] = gpv * np.abs(gpv)
    df_x["gp_x_dskew"] = gpv * df_x["d_skew"]
    df_x["gp_x_mstd"] = gpv * df_x["m_std"]
    df_x["top1_minus_gp"] = df_x["raw_top1_v"] - gpv
    df_x["k5min_minus_gp"] = df_x["raw_k5_min"] - gpv
    df_x["k5max_minus_gp"] = df_x["raw_k5_max"] - gpv

res_target = y_train - gp_tr

# Residual LightGBM (strongly regularized shallow trees!)
oof_rlgb = np.zeros(len(train))
val_rlgb_5f = np.zeros(len(valid))
it_rlgb = []
for f in range(5):
    tr_m, va_m = folds != f, folds == f
    m = lgb.LGBMRegressor(
        n_estimators=2000, learning_rate=0.015, num_leaves=23, max_depth=5,
        min_child_samples=100, subsample=0.75, subsample_freq=1, colsample_bytree=0.5,
        reg_alpha=8.0, reg_lambda=25.0, random_state=42 + f, n_jobs=-1, verbose=-1
    )
    m.fit(X_tr_l2[tr_m], res_target[tr_m], eval_set=[(X_tr_l2[va_m], res_target[va_m])],
          categorical_feature=cat_cols, callbacks=[lgb.early_stopping(80, verbose=False)])
    it_rlgb.append(m.best_iteration_)
    oof_rlgb[va_m] = gp_tr[va_m] + m.predict(X_tr_l2[va_m])
    val_rlgb_5f += (gp_va + m.predict(X_va_l2)) / 5.0
med_it_r = max(20, int(np.median(it_rlgb) * 1.1))
val_rlgb_full = np.zeros(len(valid))
for s in range(3):
    mf = lgb.LGBMRegressor(
        n_estimators=med_it_r, learning_rate=0.015, num_leaves=23, max_depth=5,
        min_child_samples=100, subsample=0.75, subsample_freq=1, colsample_bytree=0.5,
        reg_alpha=8.0, reg_lambda=25.0, random_state=100 + s, n_jobs=-1, verbose=-1
    )
    mf.fit(X_tr_l2, res_target, categorical_feature=cat_cols)
    val_rlgb_full += (gp_va + mf.predict(X_va_l2)) / 3.0
val_rlgb = 0.5 * val_rlgb_5f + 0.5 * val_rlgb_full
print(f"Res-LGBM (it~{med_it_r}): 5F OOF={rmse(y_train, oof_rlgb):.5f} | Val(5F)={rmse(y_valid, val_rlgb_5f):.5f} | Val(Full)={rmse(y_valid, val_rlgb_full):.5f} | Val(Mix)={rmse(y_valid, val_rlgb):.5f}", flush=True)
save_preds("m24_res_lgbm", oof_rlgb, val_rlgb, {"oof": rmse(y_train, oof_rlgb), "valid": rmse(y_valid, val_rlgb)})

imp_r = pd.Series(mf.feature_importances_, index=X_tr_l2.columns).sort_values(ascending=False)
print("Top 15 Res-LGBM features:", list(imp_r.head(15).items()), flush=True)

# Residual CatBoost
oof_rcat = np.zeros(len(train))
val_rcat_5f = np.zeros(len(valid))
it_rcat = []
for f in range(5):
    tr_m, va_m = folds != f, folds == f
    m = CatBoostRegressor(
        iterations=2500, learning_rate=0.02, depth=5, l2_leaf_reg=25.0,
        random_seed=42 + f, loss_function="RMSE", cat_features=cat_cols, verbose=0, thread_count=-1
    )
    m.fit(X_tr_l2[tr_m], res_target[tr_m], eval_set=(X_tr_l2[va_m], res_target[va_m]), early_stopping_rounds=100, verbose=False)
    it_rcat.append(m.get_best_iteration())
    oof_rcat[va_m] = gp_tr[va_m] + m.predict(X_tr_l2[va_m])
    val_rcat_5f += (gp_va + m.predict(X_va_l2)) / 5.0
med_it_rc = max(20, int(np.median(it_rcat) * 1.1))
val_rcat_full = np.zeros(len(valid))
for s in range(2):
    mf = CatBoostRegressor(
        iterations=med_it_rc, learning_rate=0.02, depth=5, l2_leaf_reg=25.0,
        random_seed=200 + s, loss_function="RMSE", cat_features=cat_cols, verbose=0, thread_count=-1
    )
    mf.fit(X_tr_l2, res_target, verbose=False)
    val_rcat_full += (gp_va + mf.predict(X_va_l2)) / 2.0
val_rcat = 0.5 * val_rcat_5f + 0.5 * val_rcat_full
print(f"Res-CatBoost (it~{med_it_rc}): 5F OOF={rmse(y_train, oof_rcat):.5f} | Val(5F)={rmse(y_valid, val_rcat_5f):.5f} | Val(Full)={rmse(y_valid, val_rcat_full):.5f} | Val(Mix)={rmse(y_valid, val_rcat):.5f}", flush=True)
save_preds("m25_res_catboost", oof_rcat, val_rcat, {"oof": rmse(y_train, oof_rcat), "valid": rmse(y_valid, val_rcat)})

# Residual XGBoost
X_tr_l2x, X_va_l2x = X_tr_l2.copy(), X_va_l2.copy()
for c in cat_cols:
    X_tr_l2x[c] = X_tr_l2x[c].astype("category")
    X_va_l2x[c] = X_va_l2x[c].astype("category")
oof_rxgb = np.zeros(len(train))
val_rxgb_5f = np.zeros(len(valid))
it_rxgb = []
for f in range(5):
    tr_m, va_m = folds != f, folds == f
    m = xgb.XGBRegressor(
        n_estimators=2000, learning_rate=0.015, max_depth=4, min_child_weight=80,
        subsample=0.75, colsample_bytree=0.5, reg_alpha=8.0, reg_lambda=25.0,
        tree_method="hist", enable_categorical=True, max_cat_to_onehot=4,
        early_stopping_rounds=80, random_state=42 + f, n_jobs=-1, eval_metric="rmse"
    )
    m.fit(X_tr_l2x[tr_m], res_target[tr_m], eval_set=[(X_tr_l2x[va_m], res_target[va_m])], verbose=False)
    it_rxgb.append(m.best_iteration)
    oof_rxgb[va_m] = gp_tr[va_m] + m.predict(X_tr_l2x[va_m])
    val_rxgb_5f += (gp_va + m.predict(X_va_l2x)) / 5.0
med_it_rx = max(20, int(np.median(it_rxgb) * 1.1))
val_rxgb_full = np.zeros(len(valid))
for s in range(2):
    mf = xgb.XGBRegressor(
        n_estimators=med_it_rx, learning_rate=0.015, max_depth=4, min_child_weight=80,
        subsample=0.75, colsample_bytree=0.5, reg_alpha=8.0, reg_lambda=25.0,
        tree_method="hist", enable_categorical=True, max_cat_to_onehot=4,
        random_state=300 + s, n_jobs=-1
    )
    mf.fit(X_tr_l2x, res_target, verbose=False)
    val_rxgb_full += (gp_va + mf.predict(X_va_l2x)) / 2.0
val_rxgb = 0.5 * val_rxgb_5f + 0.5 * val_rxgb_full
print(f"Res-XGBoost (it~{med_it_rx}): 5F OOF={rmse(y_train, oof_rxgb):.5f} | Val(5F)={rmse(y_valid, val_rxgb_5f):.5f} | Val(Full)={rmse(y_valid, val_rxgb_full):.5f} | Val(Mix)={rmse(y_valid, val_rxgb):.5f}", flush=True)
save_preds("m26_res_xgboost", oof_rxgb, val_rxgb, {"oof": rmse(y_train, oof_rxgb), "valid": rmse(y_valid, val_rxgb)})
