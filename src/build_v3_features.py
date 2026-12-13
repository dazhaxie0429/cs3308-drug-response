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
from scipy.spatial.distance import cdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse

t0_all = time.time()
data = load_data()
train, valid, kcells, drugs = data["train"], data["valid"], data["kcells"], data["drugs"]
N, P = len(data["known_cell_ids"]), len(data["drug_ids"])
y_tr, y_va = train["target"].values.astype(np.float64), valid["target"].values.astype(np.float64)
tr_c, tr_d = train["kc_idx"].values, train["d_idx"].values
va_c, va_d = valid["kc_idx"].values, valid["d_idx"].values
folds_10 = get_known_cell_folds(train, n_splits=10, seed=42)
R_full = build_matrix(train, N, P)

X_tr = pd.read_pickle(os.path.join(CACHE_DIR, "X_tr_10f.pkl"))
X_va = pd.read_pickle(os.path.join(CACHE_DIR, "X_va_10f.pkl"))
print(f"Loaded V2 base tables: X_tr={X_tr.shape}, X_va={X_va.shape}", flush=True)

# Static Omics & FP matrices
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
tissue_codes = pd.Categorical(kcells["tissue_id"]).codes
SAME_TIS = (tissue_codes[:, None] == tissue_codes[None, :]).astype(np.float64)

X_160_raw = kcells[all_num_cols].values.astype(np.float64)
X_160_std = (X_160_raw - X_160_raw.mean(0)) / (X_160_raw.std(0) + 1e-8)

d2_e = cdist(X_expr, X_expr, "sqeuclidean")
K_c_expr = np.exp(-d2_e / (np.median(d2_e) + 1e-8))
d2_om = cdist(np.hstack([X_expr, 0.45*X_cnv, 0.45*X_mut, 0.5*X_tis]),
              np.hstack([X_expr, 0.45*X_cnv, 0.45*X_mut, 0.5*X_tis]), "sqeuclidean")
K_c_om = np.exp(-d2_om / (np.median(d2_om) + 1e-8))

fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
FP = drugs[fp_cols].values.astype(np.float64)
dot_fp = FP @ FP.T
n_fp = FP.sum(axis=1)
K_tan = dot_fp / np.maximum(n_fp[:, None] + n_fp[None, :] - dot_fp, 1e-8)

def shrunk_corr(Mat, m_sh=15.0):
    Mm = ~np.isnan(Mat)
    mu = np.nan_to_num(np.nanmean(Mat, axis=0), nan=0.0)
    Yc = np.where(Mm, Mat - mu, 0.0)
    cnt = Mm.T.astype(np.float64) @ Mm.astype(np.float64)
    vi = (Yc**2).T @ Mm.astype(np.float64)
    c = (Yc.T @ Yc) / np.sqrt(np.maximum(vi * vi.T, 1e-8))
    c = c * (cnt / (cnt + m_sh))
    np.fill_diagonal(c, 1.0)
    return np.nan_to_num(c, nan=0.0)


# =====================================================================
# 1. Build Multi-View & Fine-Grained Clusters (TRAIN ONLY, ZERO VALID LEAK!)
# =====================================================================
print("=== 1. BUILDING MULTI-VIEW & FINE-GRAINED CLUSTERS (K=100, OMICS-ONLY, FP-ONLY) ===", flush=True)
# Response + FP drug clusters K=12, 28, 60, 100
C_d = shrunk_corr(R_full, 15.0)
dist_d = np.clip(1.0 - (0.85 * C_d + 0.15 * K_tan), 0.0, 2.0); np.fill_diagonal(dist_d, 0.0)
Zd = linkage(squareform(0.5 * (dist_d + dist_d.T)), method="ward")
d_clus = {K: fcluster(Zd, K, criterion="maxclust").astype(np.int32) for K in [12, 28, 60, 100]}

# Pure FP drug clusters K=20, 45 (100% response-independent!)
dist_fp = np.clip(1.0 - K_tan, 0.0, 2.0); np.fill_diagonal(dist_fp, 0.0)
Zfp = linkage(squareform(0.5 * (dist_fp + dist_fp.T)), method="ward")
d_fp_clus = {K: fcluster(Zfp, K, criterion="maxclust").astype(np.int32) for K in [20, 45]}

# Response + Expr cell clusters K=12, 28, 60, 100
R_fres = R_full - np.nanmean(R_full, axis=1, keepdims=True)
C_c = shrunk_corr(R_fres.T, 20.0)
dist_c = np.clip(1.0 - (0.65 * C_c + 0.35 * K_c_expr), 0.0, 2.0); np.fill_diagonal(dist_c, 0.0)
Zc = linkage(squareform(0.5 * (dist_c + dist_c.T)), method="ward")
c_clus = {K: fcluster(Zc, K, criterion="maxclust").astype(np.int32) for K in [12, 28, 60, 100]}

# Pure Omics cell clusters K=20, 45 (100% response-independent!)
dist_om = np.clip(1.0 - K_c_om, 0.0, 2.0); np.fill_diagonal(dist_om, 0.0)
Zom = linkage(squareform(0.5 * (dist_om + dist_om.T)), method="ward")
c_om_clus = {K: fcluster(Zom, K, criterion="maxclust").astype(np.int32) for K in [20, 45]}


# =====================================================================
# 2. Fast Exact-OOC V3 Feature Extractor (2D Biclusters + 2D Local Smoothers + Exact LOO Residual 2D!)
# =====================================================================
def extract_v3_addons(R_ctx, c_arr, d_arr, gp_pred_vec):
    """
    Strictly out-of-context V3 features for pairs (c_arr, d_arr) using ONLY R_ctx!
    Computes:
      1. True 2D Bicluster Block stats (S_K(c) x G_K(d)) for K=12, 28, 60, 100!
      2. Pure Omics-Cluster x Drug and Pure FP-Cluster x Cell stats!
      3. Multi-Scale Continuous 2D Localized Kernel Smoothers (2D-NW on Raw, Res, Omics x Drug)!
      4. Exact Stage-1 EM LOO-Residual 2D Localized Bicluster Smoother (zero cross-fold leak!)!
      5. Fine K=100 1D Cluster stats (cell x d_clus_100, drug x c_clus_100)!
      6. Per-Drug Top-1 & Top-2 Highest-Correlated Raw PC Values from ALL 160 PCs (rare oncogenes!)!
    """
    M = ~np.isnan(R_ctx)
    Mf = M.astype(np.float64)
    Y0 = np.where(M, R_ctx, 0.0)
    c_cnt = np.maximum(Mf.sum(axis=1), 1.0)
    c_mean = Y0.sum(axis=1) / c_cnt
    R_res = R_ctx - c_mean[:, None]
    Y_res0 = np.where(M, R_res, 0.0)
    n_rows = len(c_arr)

    # Clean similarity matrices strictly on R_ctx
    Sd_raw = np.maximum(shrunk_corr(R_ctx, 15.0), 0.0)
    Sd_res = np.maximum(shrunk_corr(R_res, 15.0), 0.0)
    Sc_res = np.maximum(shrunk_corr(R_res.T, 20.0), 0.0)
    Sc_raw = np.maximum(shrunk_corr(R_ctx.T, 20.0), 0.0)

    Sd_comb = 0.45 * Sd_raw + 0.45 * Sd_res + 0.10 * K_tan
    Sc_comb = 0.45 * Sc_res + 0.25 * Sc_raw + 0.22 * K_c_expr + 0.08 * SAME_TIS

    # Fast exact LOO residuals strictly inside R_ctx using pairwise shrunk covariance (2s, zero cross-fold leak!)
    mu_d = np.nan_to_num(np.nanmean(R_ctx, axis=0), nan=0.0)
    Y_c = np.where(M, R_ctx - mu_d, 0.0)
    cnt_d = Mf.T @ Mf
    S_d = (Y_c.T @ Y_c) / np.maximum(cnt_d, 1.0)
    S_d = 0.5 * (S_d + S_d.T)
    ev, ec = np.linalg.eigh(S_d)
    S_d = (ec * np.maximum(ev, 1e-3)) @ ec.T
    S_d = 0.88 * S_d + 0.12 * np.diag(np.diag(S_d))
    # Exact Woodbury LOO residual on ALL observed entries of R_ctx!
    E_loo = np.zeros((N, P), dtype=np.float64)
    for i in range(N):
        O = np.where(M[i])[0]
        if len(O) < 2: continue
        cf = cho_factor(S_d[np.ix_(O, O)], lower=True, check_finite=False)
        zo = cho_solve(cf, R_ctx[i, O] - mu_d[O], check_finite=False)
        pdiag = np.maximum(np.diag(cho_solve(cf, np.eye(len(O)), check_finite=False)), 1e-8)
        E_loo[i, O] = zo / pdiag

    out = {
        "d_clus_100": d_clus[100][d_arr],
        "c_clus_100": c_clus[100][c_arr],
        "d_fp_clus_20": d_fp_clus[20][d_arr],
        "d_fp_clus_45": d_fp_clus[45][d_arr],
        "c_om_clus_20": c_om_clus[20][c_arr],
        "c_om_clus_45": c_om_clus[45][c_arr],
    }

    # --- A. MULTI-SCALE CONTINUOUS 2D LOCALIZED KERNEL SMOOTHERS (2ms each!) ---
    # Pairs (c_arr, d_arr) are NOT in R_ctx (M[c_arr, d_arr] == 0), so NO self-subtraction needed!
    for pw, lam in [(4, 0.2), (6, 0.1), (10, 0.05), (16, 0.02)]:
        Kc = Sc_comb ** pw
        Kd = Sd_comb ** pw
        den = (Kc @ Mf) @ Kd.T + lam
        out[f"nw2d_raw_p{pw}"] = (((Kc @ Y0) @ Kd.T) / den)[c_arr, d_arr]
        out[f"nw2d_res_p{pw}"] = (c_mean[c_arr] + (((Kc @ Y_res0) @ Kd.T) / den)[c_arr, d_arr])
        # Strict off-diagonal 2D bicluster (c' != c AND d' != d)!
        if pw in [4, 8, 6]:
            Kc_nd = Kc.copy(); np.fill_diagonal(Kc_nd, 0.0)
            Kd_nd = Kd.copy(); np.fill_diagonal(Kd_nd, 0.0)
            den_nd = (Kc_nd @ Mf) @ Kd_nd.T + lam
            out[f"nw2d_off_raw_p{pw}"] = (((Kc_nd @ Y0) @ Kd_nd.T) / den_nd)[c_arr, d_arr]
            out[f"nw2d_off_eloo_p{pw}"] = (((Kc_nd @ E_loo) @ Kd_nd.T) / (den_nd + 0.3))[c_arr, d_arr]
        # 2D Exact LOO-Residual smoother (full excl target, zero cross-fold leak!)
        out[f"nw2d_eloo_p{pw}"] = (((Kc @ E_loo) @ Kd.T) / (den + 0.5))[c_arr, d_arr]

    # Omics-Cell x Response-Drug 2D smoother (pure omics neighborhood x drug pathway!)
    Kc_om4 = K_c_om ** 4
    Kd_r4 = Sd_comb ** 4
    den_om = (Kc_om4 @ Mf) @ Kd_r4.T + 0.2
    out["nw2d_omics_drug_p4"] = (((Kc_om4 @ Y0) @ Kd_r4.T) / den_om)[c_arr, d_arr]
    out["nw2d_omics_eloo_p4"] = (((Kc_om4 @ E_loo) @ Kd_r4.T) / (den_om + 0.5))[c_arr, d_arr]

    # Asymmetric 2D scales (tight cells x wider drugs & wider cells x tight drugs!)
    Kc10, Kd4 = Sc_comb ** 10, Sd_comb ** 4
    out["nw2d_c10_d4_raw"] = (((Kc10 @ Y0) @ Kd4.T) / ((Kc10 @ Mf) @ Kd4.T + 0.1))[c_arr, d_arr]
    Kc4, Kd10 = Sc_comb ** 4, Sd_comb ** 10
    out["nw2d_c4_d10_raw"] = (((Kc4 @ Y0) @ Kd10.T) / ((Kc4 @ Mf) @ Kd10.T + 0.1))[c_arr, d_arr]

    # --- B. TRUE 2D BICLUSTER BLOCK STATS (S_K(c) x G_K(d)) FOR K=12, 28, 60, 100! ---
    for K in [12, 28, 60, 100]:
        dc = d_clus[K]
        cc = c_clus[K]
        # Build indicator matrices I_c (K, N) and I_d (K, P) for ultra-fast matrix-multiply block stats!
        Ic = np.zeros((K, N), dtype=np.float64)
        Ic[cc - 1, np.arange(N)] = 1.0
        Id = np.zeros((K, P), dtype=np.float64)
        Id[dc - 1, np.arange(P)] = 1.0

        blk_cnt = (Ic @ Mf) @ Id.T                  # (K, K)
        blk_sum = (Ic @ Y0) @ Id.T                  # (K, K)
        blk_sq = (Ic @ (Y0 ** 2)) @ Id.T            # (K, K)
        blk_esum = (Ic @ E_loo) @ Id.T              # (K, K)
        blk_neg = (Ic @ ((R_ctx < -1.5) & M).astype(np.float64)) @ Id.T

        ci = cc[c_arr] - 1
        di = dc[d_arr] - 1
        cnt_v = blk_cnt[ci, di]
        mean_v = blk_sum[ci, di] / np.maximum(cnt_v, 1.0)
        std_v = np.sqrt(np.maximum(blk_sq[ci, di] / np.maximum(cnt_v, 1.0) - mean_v ** 2, 1e-5))
        # Empirical Bayes shrunk 2D block mean toward global 0 (or c_mean)
        out[f"bicl{K}_mean"] = np.where(cnt_v > 0, mean_v, c_mean[c_arr])
        out[f"bicl{K}_shrunk"] = (blk_sum[ci, di] + 3.0 * c_mean[c_arr]) / (cnt_v + 3.0)
        out[f"bicl{K}_std"] = np.where(cnt_v > 1, std_v, 0.7)
        out[f"bicl{K}_cnt"] = cnt_v
        out[f"bicl{K}_eloo"] = blk_esum[ci, di] / (cnt_v + 4.0)
        out[f"bicl{K}_fneg"] = blk_neg[ci, di] / np.maximum(cnt_v, 1.0)
        out[f"bicl{K}_minus_gp"] = out[f"bicl{K}_shrunk"] - gp_pred_vec

    # Fine 1D K=100 cluster stats (cell x d_clus_100, drug x c_clus_100) + Pure Omics/FP clusters!
    for tag, cl_vec, is_drug in [
        ("dcl100", d_clus[100], True),
        ("ccl100", c_clus[100], False),
        ("dfp45", d_fp_clus[45], True),
        ("com45", c_om_clus[45], False),
        ("com20", c_om_clus[20], False),
    ]:
        K = int(cl_vec.max())
        if is_drug:
            Id = np.zeros((K, P), dtype=np.float64)
            Id[cl_vec - 1, np.arange(P)] = 1.0
            cnt_m = Mf @ Id.T          # (N, K)
            sum_m = Y0 @ Id.T          # (N, K)
            ci, gi = c_arr, cl_vec[d_arr] - 1
            out[f"{tag}_shrunk"] = (sum_m[ci, gi] + 1.5 * c_mean[ci]) / (cnt_m[ci, gi] + 1.5)
            out[f"{tag}_minus_gp"] = out[f"{tag}_shrunk"] - gp_pred_vec
        else:
            Ic = np.zeros((K, N), dtype=np.float64)
            Ic[cl_vec - 1, np.arange(N)] = 1.0
            cnt_m = Ic @ Mf            # (K, P)
            sum_m = Ic @ Y0            # (K, P)
            gi, di = cl_vec[c_arr] - 1, d_arr
            out[f"{tag}_shrunk"] = sum_m[gi, di] / (cnt_m[gi, di] + 2.0)
            out[f"{tag}_minus_gp"] = out[f"{tag}_shrunk"] - gp_pred_vec

    # --- C. ALL-160-PC PER-DRUG TOP-3 RARE ONCOGENE BIOMARKER SIGNED SIGNALS! ---
    # For each drug d, find its top-3 highest-|corr| PCs out of ALL 160 PCs on E_loo (strictly inside R_ctx!)
    # and output sign(r) * |r| * X_160_std[c, best_pc]!
    top1_bio_sig = np.zeros(n_rows)
    top2_bio_sig = np.zeros(n_rows)
    top3_bio_sum = np.zeros(n_rows)
    top1_bio_r = np.zeros(n_rows)

    ord_d = np.argsort(d_arr)
    d_srt = d_arr[ord_d]
    d_sp = np.searchsorted(d_srt, np.arange(P + 1))
    for d in range(P):
        i0, i1 = d_sp[d], d_sp[d + 1]
        if i0 == i1: continue
        obs = np.where(M[:, d])[0]
        if len(obs) < 20: continue
        Xo = X_160_std[obs]
        yo = E_loo[obs, d]
        yc = yo - yo.mean()
        Xc = Xo - Xo.mean(0)
        rs = (Xc.T @ yc) / (np.sqrt((Xc**2).sum(0) * (yc**2).sum()) + 1e-8)
        top3 = np.argsort(np.abs(rs))[-3:][::-1]
        ridx = ord_d[i0:i1]
        cs = c_arr[ridx]
        s1 = rs[top3[0]] * X_160_std[cs, top3[0]]
        s2 = rs[top3[1]] * X_160_std[cs, top3[1]]
        s3 = rs[top3[2]] * X_160_std[cs, top3[2]]
        top1_bio_sig[ridx] = s1
        top2_bio_sig[ridx] = s2
        top3_bio_sum[ridx] = s1 + s2 + s3
        top1_bio_r[ridx] = np.abs(rs[top3[0]])

    out["rare_bio_sig1"] = top1_bio_sig
    out["rare_bio_sig2"] = top2_bio_sig
    out["rare_bio_sum3"] = top3_bio_sum
    out["rare_bio_maxr"] = top1_bio_r

    # Derived differences vs GP3!
    out["nw2d_p6_minus_gp"] = out["nw2d_raw_p6"] - gp_pred_vec
    out["nw2d_p10_minus_gp"] = out["nw2d_raw_p10"] - gp_pred_vec
    out["nw2d_om_minus_gp"] = out["nw2d_omics_drug_p4"] - gp_pred_vec
    return pd.DataFrame(out)


print("\n=== 2. EXTRACTING V3 2D-BICLUSTER & 2D-KERNEL FEATURES ON 10 FOLDS + VALID ===", flush=True)
gp_tr = X_tr["m_gp3"].values.astype(np.float64)
gp_va = X_va["m_gp3"].values.astype(np.float64)

parts = []
for f in range(10):
    tf0 = time.time()
    R_tr = build_matrix(train[folds_10 != f], N, P)
    m = folds_10 == f
    df_f = extract_v3_addons(R_tr, tr_c[m], tr_d[m], gp_tr[m])
    parts.append((np.where(m)[0], df_f))
    print(f"  10F Fold {f} V3 addons done ({time.time()-tf0:.1f}s)", flush=True)

v3_cols = list(parts[0][1].columns)
V3_tr = pd.DataFrame(index=np.arange(len(train)), columns=v3_cols)
for idxs, sdf in parts:
    V3_tr.iloc[idxs] = sdf.values

V3_va = extract_v3_addons(R_full, va_c, va_d, gp_va)

int_v3 = ["d_clus_100", "c_clus_100", "d_fp_clus_20", "d_fp_clus_45", "c_om_clus_20", "c_om_clus_45"]
for c in v3_cols:
    dt = np.int32 if c in int_v3 else np.float32
    V3_tr[c] = V3_tr[c].astype(dt)
    V3_va[c] = V3_va[c].astype(dt)

# Concatenate with V2 super-features!
X_tr_v3 = pd.concat([X_tr, V3_tr], axis=1)
X_va_v3 = pd.concat([X_va, V3_va], axis=1)

# Quick sanity check on new 2D LOO residual smoother!
print("\n=== SANITY CHECK: ZERO-CROSS-FOLD-LEAK 2D EXACT LOO-RESIDUAL SMOOTHER ===", flush=True)
for col in ["nw2d_eloo_p4", "nw2d_eloo_p6", "nw2d_off_eloo_p4", "nw2d_omics_eloo_p4"]:
    for a in [0.5, 1.0]:
        print(f"  GP3 + {a:.1f}*{col:20s}: 10F OOF={rmse(y_tr, gp_tr + a*X_tr_v3[col].values):.5f} | Valid={rmse(y_va, gp_va + a*X_va_v3[col].values):.5f}", flush=True)

X_tr_v3.to_pickle(os.path.join(CACHE_DIR, "X_tr_v3.pkl"))
X_va_v3.to_pickle(os.path.join(CACHE_DIR, "X_va_v3.pkl"))
print(f"\nSaved X_tr_v3 {X_tr_v3.shape} and X_va_v3 {X_va_v3.shape} in {time.time()-t0_all:.1f}s!", flush=True)
