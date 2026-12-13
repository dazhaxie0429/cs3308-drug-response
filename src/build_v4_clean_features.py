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
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse, save_preds

t0_all = time.time()
data = load_data()
train, valid, kcells, drugs = data["train"], data["valid"], data["kcells"], data["drugs"]
N, P = len(data["known_cell_ids"]), len(data["drug_ids"])
y_tr, y_va = train["target"].values.astype(np.float64), valid["target"].values.astype(np.float64)
tr_c, tr_d = train["kc_idx"].values, train["d_idx"].values
va_c, va_d = valid["kc_idx"].values, valid["d_idx"].values
folds_10 = get_known_cell_folds(train, n_splits=10, seed=42)
R_full = build_matrix(train, N, P)

X_tr_v2 = pd.read_pickle(os.path.join(CACHE_DIR, "X_tr_10f.pkl"))
X_va_v2 = pd.read_pickle(os.path.join(CACHE_DIR, "X_va_10f.pkl"))
X_tr_v3 = pd.read_pickle(os.path.join(CACHE_DIR, "X_tr_v3.pkl"))
X_va_v3 = pd.read_pickle(os.path.join(CACHE_DIR, "X_va_v3.pkl"))

# Start from our ABLATION-PROVEN ULTRA-CLEAN `H7 + tissue_id` feature set (ZERO cell_id, ZERO clusters, ZERO u_svd, ZERO raw omics PCs, ZERO same_tis!)
v2_noclus = [c for c in X_tr_v2.columns if c not in ["cell_id", "dclus28_x_cell", "drug_x_tis", "drug_x_cclus28"]
             and ("clus" not in c and "dcl" not in c and "ccl" not in c)]
v3_new = [c for c in X_tr_v3.columns if c not in X_tr_v2.columns]
grp_nw2d = [c for c in v3_new if c.startswith("nw2d_")]
grp_bio  = [c for c in v3_new if c.startswith("rare_bio")]
H_base = v2_noclus + grp_nw2d + grp_bio

drop_noisy = [c for c in H_base if (
    c.startswith("same_tis") or c.startswith("u_svd_") or
    c.startswith("expr_") or c.startswith("cnv_") or c.startswith("mut_")
)]
clean_base_cols = [c for c in H_base if c not in drop_noisy]
print(f"Ultra-clean base H7+tissue_id cols: {len(clean_base_cols)}", flush=True)

# Static Omics kernel for Cell-Side Exact Schur Kriging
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
    0.25 * lin_k(X_expr) + 0.30 * rbf_k(X_expr, 1.0) + 0.15 * lap_k(X_expr, 1.0)
    + 0.08 * rbf_k(X_cnv, 1.0) + 0.08 * rbf_k(X_mut, 1.0) + 0.14 * (X_tis @ X_tis.T)
)
K_cell_omics = 0.5 * (K_cell_omics + K_cell_omics.T)


def clean_cov_power(Sigma, cp=1.25):
    d_std = np.sqrt(np.maximum(np.diag(Sigma), 1e-8))
    C = Sigma / (d_std[:, None] * d_std[None, :])
    C = np.sign(C) * (np.abs(C) ** cp)
    np.fill_diagonal(C, 1.0)
    ev, ec = np.linalg.eigh(C)
    C = (ec * np.maximum(ev, 1e-4)) @ ec.T
    S = C * (d_std[:, None] * d_std[None, :])
    return 0.5 * (S + S.T)


def weighted_median_rows(vals, weights):
    order = np.argsort(vals, axis=1)
    vs = np.take_along_axis(vals, order, axis=1)
    ws = np.take_along_axis(weights, order, axis=1)
    cdf = np.cumsum(ws, axis=1) / np.maximum(ws.sum(axis=1, keepdims=True), 1e-12)
    idx = np.argmax(cdf >= 0.5, axis=1)
    return vs[np.arange(len(vals)), idx]


def extract_v4_addons(R_ctx, c_arr, d_arr, gp_pred_vec):
    """
    Strictly out-of-context V4 additions:
      1. Symmetric CELL-SIDE Exact Schur Kriging Weight Decomposition (491 x 491 cell cov + omics!):
         top1..3 weights/vals/contribs, weighted median top-7, Winsorized pred, Herfindahl, exact cond_std!
      2. Diverse Pure Low-Rank Soft-Impute (lam=5.5) & Closed-Form EASE-Ridge & Heavy-Tail StEM (nu=8)!
      3. Asymmetric Drug-Side Corr-Power extremes (cp=1.00 raw twin vs cp=1.65 denoised)!
    """
    M = ~np.isnan(R_ctx)
    Y0 = np.where(M, R_ctx, 0.0)
    n_rows = len(c_arr)

    # --- 1. Fast Dual Cell Covariance (491 x 491) + Exact Cell-Side Schur Decomposition! ---
    Z = R_ctx.T  # (P=232, N=491)
    Mz = M.T
    mu_c = np.nan_to_num(np.nanmean(Z, axis=0), nan=0.0)
    Z0 = np.where(Mz, Z - mu_c, 0.0)
    cnt_c = Mz.T.astype(np.float64) @ Mz.astype(np.float64)
    Sc = (Z0.T @ Z0) / np.maximum(cnt_c, 1.0)
    Sc = 0.5 * (Sc + Sc.T)
    ev, ec = np.linalg.eigh(Sc)
    Sc = (ec * np.maximum(ev, 1e-3)) @ ec.T
    d_std = np.sqrt(np.maximum(np.diag(Sc), 1e-6))
    Kom_sc = K_cell_omics * (d_std[:, None] * d_std[None, :])
    Sc = 0.55 * Sc + 0.20 * np.diag(np.diag(Sc)) + 0.25 * Kom_sc
    # 4 fast EM iterations on cell side for sharp cell covariance!
    for _ in range(4):
        Zt = np.where(Mz, Z, 0.0)
        Cacc = np.zeros((N, N))
        for d in range(P):
            O, U = np.where(Mz[d])[0], np.where(~Mz[d])[0]
            if len(U) == 0: continue
            cf = cho_factor(Sc[np.ix_(O, O)], lower=True, check_finite=False)
            Suo = Sc[np.ix_(U, O)]
            W = cho_solve(cf, Suo.T, check_finite=False)
            Zt[d, U] = mu_c[U] + W.T @ (Z[d, O] - mu_c[O])
            Cacc[np.ix_(U, U)] += Sc[np.ix_(U, U)] - Suo @ W
        mu_c = Zt.mean(axis=0)
        Zc = Zt - mu_c
        Sn = 0.5 * (((Zc.T @ Zc + Cacc) / P) + ((Zc.T @ Zc + Cacc) / P).T)
        d_std = np.sqrt(np.maximum(np.diag(Sn), 1e-6))
        Kom_sc = K_cell_omics * (d_std[:, None] * d_std[None, :])
        Sc = 0.55 * Sn + 0.20 * np.diag(np.diag(Sn)) + 0.25 * Kom_sc
    Sc_p = clean_cov_power(Sc, cp=1.25)

    # Extract Exact Cell-Side Schur Kriging Weight Decompositions per drug d!
    ckrig = {k: np.zeros(n_rows, dtype=np.float64) for k in [
        "ckrig_top1_w", "ckrig_top2_w", "ckrig_top1_val", "ckrig_top2_val",
        "ckrig_top1_c", "ckrig_top2_c", "ckrig_max_pos_c", "ckrig_min_neg_c",
        "ckrig_sum_pos_c", "ckrig_sum_neg_c", "ckrig_herf", "ckrig_top12_diff",
        "ckrig_wmed7", "ckrig_winsor_pred", "ckrig_cond_std", "ckrig_pred",
    ]}
    ord_d = np.argsort(d_arr)
    d_srt = d_arr[ord_d]
    d_sp = np.searchsorted(d_srt, np.arange(P + 1))

    for d in range(P):
        p0, p1 = d_sp[d], d_sp[d + 1]
        if p0 == p1: continue
        ridx = ord_d[p0:p1]
        cs_q = c_arr[ridx]
        O = np.where(Mz[d])[0]
        if len(O) < 2: continue
        cf = cho_factor(Sc_p[np.ix_(O, O)], lower=True, check_finite=False)
        yo_vals = Z[d, O]
        diff_o = yo_vals - mu_c[O]
        yo_win = np.clip(diff_o, -2.2, 2.2)

        S_qo = Sc_p[np.ix_(cs_q, O)]  # (nq, |O|)
        Wq = cho_solve(cf, S_qo.T, check_finite=False).T  # (nq, |O|)
        contribs = Wq * diff_o[None, :]

        ckrig["ckrig_pred"][ridx] = mu_c[cs_q] + (Wq @ diff_o)
        ckrig["ckrig_winsor_pred"][ridx] = mu_c[cs_q] + (Wq @ yo_win)
        ckrig["ckrig_cond_std"][ridx] = np.sqrt(np.maximum(np.diag(Sc_p)[cs_q] - np.sum(S_qo * Wq, axis=1), 1e-5))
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

    # --- 2. Pure Low-Rank Soft-Impute (lam=5.5, global low-rank view!) ---
    X_si = Y0.copy()
    for _ in range(45):
        U, s, Vt = np.linalg.svd(X_si, full_matrices=False)
        X_lr = (U * np.maximum(s - 5.5, 0.0)) @ Vt
        X_si = np.where(M, Y0, X_lr)
    U, s, Vt = np.linalg.svd(X_si, full_matrices=False)
    P_si = (U * np.maximum(s - 5.5, 0.0)) @ Vt

    # --- 3. Closed-Form EASE Autoencoder (on cell-centered observed matrix!) ---
    c_m = np.nan_to_num(np.nanmean(R_ctx, axis=1, keepdims=True), nan=0.0)
    Xr = np.where(M, R_ctx - c_m, 0.0)
    G = Xr.T @ Xr + 22.0 * np.eye(P)
    P_inv = np.linalg.inv(G)
    B = -P_inv / np.diag(P_inv)[None, :]
    np.fill_diagonal(B, 0.0)
    # Rescale by fraction of observed drugs per cell
    obs_frac = np.maximum(M.sum(axis=1, keepdims=True) / float(P), 0.1)
    P_ease = c_m + (Xr @ B) / (obs_frac ** 0.5)

    # --- 4. Heavy-Tail Student-t EM (nu=8) + Sharp-Power Drug EM (cp=1.65) ---
    mu_d = np.nan_to_num(np.nanmean(R_ctx, axis=0), nan=0.0)
    Yd0 = np.where(M, R_ctx - mu_d, 0.0)
    cnt_d = M.T.astype(float) @ M.astype(float)
    Sd = (Yd0.T @ Yd0) / np.maximum(cnt_d, 1.0)
    Sd = 0.5 * (Sd + Sd.T)
    ev, ec = np.linalg.eigh(Sd)
    Sd = (ec * np.maximum(ev, 1e-3)) @ ec.T
    Sd = 0.90 * Sd + 0.10 * np.diag(np.diag(Sd))
    for _ in range(10):
        Yt = np.where(M, R_ctx, 0.0)
        Ca = np.zeros((P, P))
        taus = np.ones(N)
        for i in range(N):
            O, U = np.where(M[i])[0], np.where(~M[i])[0]
            if len(O) == 0: continue
            cf = cho_factor(Sd[np.ix_(O, O)], lower=True, check_finite=False)
            do = R_ctx[i, O] - mu_d[O]
            so = cho_solve(cf, do, check_finite=False)
            taus[i] = (8.0 + len(O)) / (8.0 + float(do @ so))
            if len(U) > 0:
                Suo = Sd[np.ix_(U, O)]
                W = cho_solve(cf, Suo.T, check_finite=False)
                Yt[i, U] = mu_d[U] + Suo @ so
                Ca[np.ix_(U, U)] += Sd[np.ix_(U, U)] - Suo @ W
        mu_d = (taus[:, None] * Yt).sum(axis=0) / taus.sum()
        Yc = Yt - mu_d
        Sn = 0.5 * (((taus[:, None] * Yc).T @ Yc + Ca) / N + (((taus[:, None] * Yc).T @ Yc + Ca) / N).T)
        Sd = 0.90 * Sn + 0.10 * np.diag(np.diag(Sn))
    Sd165 = clean_cov_power(Sd, cp=1.65)
    P_st8 = R_ctx.copy()
    for i in range(N):
        O, U = np.where(M[i])[0], np.where(~M[i])[0]
        if len(U) == 0: continue
        cf = cho_factor(Sd165[np.ix_(O, O)], lower=True, check_finite=False)
        P_st8[i, U] = mu_d[U] + Sd165[np.ix_(U, O)] @ cho_solve(cf, R_ctx[i, O] - mu_d[O], check_finite=False)

    out = dict(ckrig)
    out["m_soft_impute"] = P_si[c_arr, d_arr]
    out["m_ease"] = P_ease[c_arr, d_arr]
    out["m_stem_nu8_cp165"] = P_st8[c_arr, d_arr]
    # Clean derived interactions!
    out["d_ckrig_wmed"] = out["ckrig_wmed7"] - gp_pred_vec
    out["d_ckrig_winsor"] = out["ckrig_pred"] - out["ckrig_winsor_pred"]
    out["ckrig_top1_minus_gp"] = out["ckrig_top1_val"] - gp_pred_vec
    out["d_gp_si"] = gp_pred_vec - out["m_soft_impute"]
    out["d_gp_ease"] = gp_pred_vec - out["m_ease"]
    out["d_gp_st8"] = gp_pred_vec - out["m_stem_nu8_cp165"]
    out["ckrig_div_cstd"] = out["ckrig_pred"] / (out["ckrig_cond_std"] + 0.05)
    return pd.DataFrame(out)


print("=== EXTRACTING V4 CELL-SIDE SCHUR KRIGING + SOFT-IMPUTE + EASE + ST8 ===", flush=True)
gp_tr = X_tr_v3["m_gp3"].values.astype(np.float64)
gp_va = X_va_v3["m_gp3"].values.astype(np.float64)

parts = []
for f in range(10):
    tf0 = time.time()
    R_tr = build_matrix(train[folds_10 != f], N, P)
    m = folds_10 == f
    df_f = extract_v4_addons(R_tr, tr_c[m], tr_d[m], gp_tr[m])
    parts.append((np.where(m)[0], df_f))
    print(f"  10F Fold {f}: ckrig={rmse(y_tr[m], df_f['ckrig_pred']):.5f}, st8={rmse(y_tr[m], df_f['m_stem_nu8_cp165']):.5f}, si={rmse(y_tr[m], df_f['m_soft_impute']):.5f} ({time.time()-tf0:.1f}s)", flush=True)

v4_cols = list(parts[0][1].columns)
V4_tr = pd.DataFrame(index=np.arange(len(train)), columns=v4_cols)
for idxs, sdf in parts:
    V4_tr.iloc[idxs] = sdf.values
V4_va = extract_v4_addons(R_full, va_c, va_d, gp_va)

for c in v4_cols:
    V4_tr[c] = V4_tr[c].astype(np.float32)
    V4_va[c] = V4_va[c].astype(np.float32)

print("\n=== NEW V4 LEVEL-1 MODELS SUMMARY ===", flush=True)
for mc in ["ckrig_pred", "ckrig_winsor_pred", "m_stem_nu8_cp165", "m_soft_impute", "m_ease"]:
    print(f"  {mc:20s}: 10F OOF={rmse(y_tr, V4_tr[mc].values):.5f} | Valid={rmse(y_va, V4_va[mc].values):.5f}", flush=True)
    save_preds(f"base10f_{mc}", V4_tr[mc].values, V4_va[mc].values)

# Assemble FINAL ULTRA-CLEAN V4 FEATURE MATRIX (ZERO cell_id, ZERO clusters, ZERO raw omics PCs, ZERO u_svd, ZERO same_tis!)
X_tr_v4 = pd.concat([X_tr_v3[clean_base_cols], V4_tr], axis=1)
X_va_v4 = pd.concat([X_va_v3[clean_base_cols], V4_va], axis=1)

# Add drug vs cell Schur Kriging consensus/disagreement!
for df_x in [X_tr_v4, X_va_v4]:
    df_x["krig_vs_ckrig_wmed"] = (df_x["krig_wmed7"] - df_x["ckrig_wmed7"]).astype(np.float32)
    df_x["krig_plus_ckrig_wmed"] = (0.5 * (df_x["krig_wmed7"] + df_x["ckrig_wmed7"])).astype(np.float32)
    df_x["krig_vs_ckrig_cstd"] = (df_x["em_cond_std"] / (df_x["ckrig_cond_std"] + 0.05)).astype(np.float32)
    df_x["tot_cond_std"] = np.sqrt(df_x["em_cond_std"]**2 + df_x["ckrig_cond_std"]**2).astype(np.float32)

X_tr_v4.to_pickle(os.path.join(CACHE_DIR, "X_tr_v4_clean.pkl"))
X_va_v4.to_pickle(os.path.join(CACHE_DIR, "X_va_v4_clean.pkl"))
print(f"\nSaved X_tr_v4_clean {X_tr_v4.shape} and X_va_v4_clean {X_va_v4.shape} in {time.time()-t0_all:.1f}s!", flush=True)
