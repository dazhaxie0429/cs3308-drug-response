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
from scipy.spatial.distance import cdist
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse

t0_all = time.time()
data = load_data()
train, valid, kcells, drugs = data["train"], data["valid"], data["kcells"], data["drugs"]
N, P = len(data["known_cell_ids"]), len(data["drug_ids"])
y_tr = train["target"].values.astype(np.float64)
y_va = valid["target"].values.astype(np.float64)
tr_c, tr_d = train["kc_idx"].values, train["d_idx"].values
va_c, va_d = valid["kc_idx"].values, valid["d_idx"].values
folds_10 = get_known_cell_folds(train, n_splits=10, seed=42)

X_tr_v4 = pd.read_pickle(os.path.join(CACHE_DIR, "X_tr_v4_clean.pkl"))
X_va_v4 = pd.read_pickle(os.path.join(CACHE_DIR, "X_va_v4_clean.pkl"))
gp_tr = X_tr_v4["m_gp3"].values.astype(np.float64)
gp_va = X_va_v4["m_gp3"].values.astype(np.float64)
res_tr = y_tr - gp_tr

# Build ALL 160 standardized omics + 27 tissue features (N=491, 187)
expr_cols = [c for c in kcells.columns if c.startswith("expr_")]
cnv_cols = [c for c in kcells.columns if c.startswith("cnv_")]
mut_cols = [c for c in kcells.columns if c.startswith("mut_")]
om_raw = kcells[expr_cols + cnv_cols + mut_cols].values.astype(np.float64)
om_std = (om_raw - om_raw.mean(0, keepdims=True)) / (om_raw.std(0, keepdims=True) + 1e-8)
X_tis = pd.get_dummies(kcells["tissue_id"], dtype=np.float64).values
tis_codes = pd.Categorical(kcells["tissue_id"]).codes
N_TIS = int(tis_codes.max()) + 1
X_om_all = np.hstack([om_std, X_tis * 1.5])  # (491, 187)

def rbf_k(X, scale=1.0):
    d2 = cdist(X, X, metric="sqeuclidean")
    return np.exp(-d2 / (np.median(d2) * scale + 1e-8))

def lap_k(X, scale=1.0):
    d1 = cdist(X, X, metric="cityblock")
    return np.exp(-d1 / (np.median(d1) * scale + 1e-8))

def lin_k(X):
    K = X @ X.T
    return K / (np.mean(np.diag(K)) + 1e-8)

# Multi-view Standardized Omics Kernel (gives EQUAL weight to rare high-index driver PCs!)
K_om_std = (
    0.30 * lin_k(om_std) + 0.30 * rbf_k(om_std, 1.0) + 0.25 * lap_k(om_std, 1.0)
    + 0.15 * (X_tis @ X_tis.T)
)
K_om_std = 0.5 * (K_om_std + K_om_std.T)

# Full 256-bit Raw Drug Fingerprint Kernel (Tanimoto + RBF + Linear)
fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
FP = drugs[fp_cols].values.astype(np.float64)
FP_c = FP - FP.mean(0, keepdims=True)
dot_fp = FP @ FP.T
n_fp = FP.sum(axis=1)
K_tan = dot_fp / np.maximum(n_fp[:, None] + n_fp[None, :] - dot_fp, 1e-8)
K_fp_all = 0.50 * K_tan + 0.25 * rbf_k(FP, 1.0) + 0.25 * lin_k(FP_c)
K_fp_all = 0.5 * (K_fp_all + K_fp_all.T)

LAMS_K = np.array([1.5, 4.0, 10.0, 25.0, 60.0, 150.0, 400.0, 1500.0])
LAMS_LIN = np.array([10.0, 30.0, 80.0, 200.0, 500.0, 1500.0, 5000.0])


def gcv_krr_predict(K_oo, y_o, K_qo, lams):
    """Exact closed-form GCV-selected Kernel Ridge Regression (zero manual tuning!)."""
    n = len(y_o)
    ev, U = np.linalg.eigh(K_oo)
    ev = np.maximum(ev, 0.0)
    Uty = U.T @ y_o
    best_gcv, best_lam = 1e18, lams[-1]
    for lam in lams:
        denom = ev + lam
        # Exact LOO-like GCV residual: e_gcv = y - K(K+lam I)^{-1} y = lam (K+lam I)^{-1} y
        r_vec = (lam / denom) * Uty
        mse_in = np.sum(r_vec ** 2) / n
        # trace(I - H) / n = mean(lam / (ev + lam))
        tr_ih = np.mean(lam / denom)
        gcv = mse_in / (tr_ih ** 2 + 1e-12)
        if gcv < best_gcv:
            best_gcv, best_lam = gcv, lam
    alpha = U @ (Uty / (ev + best_lam))
    return K_qo @ alpha, best_lam


def gcv_sparse_ridge(X_o, y_o, X_q, top_k=12, lams=LAMS_LIN):
    """Select top-K highest-corr standardized omics/tissue features inside training set, fit GCV Ridge!"""
    n, d = X_o.shape
    yc = y_o - y_o.mean()
    yn = np.linalg.norm(yc) + 1e-8
    xc = X_o - X_o.mean(0, keepdims=True)
    xn = np.linalg.norm(xc, axis=0) + 1e-8
    corrs = np.abs((xc.T @ yc) / (xn * yn))
    idx = np.argsort(-corrs)[:top_k]
    Xs = xc[:, idx]
    Xq = X_q[:, idx] - X_o[:, idx].mean(0, keepdims=True)
    # Dual KRR on small (top_k x top_k) feature space
    K_oo = Xs @ Xs.T
    K_qo = Xq @ Xs.T
    pred, lam = gcv_krr_predict(K_oo, yc, K_qo, lams)
    return pred, corrs[idx[0]], lam


def extract_omics_fp_res_fold(df_obs, c_q, d_q):
    """Strictly out-of-fold nonlinear omics & fingerprint residual predictors!"""
    R_res = build_matrix(df_obs, N, P, col="res")
    M = ~np.isnan(R_res)
    n_q = len(c_q)

    out = {
        "om_res_krr_std": np.zeros(n_q, dtype=np.float64),
        "om_res_sparse12": np.zeros(n_q, dtype=np.float64),
        "om_res_sparse5": np.zeros(n_q, dtype=np.float64),
        "om_res_tis_eb": np.zeros(n_q, dtype=np.float64),
        "om_res_max_corr": np.zeros(n_q, dtype=np.float64),
        "fp_res_krr": np.zeros(n_q, dtype=np.float64),
        "fp_res_sparse12": np.zeros(n_q, dtype=np.float64),
    }

    # 1. Per-Drug Omics & Tissue Residual Models
    ord_d = np.argsort(d_q)
    d_srt = d_q[ord_d]
    d_sp = np.searchsorted(d_srt, np.arange(P + 1))

    for d in range(P):
        p0, p1 = d_sp[d], d_sp[d + 1]
        if p0 == p1: continue
        ridx = ord_d[p0:p1]
        cs_q = c_q[ridx]
        O = np.where(M[:, d])[0]
        if len(O) < 15: continue
        yo = R_res[O, d]
        yo_c = yo - yo.mean()

        # Multi-kernel standardized omics KRR on residual
        p_krr, _ = gcv_krr_predict(K_om_std[np.ix_(O, O)], yo_c, K_om_std[np.ix_(cs_q, O)], LAMS_K)
        out["om_res_krr_std"][ridx] = p_krr

        # Sparse top-12 & top-5 driver biomarker GCV Ridge on residual
        p_sp12, maxc, _ = gcv_sparse_ridge(X_om_all[O], yo_c, X_om_all[cs_q], top_k=12)
        p_sp5, _, _ = gcv_sparse_ridge(X_om_all[O], yo_c, X_om_all[cs_q], top_k=5)
        out["om_res_sparse12"][ridx] = p_sp12
        out["om_res_sparse5"][ridx] = p_sp5
        out["om_res_max_corr"][ridx] = maxc

        # Empirical-Bayes Tissue-Specific Residual Shrinkage (m = 12)
        t_o = tis_codes[O]
        t_sum = np.bincount(t_o, weights=yo_c, minlength=N_TIS)
        t_cnt = np.bincount(t_o, minlength=N_TIS)
        t_eb = t_sum / (t_cnt + 12.0)
        out["om_res_tis_eb"][ridx] = t_eb[tis_codes[cs_q]]

    # 2. Per-Cell 256-Bit Drug Fingerprint Residual Models
    ord_c = np.argsort(c_q)
    c_srt = c_q[ord_c]
    c_sp = np.searchsorted(c_srt, np.arange(N + 1))

    for i in range(N):
        p0, p1 = c_sp[i], c_sp[i + 1]
        if p0 == p1: continue
        ridx = ord_c[p0:p1]
        ds_q = d_q[ridx]
        O = np.where(M[i])[0]
        if len(O) < 15: continue
        yo = R_res[i, O]
        yo_c = yo - yo.mean()

        p_fp, _ = gcv_krr_predict(K_fp_all[np.ix_(O, O)], yo_c, K_fp_all[np.ix_(ds_q, O)], LAMS_K)
        p_fp12, _, _ = gcv_sparse_ridge(FP[O], yo_c, FP[ds_q], top_k=12)
        out["fp_res_krr"][ridx] = p_fp
        out["fp_res_sparse12"][ridx] = p_fp12

    return pd.DataFrame(out)


if __name__ == "__main__":
    print("=== EXTRACTING PER-DRUG NONLINEAR OMICS & PER-CELL 256-BIT FP RESIDUAL MODELS (10F + VALID) ===", flush=True)
    df_all = train[["kc_idx", "d_idx"]].copy()
    df_all["res"] = res_tr

    parts = []
    for f in range(10):
        tf0 = time.time()
        m = folds_10 == f
        df_f = extract_omics_fp_res_fold(df_all[~m], tr_c[m], tr_d[m])
        parts.append((np.where(m)[0], df_f))
        print(f"  Fold {f} done in {time.time()-tf0:.1f}s | gp3={rmse(y_tr[m], gp_tr[m]):.5f} | +om_krr={rmse(y_tr[m], gp_tr[m]+df_f['om_res_krr_std'].values):.5f} | +sp12={rmse(y_tr[m], gp_tr[m]+df_f['om_res_sparse12'].values):.5f} | +tis={rmse(y_tr[m], gp_tr[m]+df_f['om_res_tis_eb'].values):.5f} | +fp={rmse(y_tr[m], gp_tr[m]+df_f['fp_res_krr'].values):.5f}", flush=True)

    cols = list(parts[0][1].columns)
    OF_tr = pd.DataFrame(index=np.arange(len(train)), columns=cols)
    for idxs, sdf in parts:
        OF_tr.iloc[idxs] = sdf.values
    OF_va = extract_omics_fp_res_fold(df_all, va_c, va_d)

    for c in cols:
        OF_tr[c] = OF_tr[c].astype(np.float32)
        OF_va[c] = OF_va[c].astype(np.float32)

    print(f"\n=== SUMMARY (BASE GP3: OOF={rmse(y_tr, gp_tr):.5f} | Valid={rmse(y_va, gp_va):.5f}) ===", flush=True)
    for c in ["om_res_krr_std", "om_res_sparse12", "om_res_sparse5", "om_res_tis_eb", "fp_res_krr", "fp_res_sparse12"]:
        o_sc = rmse(y_tr, gp_tr + OF_tr[c].values)
        v_sc = rmse(y_va, gp_va + OF_va[c].values)
        print(f"  gp3 + {c:18s}: 10F OOF={o_sc:.5f} | Valid={v_sc:.5f}", flush=True)

    OF_tr.to_pickle(os.path.join(CACHE_DIR, "omics_fp_res_tr.pkl"))
    OF_va.to_pickle(os.path.join(CACHE_DIR, "omics_fp_res_va.pkl"))
    print(f"Saved omics_fp_res_tr/va {OF_tr.shape} in {time.time()-t0_all:.1f}s!", flush=True)
