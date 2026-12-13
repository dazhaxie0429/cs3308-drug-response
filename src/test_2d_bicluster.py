import os, sys, time
PROJECT_DIR = r"C:\Users\17507\.gemini\antigravity\scratch\cs3308-drug-response"
sys.path.insert(0, PROJECT_DIR)

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse

data = load_data()
train, valid, kcells, drugs = data["train"], data["valid"], data["kcells"], data["drugs"]
N, P = len(data["known_cell_ids"]), len(data["drug_ids"])
y_tr, y_va = train["target"].values, valid["target"].values
tr_c, tr_d = train["kc_idx"].values, train["d_idx"].values
va_c, va_d = valid["kc_idx"].values, valid["d_idx"].values
folds_10 = get_known_cell_folds(train, n_splits=10, seed=42)
R_full = build_matrix(train, N, P)

X_tr = pd.read_pickle(os.path.join(PROJECT_DIR, "data_cache", "X_tr_10f.pkl"))
X_va = pd.read_pickle(os.path.join(PROJECT_DIR, "data_cache", "X_va_10f.pkl"))
gp_tr = X_tr["m_gp3"].values.astype(np.float64)
gp_va = X_va["m_gp3"].values.astype(np.float64)

# Build residual matrix E_oof on train.csv (64,928 entries, 10F OOF residual of GP3!)
df_e = train[["kc_idx", "d_idx"]].copy()
df_e["e"] = y_tr - gp_tr
E_full = build_matrix(df_e, N, P, col="e")
M_full = (~np.isnan(E_full)).astype(np.float64)
E0 = np.nan_to_num(E_full, nan=0.0)

# Build clean multi-view similarity matrices for cells & drugs (train ONLY!)
expr_cols = [c for c in kcells.columns if c.startswith("expr_")]
X_expr = kcells[expr_cols].values.astype(np.float64)
X_expr = (X_expr - X_expr.mean(0)) / (np.sqrt(np.mean(np.sum((X_expr - X_expr.mean(0))**2, axis=1))) + 1e-8)
tissue_codes = pd.Categorical(kcells["tissue_id"]).codes
SAME_TIS = (tissue_codes[:, None] == tissue_codes[None, :]).astype(np.float64)

fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
FP = drugs[fp_cols].values.astype(np.float64)
dot_fp = FP @ FP.T
n_fp = FP.sum(axis=1)
SIM_TAN = dot_fp / np.maximum(n_fp[:, None] + n_fp[None, :] - dot_fp, 1e-8)

def corr_mat(Mat, m_sh=15.0):
    Mm = ~np.isnan(Mat)
    mu = np.nan_to_num(np.nanmean(Mat, axis=0), nan=0.0)
    Yc = np.where(Mm, Mat - mu, 0.0)
    cnt = Mm.T.astype(np.float64) @ Mm.astype(np.float64)
    var_i = (Yc**2).T @ Mm.astype(np.float64)
    c = (Yc.T @ Yc) / np.sqrt(np.maximum(var_i * var_i.T, 1e-8))
    c = c * (cnt / (cnt + m_sh))
    np.fill_diagonal(c, 1.0)
    return np.nan_to_num(c, nan=0.0)

# Completed matrix from GP3 for ultra-clean similarities
R_res = R_full - np.nanmean(R_full, axis=1, keepdims=True)
S_d_raw = np.maximum(corr_mat(R_full, 15.0), 0.0)
S_d_res = np.maximum(corr_mat(R_res, 15.0), 0.0)
S_c_res = np.maximum(corr_mat(R_res.T, 20.0), 0.0)
S_c_raw = np.maximum(corr_mat(R_full.T, 20.0), 0.0)
d2_e = cdist(X_expr, X_expr, "sqeuclidean")
S_c_expr = np.exp(-d2_e / (np.median(d2_e) + 1e-8))

S_d_comb = 0.45 * S_d_raw + 0.45 * S_d_res + 0.10 * SIM_TAN
S_c_comb = 0.45 * S_c_res + 0.25 * S_c_raw + 0.22 * S_c_expr + 0.08 * SAME_TIS

print(f"Base GP3: 10F OOF={rmse(y_tr, gp_tr):.5f}, Valid={rmse(y_va, gp_va):.5f}", flush=True)
print("\n=== TESTING 2-MILLISECOND 2D LOCALIZED BICLUSTER RESIDUAL SMOOTHER ===", flush=True)

# Note: For OOF evaluation on train, we strictly exclude self entry (c, d) AND check fold-out!
for pc in [4, 8, 12, 20]:
    for pd_p in [4, 8, 12, 20]:
        Kc = S_c_comb ** pc
        Kd = S_d_comb ** pd_p
        # Zero diagonal of Kc or keep diagonal?
        # Wait: keep diagonal=1 on ONE side captures 1D cell/drug neighbors; zero diagonal on BOTH = pure 2D off-diagonal bicluster!
        # Let's test BOTH: (a) full 2D (excl self (c,d) only), and (b) strict off-row & off-col 2D bicluster!
        Kc_nd = Kc.copy(); np.fill_diagonal(Kc_nd, 0.0)
        Kd_nd = Kd.copy(); np.fill_diagonal(Kd_nd, 0.0)

        # Pure 2D bicluster (c' != c AND d' != d!)
        num = (Kc_nd @ E0) @ Kd_nd.T
        den = (Kc_nd @ M_full) @ Kd_nd.T
        # Full 2D excluding only (c, d) itself
        num_all = (Kc @ E0) @ Kd.T - E0  # since Kc[c,c]=1, Kd[d,d]=1
        den_all = (Kc @ M_full) @ Kd.T - M_full

        best_v = 999.0; best_lam = 0
        for lam in [0.05, 0.2, 0.5, 1.5, 5.0]:
            e_va = num_all[va_c, va_d] / (den_all[va_c, va_d] + lam)
            sc = rmse(y_va, gp_va + e_va)
            if sc < best_v:
                best_v, best_lam = sc, lam
        best_v2 = 999.0; best_lam2 = 0
        for lam in [0.01, 0.05, 0.2, 1.0, 5.0]:
            e_va2 = num[va_c, va_d] / (den[va_c, va_d] + lam)
            sc2 = rmse(y_va, gp_va + e_va2)
            if sc2 < best_v2:
                best_v2, best_lam2 = sc2, lam
        print(f"  pow_c={pc:2d}, pow_d={pd_p:2d}: 2D-full Valid={best_v:.5f} (lam={best_lam}) | 2D-strict-off Valid={best_v2:.5f} (lam={best_lam2})", flush=True)

# ALSO TEST: 2D Localized Bicluster on *RAW* R_full (not just residual!) — pure 2D Nadaraya-Watson!
print("\n=== TESTING PURE 2D BICLUSTER NADARAYA-WATSON ON RAW R_full ===", flush=True)
Y0 = np.nan_to_num(R_full, nan=0.0)
for pc, pd_p in [(6, 6), (10, 10), (14, 14), (20, 20), (8, 16), (16, 8)]:
    Kc = S_c_comb ** pc
    Kd = S_d_comb ** pd_p
    num = (Kc @ Y0) @ Kd.T - Y0
    den = (Kc @ M_full) @ Kd.T - M_full
    p_va = num[va_c, va_d] / np.maximum(den[va_c, va_d], 1e-8)
    print(f"  Raw 2D-NW (pc={pc:2d}, pd={pd_p:2d}): Valid={rmse(y_va, p_va):.5f} | 80% GP3 + 20% 2D-NW = {rmse(y_va, 0.8*gp_va + 0.2*p_va):.5f}", flush=True)
