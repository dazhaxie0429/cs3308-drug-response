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
import lightgbm as lgb
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
from src.utils import load_data, get_cell_blind_folds, build_matrix, rmse

t0 = time.time()
data = load_data()
train, valid, kcells, drugs = data["train"], data["valid"], data["kcells"], data["drugs"]
N, P = len(data["known_cell_ids"]), len(data["drug_ids"])
y_tr = train["target"].values.astype(np.float64)
tr_c, tr_d = train["kc_idx"].values, train["d_idx"].values
blind_folds = get_cell_blind_folds(train, n_splits=5)

expr_cols = [c for c in kcells.columns if c.startswith("expr_")]
cnv_cols = [c for c in kcells.columns if c.startswith("cnv_")]
mut_cols = [c for c in kcells.columns if c.startswith("mut_")]
all_om = expr_cols + cnv_cols + mut_cols

def norm_blk(X):
    Xc = X - X.mean(0, keepdims=True)
    return Xc / (np.sqrt(np.mean(np.sum(Xc**2, axis=1))) + 1e-8)

X_expr = norm_blk(kcells[expr_cols].values.astype(np.float64))
X_cnv = norm_blk(kcells[cnv_cols].values.astype(np.float64))
X_mut = norm_blk(kcells[mut_cols].values.astype(np.float64))
X_tis = pd.get_dummies(kcells["tissue_id"], dtype=np.float64).values
X_std160 = norm_blk((kcells[all_om].values - kcells[all_om].values.mean(0)) / (kcells[all_om].values.std(0) + 1e-8))
X_top32 = norm_blk(kcells[expr_cols[:32]].values.astype(np.float64))

def rbf_k(X, s=1.0):
    d2 = cdist(X, X, "sqeuclidean"); return np.exp(-d2 / (np.median(d2) * s + 1e-8))
def lap_k(X, s=1.0):
    d1 = cdist(X, X, "cityblock"); return np.exp(-d1 / (np.median(d1) * s + 1e-8))
def mat32_k(X, s=1.0):
    d = cdist(X, X, "euclidean"); r = np.sqrt(3.0) * d / (np.median(d) * s + 1e-8); return (1.0 + r) * np.exp(-r)
def lin_k(X):
    K = X @ X.T; return K / (np.mean(np.diag(K)) + 1e-8)
def poly2_k(X, c0=1.0):
    K = (lin_k(X) + c0) ** 2; return K / (np.mean(np.diag(K)) + 1e-8)

K_om_bank = {
    "krr_mkl": 0.18*lin_k(X_expr) + 0.22*rbf_k(X_expr,1.0) + 0.14*mat32_k(X_expr,1.2) + 0.12*poly2_k(X_expr,1.0) + 0.10*lap_k(X_expr,1.0) + 0.08*rbf_k(X_std160,1.2) + 0.04*rbf_k(X_cnv,1.0) + 0.04*rbf_k(X_mut,1.0) + 0.08*(X_tis@X_tis.T),
    "krr_sharp": 0.15*lin_k(X_top32) + 0.30*rbf_k(X_expr,0.45) + 0.25*lap_k(X_expr,0.6) + 0.12*rbf_k(X_std160,0.7) + 0.06*lap_k(X_cnv,0.8) + 0.06*lap_k(X_mut,0.8) + 0.06*(X_tis@X_tis.T),
    "krr_std160": 0.35*lin_k(X_std160) + 0.35*rbf_k(X_std160,1.0) + 0.20*lap_k(X_std160,1.0) + 0.10*(X_tis@X_tis.T),
}

print("=== CELL-BLIND (NEW_CELL) 5-FOLD GROUPKFOLD MULTI-PARADIGM BENCHMARK ===", flush=True)
preds = {}
for kname, Km in K_om_bank.items():
    Km = 0.5 * (Km + Km.T)
    oof = np.zeros(len(train))
    lam_grid = np.array([0.2, 0.5, 1.0, 2.0, 4.0, 8.0, 20.0, 60.0])
    for f in range(5):
        tr_m, va_m = blind_folds != f, blind_folds == f
        R_tr = build_matrix(train[tr_m], N, P)
        M_tr = ~np.isnan(R_tr)
        va_cells = np.unique(tr_c[va_m])
        Pm = np.zeros((N, P))
        for d in range(P):
            obs = np.where(M_tr[:, d])[0]
            yo = R_tr[obs, d]; mu_d = yo.mean(); yc = yo - mu_d
            # Exact per-drug GCV lambda selection!
            ev, U = np.linalg.eigh(Km[np.ix_(obs, obs)])
            ev = np.maximum(ev, 0.0); Uty = U.T @ yc
            best_g, best_l = 1e18, 2.0
            for l in lam_grid:
                r = (l / (ev + l)) * Uty
                tr_ih = np.mean(l / (ev + l))
                gcv = (np.sum(r*r) / len(obs)) / (tr_ih**2 + 1e-12)
                if gcv < best_g: best_g, best_l = gcv, l
            alpha = U @ (Uty / (ev + best_l))
            Pm[va_cells, d] = mu_d + Km[np.ix_(va_cells, obs)] @ alpha
        oof[va_m] = Pm[tr_c[va_m], tr_d[va_m]]
    preds[kname] = oof
    print(f"  {kname:18s} (Per-Drug GCV): Cell-Blind 5F CV = {rmse(y_tr, oof):.5f}", flush=True)

# Add Multi-Task Drug-Coupled Omics Ridge (uses EM drug covariance to borrow strength across drugs for sparse drugs!)
oof_mt = np.zeros(len(train))
Km = 0.5 * (K_om_bank["krr_mkl"] + K_om_bank["krr_mkl"].T)
for f in range(5):
    tr_m, va_m = blind_folds != f, blind_folds == f
    R_tr = build_matrix(train[tr_m], N, P)
    M_tr = ~np.isnan(R_tr)
    tr_cells = np.unique(tr_c[tr_m])
    va_cells = np.unique(tr_c[va_m])
    # First get per-drug KRR predictions on ALL tr_cells & va_cells, then smooth across drugs using shrunk drug correlation!
    Pm = np.zeros((N, P))
    for d in range(P):
        obs = np.where(M_tr[:, d])[0]
        yo = R_tr[obs, d]; mu_d = yo.mean()
        cf = cho_factor(Km[np.ix_(obs, obs)] + 1.0 * np.eye(len(obs)), lower=True, check_finite=False)
        Pm[:, d] = mu_d + Km[:, obs] @ cho_solve(cf, yo - mu_d, check_finite=False)
    # Multi-task SVD denoising on predicted cell-blind profiles!
    U, s, Vt = np.linalg.svd(Pm[tr_cells], full_matrices=False)
    # Project va_cells onto top-K SVD drug basis softly
    V_k = Vt[:24].T
    Pm_va_mt = 0.70 * Pm[va_cells] + 0.30 * ((Pm[va_cells] @ V_k) @ V_k.T)
    Pm_all = Pm.copy(); Pm_all[va_cells] = Pm_va_mt
    oof_mt[va_m] = Pm_all[tr_c[va_m], tr_d[va_m]]
preds["mt_svd_krr"] = oof_mt
print(f"  {'mt_svd_krr':18s} (Multi-Task):  Cell-Blind 5F CV = {rmse(y_tr, oof_mt):.5f}", flush=True)

# Non-linear Global LightGBM on Omics + Tissue + Drug FP PCs + Per-Drug KRR OOF? No, standalone Omics+Drug LightGBM!
fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
FP = drugs[fp_cols].values.astype(np.float32)
U_fp, s_fp, _ = np.linalg.svd(FP - FP.mean(0), full_matrices=False)
FP16 = (U_fp[:, :16] * s_fp[:16]).astype(np.float32)
om_mat = kcells[all_om[:64]].values.astype(np.float32)
tis_cd = pd.Categorical(kcells["tissue_id"]).codes.astype(np.int32)

X_cb = pd.DataFrame(np.hstack([om_mat[tr_c], FP16[tr_d]]), columns=[f"om_{i}" for i in range(64)] + [f"fp_{i}" for i in range(16)])
X_cb["drug_id"] = tr_d.astype(np.int32)
X_cb["tissue_id"] = tis_cd[tr_c]

oof_lgb_cb = np.zeros(len(train))
for f in range(5):
    tr_m, va_m = blind_folds != f, blind_folds == f
    m = lgb.LGBMRegressor(
        n_estimators=1500, learning_rate=0.03, num_leaves=31, max_depth=6, min_child_samples=100,
        subsample=0.75, subsample_freq=1, colsample_bytree=0.40, reg_alpha=5.0, reg_lambda=25.0,
        random_state=42 + f, n_jobs=6, verbose=-1
    )
    m.fit(X_cb.loc[tr_m], y_tr[tr_m], eval_set=[(X_cb.loc[va_m], y_tr[va_m])],
          categorical_feature=["drug_id", "tissue_id"], callbacks=[lgb.early_stopping(60, verbose=False)])
    oof_lgb_cb[va_m] = m.predict(X_cb.loc[va_m])
preds["cb_lgb"] = oof_lgb_cb
print(f"  {'cb_lgb':18s} (Nonlin Tree): Cell-Blind 5F CV = {rmse(y_tr, oof_lgb_cb):.5f}", flush=True)

# Clean Multi-Paradigm Cell-Blind Blend
ens_cb = 0.50 * preds["krr_mkl"] + 0.20 * preds["krr_sharp"] + 0.15 * preds["krr_std160"] + 0.10 * preds["mt_svd_krr"] + 0.05 * preds["cb_lgb"]
print(f"\n  CELL-BLIND MULTI-PARADIGM ENSEMBLE: 5F GroupKFold CV = {rmse(y_tr, ens_cb):.5f} ({time.time()-t0:.1f}s)", flush=True)
