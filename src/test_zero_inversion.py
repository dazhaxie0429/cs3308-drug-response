import os, sys, time, warnings
warnings.filterwarnings("ignore")
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "py_pkgs"))
sys.path.insert(0, PROJECT_DIR)
CACHE_DIR = os.path.join(PROJECT_DIR, "data_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

import numpy as np
import pandas as pd
import lightgbm as lgb
from src.utils import load_data, get_known_cell_folds, rmse

data = load_data()
y_tr = data["train"]["target"].values.astype(np.float64)
y_va = data["valid"]["target"].values.astype(np.float64)
folds_10 = get_known_cell_folds(data["train"], n_splits=10, seed=42)
folds_5 = get_known_cell_folds(data["train"], n_splits=5, seed=42)

X_tr_v2 = pd.read_pickle(os.path.join(CACHE_DIR, "X_tr_10f.pkl"))
X_va_v2 = pd.read_pickle(os.path.join(CACHE_DIR, "X_va_10f.pkl"))
X_tr_v3 = pd.read_pickle(os.path.join(CACHE_DIR, "X_tr_v3.pkl"))
X_va_v3 = pd.read_pickle(os.path.join(CACHE_DIR, "X_va_v3.pkl"))

base_tr = X_tr_v3["m_gp3"].values.astype(np.float64)
base_va = X_va_v3["m_gp3"].values.astype(np.float64)
res_tr = y_tr - base_tr

# Base set H (got 0.57950!)
v2_noclus = [c for c in X_tr_v2.columns if c not in ["cell_id", "dclus28_x_cell", "drug_x_tis", "drug_x_cclus28"]
             and ("clus" not in c and "dcl" not in c and "ccl" not in c)]
v3_new = [c for c in X_tr_v3.columns if c not in X_tr_v2.columns]
grp_nw2d = [c for c in v3_new if c.startswith("nw2d_")]
grp_bio  = [c for c in v3_new if c.startswith("rare_bio")]
H_cols = v2_noclus + grp_nw2d + grp_bio
H_cats = ["drug_id", "tissue_id"]

# Sub-ablations of H to find EVERY remaining LOO-inverting feature!
same_tis_cols = [c for c in H_cols if c.startswith("same_tis")]
usvd_cols = [c for c in H_cols if c.startswith("u_svd_")]
vsvd_cols = [c for c in H_cols if c.startswith("v_svd_")]
omics_pc_cols = [c for c in H_cols if (c.startswith("expr_") or c.startswith("cnv_") or c.startswith("mut_"))]
fp_pc_cols = [c for c in H_cols if c.startswith("fp_pc_")]
cell_dist_cols = ["c_mean", "c_std", "c_skew", "c_cnt_frac", "c_fneg15", "c_fneg25", "c_fpos15", "c_q05", "c_q10", "c_q90", "c_q95", "c_tau_est"]
drug_dist_cols = ["d_cnt_frac", "d_skew", "d_kurt", "d_q05", "d_q10", "d_q90", "d_q95", "d_psi_est", "fp_dens"]
nw2d_tight = [c for c in grp_nw2d if ("p10" in c or "p16" in c or "c10" in c or "d10" in c)]

print("=== 1. SURGICAL LOO-INVERSION PRUNING ON H (5F LGBM) ===", flush=True)
prunes = [
    ("H0: Baseline H (0.57950)",         H_cols, H_cats),
    ("H1: Drop same_tis_*",              [c for c in H_cols if c not in same_tis_cols], H_cats),
    ("H2: Drop u_svd_*",                 [c for c in H_cols if c not in usvd_cols], H_cats),
    ("H3: Drop raw omics PCs",           [c for c in H_cols if c not in omics_pc_cols], H_cats),
    ("H4: Drop cell_dist_* (keep c_m)",  [c for c in H_cols if c not in cell_dist_cols[2:]], H_cats),
    ("H5: Drop drug_id cat",             [c for c in H_cols if c != "drug_id"], ["tissue_id"]),
    ("H6: Drop tissue_id cat",           [c for c in H_cols if c != "tissue_id"], ["drug_id"]),
    ("H7: Drop u_svd + omics_pc + tis",  [c for c in H_cols if c not in (usvd_cols + omics_pc_cols + same_tis_cols + ["tissue_id"])], ["drug_id"]),
    ("H8: Drop u_svd + omics_pc + cdist",[c for c in H_cols if c not in (usvd_cols + omics_pc_cols + cell_dist_cols[2:])], H_cats),
    ("H9: Pure Model+Krig+Nbr+2D ONLY!", [c for c in H_cols if c not in (usvd_cols + vsvd_cols + omics_pc_cols + fp_pc_cols + cell_dist_cols[2:] + drug_dist_cols + ["tissue_id", "drug_id"])], []),
]

for name, cols, cats in prunes:
    oof = np.zeros(len(y_tr))
    val = np.zeros(len(y_va))
    its = []
    for f in range(5):
        tr_m, va_m = folds_5 != f, folds_5 == f
        m = lgb.LGBMRegressor(
            n_estimators=2000, learning_rate=0.02, num_leaves=31, max_depth=6,
            min_child_samples=80, subsample=0.78, subsample_freq=1, colsample_bytree=0.45,
            reg_alpha=5.0, reg_lambda=20.0, random_state=42 + f, n_jobs=6, verbose=-1
        )
        m.fit(X_tr_v3.loc[tr_m, cols], res_tr[tr_m], eval_set=[(X_tr_v3.loc[va_m, cols], res_tr[va_m])],
              categorical_feature=cats if cats else "auto", callbacks=[lgb.early_stopping(80, verbose=False)])
        its.append(m.best_iteration_)
        oof[va_m] = base_tr[va_m] + m.predict(X_tr_v3.loc[va_m, cols])
        val += (base_va + m.predict(X_va_v3[cols])) / 5.0
    print(f"  {name:35s} (n={len(cols):3d}, it~{int(np.median(its)):4d}): OOF={rmse(y_tr, oof):.5f} | Valid={rmse(y_va, val):.5f}", flush=True)

# =====================================================================
# 2. THE NUCLEAR TEST: 10-BLOCK ZERO-INVERSION DISJOINT ENSEMBLE!
# Train model f ONLY on the 6,493 rows of fold f (100% ZERO inter-row LOO-inversion!!),
# average all 10 models on Valid!
# =====================================================================
print("\n=== 2. NUCLEAR TEST: 10-BLOCK 100%-ZERO-INVERSION DISJOINT TRAINING ===", flush=True)
all_v3_cols = [c for c in X_tr_v3.columns if c not in ["dclus28_x_cell", "drug_x_tis", "drug_x_cclus28"]]
all_v3_cats = ["drug_id", "cell_id", "tissue_id", "d_clus_12", "d_clus_28", "d_clus_60", "d_clus_100",
               "c_clus_12", "c_clus_28", "c_clus_60", "c_clus_100", "d_fp_clus_20", "d_fp_clus_45", "c_om_clus_20", "c_om_clus_45"]
for tag, cols, cats in [("Disjoint-10x (H clean)", H_cols, H_cats), ("Disjoint-10x (FULL 339 V3 incl cell_id & bicl100!)", all_v3_cols, all_v3_cats)]:
    for n_est in [120, 220, 350]:
        val_dis = np.zeros(len(y_va))
        for f in range(10):
            m_f = folds_10 == f
            m = lgb.LGBMRegressor(
                n_estimators=n_est, learning_rate=0.025, num_leaves=23, max_depth=5,
                min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.45,
                reg_alpha=5.0, reg_lambda=25.0, random_state=42 + f, n_jobs=6, verbose=-1
            )
            m.fit(X_tr_v3.loc[m_f, cols], res_tr[m_f], categorical_feature=cats)
            val_dis += (base_va + m.predict(X_va_v3[cols])) / 10.0
        print(f"  {tag:52s} (n_est={n_est:3d}): Valid={rmse(y_va, val_dis):.5f}", flush=True)
