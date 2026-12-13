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
import xgboost as xgb
from catboost import CatBoostRegressor
from src.utils import load_data, get_known_cell_folds, rmse, save_preds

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

# Inspect EXACTLY which feature groups help vs hurt Valid (clean ablation on 5F LGBM -> fast!)
v2_nocell = [c for c in X_tr_v2.columns if c not in ["cell_id", "dclus28_x_cell", "drug_x_tis", "drug_x_cclus28"]]
v2_cats = ["drug_id", "tissue_id", "d_clus_12", "d_clus_28", "d_clus_60", "c_clus_12", "c_clus_28", "c_clus_60"]

# Identify V3 new feature groups separately!
v3_new = [c for c in X_tr_v3.columns if c not in X_tr_v2.columns]
grp_nw2d = [c for c in v3_new if c.startswith("nw2d_")]
grp_bicl = [c for c in v3_new if c.startswith("bicl")]
grp_100  = [c for c in v3_new if "100" in c]
grp_omfp = [c for c in v3_new if ("dfp" in c or "com" in c or "d_fp_" in c or "c_om_" in c)]
grp_bio  = [c for c in v3_new if c.startswith("rare_bio")]

# Also check dropping ccl60/dcl60/c_clus_60/d_clus_60 from V2!
v2_no60 = [c for c in v2_nocell if "60" not in c]
v2_no60_cats = [c for c in v2_cats if "60" not in c]
v2_noclus = [c for c in v2_nocell if ("clus" not in c and "dcl" not in c and "ccl" not in c)]
v2_noclus_cats = ["drug_id", "tissue_id"]

tests = [
    ("A. V2 nocell (baseline)",            v2_nocell,                   v2_cats),
    ("B. V2 no-60 (keep 12,28)",           v2_no60,                     v2_no60_cats),
    ("C. V2 NO clusters at all!",          v2_noclus,                   v2_noclus_cats),
    ("D. V2 nocell + nw2d ONLY",           v2_nocell + grp_nw2d,        v2_cats),
    ("E. V2 nocell + rare_bio ONLY",       v2_nocell + grp_bio,         v2_cats),
    ("F. V2 nocell + om/fp clus ONLY",     v2_nocell + grp_omfp,        v2_cats + ["d_fp_clus_20", "d_fp_clus_45", "c_om_clus_20", "c_om_clus_45"]),
    ("G. V2 nocell + bicl12/28 ONLY",      v2_nocell + [c for c in grp_bicl if ("bicl12" in c or "bicl28" in c)], v2_cats),
    ("H. V2 no-clus + nw2d + rare_bio",    v2_noclus + grp_nw2d + grp_bio, v2_noclus_cats),
    ("I. V2 no-60 + nw2d + bio + bicl12",  v2_no60 + grp_nw2d + grp_bio + [c for c in grp_bicl if "bicl12" in c], v2_no60_cats),
]

print("=== DIAGNOSTIC FEATURE-GROUP ABLATION (5F LGBM) ===", flush=True)
best_cols, best_cats, best_v = None, None, 999.0
for name, cols, cats in tests:
    t0 = time.time()
    oof = np.zeros(len(y_tr))
    val = np.zeros(len(y_va))
    its = []
    for f in range(5):
        tr_m, va_m = folds_5 != f, folds_5 == f
        m = lgb.LGBMRegressor(
            n_estimators=2000, learning_rate=0.02, num_leaves=31, max_depth=6,
            min_child_samples=80, subsample=0.78, subsample_freq=1, colsample_bytree=0.42,
            reg_alpha=5.0, reg_lambda=20.0, random_state=42 + f, n_jobs=-1, verbose=-1
        )
        m.fit(X_tr_v3.loc[tr_m, cols], res_tr[tr_m], eval_set=[(X_tr_v3.loc[va_m, cols], res_tr[va_m])],
              categorical_feature=cats, callbacks=[lgb.early_stopping(80, verbose=False)])
        its.append(m.best_iteration_)
        oof[va_m] = base_tr[va_m] + m.predict(X_tr_v3.loc[va_m, cols])
        val += (base_va + m.predict(X_va_v3[cols])) / 5.0
    vsc = rmse(y_va, val)
    print(f"  {name:35s} (it~{int(np.median(its)):4d}): OOF={rmse(y_tr, oof):.5f} | Valid={vsc:.5f} ({time.time()-t0:.1f}s)", flush=True)
    if vsc < best_v:
        best_v, best_cols, best_cats = vsc, cols, cats

# ALSO CHECK: What happens on `H` (cleanest zero-inversion set!) with GPU CatBoost & GPU XGBoost?
print("\n=== QUICK GPU CATBOOST CHECK ON CLEANEST FEATURE SETS (A vs C vs H) ===", flush=True)
for tag, cols, cats in [
    ("CatGPU A (V2 nocell)",          v2_nocell, v2_cats),
    ("CatGPU C (V2 NO clusters!)",    v2_noclus, v2_noclus_cats),
    ("CatGPU H (no-clus+nw2d+bio)",   v2_noclus + grp_nw2d + grp_bio, v2_noclus_cats),
]:
    t0 = time.time()
    oof = np.zeros(len(y_tr))
    val = np.zeros(len(y_va))
    its = []
    for f in range(5):
        tr_m, va_m = folds_5 != f, folds_5 == f
        m = CatBoostRegressor(
            iterations=4000, learning_rate=0.025, depth=6, l2_leaf_reg=16.0,
            random_seed=42 + f, loss_function="RMSE", eval_metric="RMSE",
            cat_features=cats, task_type="GPU", border_count=128, max_ctr_complexity=2, verbose=0
        )
        m.fit(X_tr_v3.loc[tr_m, cols], res_tr[tr_m], eval_set=(X_tr_v3.loc[va_m, cols], res_tr[va_m]),
              early_stopping_rounds=120, verbose=False)
        its.append(m.get_best_iteration())
        oof[va_m] = base_tr[va_m] + m.predict(X_tr_v3.loc[va_m, cols])
        val += (base_va + m.predict(X_va_v3[cols])) / 5.0
    print(f"  {tag:32s} (it~{int(np.median(its)):4d}): OOF={rmse(y_tr, oof):.5f} | Valid={rmse(y_va, val):.5f} ({time.time()-t0:.1f}s)", flush=True)
