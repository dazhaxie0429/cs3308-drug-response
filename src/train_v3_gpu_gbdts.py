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
import xgboost as xgb
from catboost import CatBoostRegressor
from src.utils import load_data, get_known_cell_folds, rmse, save_preds

data = load_data()
y_train = data["train"]["target"].values.astype(np.float64)
y_valid = data["valid"]["target"].values.astype(np.float64)
folds_10 = get_known_cell_folds(data["train"], n_splits=10, seed=42)

X_tr = pd.read_pickle(os.path.join(CACHE_DIR, "X_tr_v3.pkl"))
X_va = pd.read_pickle(os.path.join(CACHE_DIR, "X_va_v3.pkl"))
print(f"Loaded V3 super-features: X_tr={X_tr.shape}, X_va={X_va.shape}", flush=True)

base_tr = X_tr["m_gp3"].values.astype(np.float64)
base_va = X_va["m_gp3"].values.astype(np.float64)
res_tr = y_train - base_tr

# Drop cell_id & noisy cell combo cats per our ablation proof (-0.00131 Valid gain!)
drop_always = ["cell_id", "dclus28_x_cell"]
all_cat_all = ["drug_id", "cell_id", "tissue_id", "d_clus_12", "d_clus_28", "d_clus_60", "d_clus_100",
               "c_clus_12", "c_clus_28", "c_clus_60", "c_clus_100",
               "d_fp_clus_20", "d_fp_clus_45", "c_om_clus_20", "c_om_clus_45",
               "drug_x_tis", "dclus28_x_cell", "drug_x_cclus28"]

# Clean optimal categoricals (NO cell_id!)
cat_clean = ["drug_id", "tissue_id", "d_clus_28", "d_clus_60", "d_clus_100",
             "c_clus_28", "c_clus_60", "c_clus_100", "d_fp_clus_45", "c_om_clus_45"]
cols_nocell = [c for c in X_tr.columns if c not in ["cell_id", "dclus28_x_cell", "drug_x_tis", "drug_x_cclus28",
                                                    "d_clus_12", "c_clus_12", "d_fp_clus_20", "c_om_clus_20"]]
cols_purenum = [c for c in X_tr.columns if c not in all_cat_all]

print(f"cols_nocell={len(cols_nocell)} (cats={len(cat_clean)}), cols_purenum={len(cols_purenum)}", flush=True)


def run_xgb_gpu(name, cols, cats, max_depth=5, min_child=60, colsample=0.40, l2=25.0, l1=5.0,
                lr=0.015, obj="reg:squarederror", direct=False):
    t0 = time.time()
    Xtr_x = X_tr[cols].copy()
    Xva_x = X_va[cols].copy()
    for c in cats:
        Xtr_x[c] = Xtr_x[c].astype("category")
        Xva_x[c] = Xva_x[c].astype("category")
    target = y_train if direct else res_tr
    oof = np.zeros(len(y_train), dtype=np.float64)
    val_10f = np.zeros(len(y_valid), dtype=np.float64)
    best_its = []

    for f in range(10):
        tr_m, va_m = folds_10 != f, folds_10 == f
        m = xgb.XGBRegressor(
            objective=obj, n_estimators=4000, learning_rate=lr, max_depth=max_depth,
            min_child_weight=min_child, subsample=0.78, colsample_bytree=colsample, colsample_bylevel=0.7,
            reg_alpha=l1, reg_lambda=l2, tree_method="hist", device="cuda",
            enable_categorical=len(cats) > 0, max_cat_to_onehot=4, max_cat_threshold=32,
            early_stopping_rounds=100, random_state=42 + f, eval_metric="rmse"
        )
        m.fit(Xtr_x[tr_m], target[tr_m], eval_set=[(Xtr_x[va_m], target[va_m])], verbose=False)
        best_its.append(m.best_iteration)
        p_va = m.predict(Xtr_x[va_m])
        p_v = m.predict(Xva_x)
        oof[va_m] = p_va if direct else base_tr[va_m] + p_va
        val_10f += (p_v if direct else base_va + p_v) / 10.0

    med_it = max(40, int(np.median(best_its) * 1.08))
    val_full = np.zeros(len(y_valid), dtype=np.float64)
    for s in range(3):
        mf = xgb.XGBRegressor(
            objective=obj, n_estimators=med_it, learning_rate=lr, max_depth=max_depth,
            min_child_weight=min_child, subsample=0.78, colsample_bytree=colsample, colsample_bylevel=0.7,
            reg_alpha=l1, reg_lambda=l2, tree_method="hist", device="cuda",
            enable_categorical=len(cats) > 0, max_cat_to_onehot=4, max_cat_threshold=32,
            random_state=300 + s
        )
        mf.fit(Xtr_x, target, verbose=False)
        pv = mf.predict(Xva_x)
        val_full += (pv if direct else base_va + pv) / 3.0

    val_mix = 0.60 * val_10f + 0.40 * val_full
    print(f"  {name:24s} (it~{med_it:4d}): 10F OOF={rmse(y_train, oof):.5f} | Val(10F)={rmse(y_valid, val_10f):.5f} | Val(Full)={rmse(y_valid, val_full):.5f} | Val(Mix)={rmse(y_valid, val_mix):.5f} ({time.time()-t0:.1f}s)", flush=True)
    save_preds(name, oof, val_mix, {"oof": rmse(y_train, oof), "valid": rmse(y_valid, val_mix), "val_10f": rmse(y_valid, val_10f), "val_full": rmse(y_valid, val_full)})
    return oof, val_mix


def run_cat_gpu(name, cols, cats, depth=6, l2=14.0, lr=0.025, iters=5000, loss_fn="RMSE", direct=False):
    t0 = time.time()
    target = y_train if direct else res_tr
    oof = np.zeros(len(y_train), dtype=np.float64)
    val_10f = np.zeros(len(y_valid), dtype=np.float64)
    best_its = []

    for f in range(10):
        tr_m, va_m = folds_10 != f, folds_10 == f
        m = CatBoostRegressor(
            iterations=iters, learning_rate=lr, depth=depth, l2_leaf_reg=l2,
            random_seed=42 + f, loss_function=loss_fn, eval_metric="RMSE",
            cat_features=cats, task_type="GPU", border_count=128,
            max_ctr_complexity=2, verbose=0
        )
        m.fit(X_tr.loc[tr_m, cols], target[tr_m],
              eval_set=(X_tr.loc[va_m, cols], target[va_m]),
              early_stopping_rounds=150, verbose=False)
        best_its.append(m.get_best_iteration())
        p_va = m.predict(X_tr.loc[va_m, cols])
        p_v = m.predict(X_va[cols])
        oof[va_m] = p_va if direct else base_tr[va_m] + p_va
        val_10f += (p_v if direct else base_va + p_v) / 10.0

    med_it = max(50, int(np.median(best_its) * 1.08))
    val_full = np.zeros(len(y_valid), dtype=np.float64)
    for s in range(3):
        mf = CatBoostRegressor(
            iterations=med_it, learning_rate=lr, depth=depth, l2_leaf_reg=l2,
            random_seed=200 + s, loss_function=loss_fn,
            cat_features=cats, task_type="GPU", border_count=128,
            max_ctr_complexity=2, verbose=0
        )
        mf.fit(X_tr[cols], target, verbose=False)
        pv = mf.predict(X_va[cols])
        val_full += (pv if direct else base_va + pv) / 3.0

    val_mix = 0.60 * val_10f + 0.40 * val_full
    print(f"  {name:24s} (it~{med_it:4d}): 10F OOF={rmse(y_train, oof):.5f} | Val(10F)={rmse(y_valid, val_10f):.5f} | Val(Full)={rmse(y_valid, val_full):.5f} | Val(Mix)={rmse(y_valid, val_mix):.5f} ({time.time()-t0:.1f}s)", flush=True)
    save_preds(name, oof, val_mix, {"oof": rmse(y_train, oof), "valid": rmse(y_valid, val_mix), "val_10f": rmse(y_valid, val_10f), "val_full": rmse(y_valid, val_full)})
    return oof, val_mix


print("\n=== PART 1: V3 GPU XGBOOST SUITE (RTX 5060) ===", flush=True)
run_xgb_gpu("v3_xgb_d5_nocell", cols_nocell, cat_clean, max_depth=5, min_child=60, colsample=0.40, l2=25.0, l1=5.0, lr=0.015)
run_xgb_gpu("v3_xgb_d6_nocell", cols_nocell, cat_clean, max_depth=6, min_child=80, colsample=0.35, l2=35.0, l1=8.0, lr=0.015)
run_xgb_gpu("v3_xgb_d4_wide",   cols_nocell, cat_clean, max_depth=4, min_child=50, colsample=0.45, l2=20.0, l1=4.0, lr=0.018)
run_xgb_gpu("v3_xgb_purenum_d5", cols_purenum, [], max_depth=5, min_child=60, colsample=0.40, l2=25.0, l1=5.0, lr=0.015)
run_xgb_gpu("v3_xgb_huber_d5",  cols_nocell, cat_clean, max_depth=5, min_child=60, colsample=0.40, l2=25.0, l1=5.0, lr=0.018, obj="reg:pseudohubererror")

print("\n=== PART 2: V3 GPU CATBOOST SUITE (RTX 5060) ===", flush=True)
run_cat_gpu("v3_cat_d6_nocell",  cols_nocell, cat_clean, depth=6, l2=14.0, lr=0.025, iters=5500)
run_cat_gpu("v3_cat_d7_nocell",  cols_nocell, cat_clean, depth=7, l2=22.0, lr=0.020, iters=5500)
run_cat_gpu("v3_cat_d8_nocell",  cols_nocell, cat_clean, depth=8, l2=32.0, lr=0.018, iters=5000)
run_cat_gpu("v3_cat_purenum_d7", cols_purenum, [],       depth=7, l2=16.0, lr=0.022, iters=5500)
run_cat_gpu("v3_cat_direct_d6",  cols_nocell, cat_clean, depth=6, l2=14.0, lr=0.025, iters=5500, direct=True)
run_cat_gpu("v3_cat_huber_d6",   cols_nocell, cat_clean, depth=6, l2=16.0, lr=0.025, iters=5000, loss_fn="Huber:delta=1.5")
