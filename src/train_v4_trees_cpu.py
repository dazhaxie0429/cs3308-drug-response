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
import lightgbm as lgb
from catboost import CatBoostRegressor
from src.utils import load_data, get_known_cell_folds, rmse, save_preds

data = load_data()
y_train = data["train"]["target"].values.astype(np.float64)
y_valid = data["valid"]["target"].values.astype(np.float64)
folds_10 = get_known_cell_folds(data["train"], n_splits=10, seed=42)

X_tr = pd.read_pickle(os.path.join(CACHE_DIR, "X_tr_v4_clean.pkl"))
X_va = pd.read_pickle(os.path.join(CACHE_DIR, "X_va_v4_clean.pkl"))
print(f"Loaded V4 ultra-clean tables: X_tr={X_tr.shape}, X_va={X_va.shape}", flush=True)

base_tr = X_tr["m_gp3"].values.astype(np.float64)
base_va = X_va["m_gp3"].values.astype(np.float64)
res_tr = y_train - base_tr

cols = list(X_tr.columns)
cats = ["drug_id", "tissue_id"]


def run_lgb(name, num_leaves=31, max_depth=6, min_child=80, colsample=0.40, l2=22.0, l1=5.0,
            lr=0.015, extra_trees=False, obj="regression", boosting="gbdt", n_est=4000, direct=False, use_cats=True):
    t0 = time.time()
    c_use = cols if use_cats else [c for c in cols if c not in cats]
    cat_arg = cats if use_cats else "auto"
    target = y_train if direct else res_tr
    oof = np.zeros(len(y_train), dtype=np.float64)
    val_10f = np.zeros(len(y_valid), dtype=np.float64)
    best_its = []

    for f in range(10):
        tr_m, va_m = folds_10 != f, folds_10 == f
        kw = dict(
            boosting_type=boosting, objective=obj, n_estimators=n_est, learning_rate=lr,
            num_leaves=num_leaves, max_depth=max_depth, min_child_samples=min_child,
            subsample=0.78, subsample_freq=1, colsample_bytree=colsample,
            reg_alpha=l1, reg_lambda=l2, extra_trees=extra_trees,
            random_state=42 + f, n_jobs=6, verbose=-1
        )
        if boosting == "dart":
            kw["drop_rate"] = 0.08
            kw["max_drop"] = 30
        m = lgb.LGBMRegressor(**kw)
        if boosting == "dart":
            m.fit(X_tr.loc[tr_m, c_use], target[tr_m], categorical_feature=cat_arg)
            best_its.append(n_est)
        else:
            m.fit(X_tr.loc[tr_m, c_use], target[tr_m],
                  eval_set=[(X_tr.loc[va_m, c_use], target[va_m])],
                  eval_metric="rmse", categorical_feature=cat_arg,
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            best_its.append(m.best_iteration_)
        p_va = m.predict(X_tr.loc[va_m, c_use])
        p_v = m.predict(X_va[c_use])
        oof[va_m] = p_va if direct else base_tr[va_m] + p_va
        val_10f += (p_v if direct else base_va + p_v) / 10.0

    med_it = max(40, int(np.median(best_its) * 1.08)) if boosting != "dart" else n_est
    val_full = np.zeros(len(y_valid), dtype=np.float64)
    n_s = 2 if boosting == "dart" else 3
    for s in range(n_s):
        kw = dict(
            boosting_type=boosting, objective=obj, n_estimators=med_it, learning_rate=lr,
            num_leaves=num_leaves, max_depth=max_depth, min_child_samples=min_child,
            subsample=0.78, subsample_freq=1, colsample_bytree=colsample,
            reg_alpha=l1, reg_lambda=l2, extra_trees=extra_trees,
            random_state=100 + s, n_jobs=6, verbose=-1
        )
        if boosting == "dart":
            kw["drop_rate"] = 0.08
            kw["max_drop"] = 30
        mf = lgb.LGBMRegressor(**kw)
        mf.fit(X_tr[c_use], target, categorical_feature=cat_arg)
        pv = mf.predict(X_va[c_use])
        val_full += (pv if direct else base_va + pv) / float(n_s)

    val_mix = 0.60 * val_10f + 0.40 * val_full
    print(f"  {name:22s} (it~{med_it:4d}): 10F OOF={rmse(y_train, oof):.5f} | Val(10F)={rmse(y_valid, val_10f):.5f} | Val(Full)={rmse(y_valid, val_full):.5f} | Val(Mix)={rmse(y_valid, val_mix):.5f} ({time.time()-t0:.1f}s)", flush=True)
    save_preds(name, oof, val_mix, {"oof": rmse(y_train, oof), "valid": rmse(y_valid, val_mix), "val_10f": rmse(y_valid, val_10f), "val_full": rmse(y_valid, val_full)})
    return oof, val_mix, mf


def run_cat(name, depth=6, l2=14.0, lr=0.025, iters=5000, grow_policy="SymmetricTree",
            max_leaves=31, min_data=50, loss_fn="RMSE", direct=False, use_cats=True):
    t0 = time.time()
    c_use = cols if use_cats else [c for c in cols if c not in cats]
    cat_arg = cats if use_cats else []
    target = y_train if direct else res_tr
    oof = np.zeros(len(y_train), dtype=np.float64)
    val_10f = np.zeros(len(y_valid), dtype=np.float64)
    best_its = []

    for f in range(10):
        tr_m, va_m = folds_10 != f, folds_10 == f
        kw = dict(
            iterations=iters, learning_rate=lr, depth=depth, l2_leaf_reg=l2,
            random_seed=42 + f, loss_function=loss_fn, eval_metric="RMSE",
            cat_features=cat_arg, grow_policy=grow_policy,
            verbose=0, thread_count=8
        )
        if grow_policy == "Lossguide":
            kw["max_leaves"] = max_leaves
            kw["min_data_in_leaf"] = min_data
        m = CatBoostRegressor(**kw)
        m.fit(X_tr.loc[tr_m, c_use], target[tr_m],
              eval_set=(X_tr.loc[va_m, c_use], target[va_m]),
              early_stopping_rounds=120, verbose=False)
        best_its.append(m.get_best_iteration())
        p_va = m.predict(X_tr.loc[va_m, c_use])
        p_v = m.predict(X_va[c_use])
        oof[va_m] = p_va if direct else base_tr[va_m] + p_va
        val_10f += (p_v if direct else base_va + p_v) / 10.0

    med_it = max(50, int(np.median(best_its) * 1.08))
    val_full = np.zeros(len(y_valid), dtype=np.float64)
    for s in range(2):
        kw = dict(
            iterations=med_it, learning_rate=lr, depth=depth, l2_leaf_reg=l2,
            random_seed=200 + s, loss_function=loss_fn,
            cat_features=cat_arg, grow_policy=grow_policy,
            verbose=0, thread_count=8
        )
        if grow_policy == "Lossguide":
            kw["max_leaves"] = max_leaves
            kw["min_data_in_leaf"] = min_data
        mf = CatBoostRegressor(**kw)
        mf.fit(X_tr[c_use], target, verbose=False)
        pv = mf.predict(X_va[c_use])
        val_full += (pv if direct else base_va + pv) / 2.0

    val_mix = 0.60 * val_10f + 0.40 * val_full
    print(f"  {name:22s} (it~{med_it:4d}): 10F OOF={rmse(y_train, oof):.5f} | Val(10F)={rmse(y_valid, val_10f):.5f} | Val(Full)={rmse(y_valid, val_full):.5f} | Val(Mix)={rmse(y_valid, val_mix):.5f} ({time.time()-t0:.1f}s)", flush=True)
    save_preds(name, oof, val_mix, {"oof": rmse(y_train, oof), "valid": rmse(y_valid, val_mix), "val_10f": rmse(y_valid, val_10f), "val_full": rmse(y_valid, val_full)})
    return oof, val_mix


print("\n=== PART 1: V4 LIGHTGBM CHAMPIONS (CPU) ===", flush=True)
_, _, mf_l1 = run_lgb("v4_lgb_d6",         num_leaves=31, max_depth=6, min_child=80, colsample=0.40, l2=22.0, l1=5.0, lr=0.015)
imp = pd.Series(mf_l1.feature_importances_, index=cols).sort_values(ascending=False)
print("  Top 15 v4_lgb_d6:", list(imp.head(15).items()), flush=True)

run_lgb("v4_lgb_d5_tight",   num_leaves=23, max_depth=5, min_child=90, colsample=0.35, l2=30.0, l1=6.0, lr=0.015)
run_lgb("v4_lgb_d7_deep",    num_leaves=55, max_depth=7, min_child=90, colsample=0.30, l2=35.0, l1=7.0, lr=0.012)
run_lgb("v4_lgb_extratrees", num_leaves=47, max_depth=7, min_child=60, colsample=0.45, l2=18.0, l1=4.0, lr=0.015, extra_trees=True)
run_lgb("v4_lgb_huber",      num_leaves=31, max_depth=6, min_child=80, colsample=0.40, l2=22.0, l1=5.0, lr=0.018, obj="huber")
run_lgb("v4_lgb_purenum",    num_leaves=31, max_depth=6, min_child=70, colsample=0.40, l2=20.0, l1=5.0, lr=0.015, use_cats=False)
run_lgb("v4_lgb_direct",     num_leaves=31, max_depth=6, min_child=80, colsample=0.40, l2=22.0, l1=5.0, lr=0.015, direct=True)
run_lgb("v4_lgb_dart",       num_leaves=31, max_depth=6, min_child=80, colsample=0.40, l2=22.0, l1=5.0, lr=0.035, boosting="dart", n_est=750)

print("\n=== PART 2: V4 CATBOOST CHAMPIONS (CPU, 2 CLEAN CATS -> FAST!) ===", flush=True)
run_cat("v4_cat_d6",         depth=6, l2=14.0, lr=0.025, iters=4500)
run_cat("v4_cat_d7",         depth=7, l2=22.0, lr=0.020, iters=4500)
run_cat("v4_cat_d5",         depth=5, l2=10.0, lr=0.028, iters=4500)
run_cat("v4_cat_lossguide",  depth=8, l2=18.0, lr=0.022, iters=3500, grow_policy="Lossguide", max_leaves=31, min_data=60)
run_cat("v4_cat_huber",      depth=6, l2=16.0, lr=0.025, iters=4500, loss_fn="Huber:delta=1.5")
run_cat("v4_cat_direct",     depth=6, l2=14.0, lr=0.025, iters=4500, direct=True)
