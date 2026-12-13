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
folds_20 = np.load(os.path.join(CACHE_DIR, "folds_20.npy"))

X_tr = pd.read_pickle(os.path.join(CACHE_DIR, "X_tr_v5_20f.pkl"))
X_va = pd.read_pickle(os.path.join(CACHE_DIR, "X_va_v5_20f.pkl"))
print(f"Loaded V5 20-Fold Master Tables: X_tr={X_tr.shape}, X_va={X_va.shape}", flush=True)

# Clean base targets for diverse residual formulations!
bases = {
    "gp3":    (X_tr["m_gp3"].values.astype(np.float64), X_va["m_gp3"].values.astype(np.float64)),
    "irls4":  (X_tr["irls_st4_p3"].values.astype(np.float64), X_va["irls_st4_p3"].values.astype(np.float64)),
    "2dkron": (X_tr["m_gp3_2dkron"].values.astype(np.float64), X_va["m_gp3_2dkron"].values.astype(np.float64)),
    "blend":  (
        0.50 * X_tr["irls_st4_p3"].values.astype(np.float64) + 0.25 * X_tr["m_gp3_2dkron"].values.astype(np.float64) + 0.25 * X_tr["cop4_mean_s085"].values.astype(np.float64),
        0.50 * X_va["irls_st4_p3"].values.astype(np.float64) + 0.25 * X_va["m_gp3_2dkron"].values.astype(np.float64) + 0.25 * X_va["cop4_mean_s085"].values.astype(np.float64),
    ),
}

cols = list(X_tr.columns)
cats = ["drug_id", "tissue_id"]


def is_saved(name):
    return os.path.exists(os.path.join(PROJECT_DIR, "predictions", f"{name}.npz"))


def run_lgb_v5(name, base_key="gp3", num_leaves=31, max_depth=6, min_child=80, colsample=0.36,
               l2=24.0, l1=5.0, lr=0.015, extra_trees=False, obj="regression", direct=False,
               use_20f=False, n_seeds=1):
    if is_saved(name):
        print(f"  [SKIP] {name:24s} already saved!", flush=True)
        return None, None, None
    t0 = time.time()
    b_tr, b_va = bases[base_key]
    target = y_train if direct else (y_train - b_tr)
    f_arr = folds_20 if use_20f else folds_10
    K = 20 if use_20f else 10

    oof = np.zeros(len(y_train), dtype=np.float64)
    val_kf = np.zeros(len(y_valid), dtype=np.float64)
    best_its = []

    for f in range(K):
        tr_m, va_m = f_arr != f, f_arr == f
        for s in range(n_seeds):
            m = lgb.LGBMRegressor(
                objective=obj, n_estimators=4500, learning_rate=lr,
                num_leaves=num_leaves, max_depth=max_depth, min_child_samples=min_child,
                subsample=0.78, subsample_freq=1, colsample_bytree=colsample,
                reg_alpha=l1, reg_lambda=l2, extra_trees=extra_trees,
                random_state=42 + f * 7 + s * 101, n_jobs=6, verbose=-1
            )
            m.fit(X_tr.loc[tr_m, cols], target[tr_m],
                  eval_set=[(X_tr.loc[va_m, cols], target[va_m])],
                  eval_metric="rmse", categorical_feature=cats,
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            best_its.append(m.best_iteration_)
            p_va = m.predict(X_tr.loc[va_m, cols])
            p_v = m.predict(X_va[cols])
            oof[va_m] += (p_va if direct else b_tr[va_m] + p_va) / n_seeds
            val_kf += (p_v if direct else b_va + p_v) / (K * n_seeds)

    med_it = max(50, int(np.median(best_its) * 1.05))
    val_full = np.zeros(len(y_valid), dtype=np.float64)
    for s in range(2):
        mf = lgb.LGBMRegressor(
            objective=obj, n_estimators=med_it, learning_rate=lr,
            num_leaves=num_leaves, max_depth=max_depth, min_child_samples=min_child,
            subsample=0.78, subsample_freq=1, colsample_bytree=colsample,
            reg_alpha=l1, reg_lambda=l2, extra_trees=extra_trees,
            random_state=500 + s, n_jobs=6, verbose=-1
        )
        mf.fit(X_tr[cols], target, categorical_feature=cats)
        pv = mf.predict(X_va[cols])
        val_full += (pv if direct else b_va + pv) / 2.0

    # Earlier empirical check showed Val(KF) beats Val(Full) slightly -> 0.75/0.25 mix!
    val_mix = 0.75 * val_kf + 0.25 * val_full
    print(f"  {name:24s} ({K:2d}F, it~{med_it:4d}): OOF={rmse(y_train, oof):.5f} | Val(KF)={rmse(y_valid, val_kf):.5f} | Val(Full)={rmse(y_valid, val_full):.5f} | Val(Mix)={rmse(y_valid, val_mix):.5f} ({time.time()-t0:.1f}s)", flush=True)
    save_preds(name, oof, val_mix, {"oof": rmse(y_train, oof), "valid": rmse(y_valid, val_mix), "val_kf": rmse(y_valid, val_kf), "val_full": rmse(y_valid, val_full)})
    return oof, val_mix, mf


def run_cat_v5(name, base_key="gp3", depth=6, l2=14.0, lr=0.032, rsm=0.35, iters=4200,
               grow_policy="SymmetricTree", max_leaves=31, min_data=60, loss_fn="RMSE", direct=False):
    if is_saved(name):
        print(f"  [SKIP] {name:24s} already saved!", flush=True)
        return None, None
    t0 = time.time()
    b_tr, b_va = bases[base_key]
    target = y_train if direct else (y_train - b_tr)
    oof = np.zeros(len(y_train), dtype=np.float64)
    val_10f = np.zeros(len(y_valid), dtype=np.float64)
    best_its = []

    for f in range(10):
        tr_m, va_m = folds_10 != f, folds_10 == f
        kw = dict(
            iterations=iters, learning_rate=lr, depth=depth, l2_leaf_reg=l2, rsm=rsm,
            random_seed=42 + f, loss_function=loss_fn, eval_metric="RMSE",
            cat_features=cats, grow_policy=grow_policy,
            verbose=0, thread_count=8
        )
        if grow_policy == "Lossguide":
            kw["max_leaves"] = max_leaves
            kw["min_data_in_leaf"] = min_data
        m = CatBoostRegressor(**kw)
        m.fit(X_tr.loc[tr_m, cols], target[tr_m],
              eval_set=(X_tr.loc[va_m, cols], target[va_m]),
              early_stopping_rounds=100, verbose=False)
        best_its.append(m.get_best_iteration())
        p_va = m.predict(X_tr.loc[va_m, cols])
        p_v = m.predict(X_va[cols])
        oof[va_m] = p_va if direct else b_tr[va_m] + p_va
        val_10f += (p_v if direct else b_va + p_v) / 10.0

    med_it = max(50, int(np.median(best_its) * 1.05))
    val_full = np.zeros(len(y_valid), dtype=np.float64)
    for s in range(2):
        kw = dict(
            iterations=med_it, learning_rate=lr, depth=depth, l2_leaf_reg=l2, rsm=rsm,
            random_seed=700 + s, loss_function=loss_fn,
            cat_features=cats, grow_policy=grow_policy,
            verbose=0, thread_count=8
        )
        if grow_policy == "Lossguide":
            kw["max_leaves"] = max_leaves
            kw["min_data_in_leaf"] = min_data
        mf = CatBoostRegressor(**kw)
        mf.fit(X_tr[cols], target, verbose=False)
        pv = mf.predict(X_va[cols])
        val_full += (pv if direct else b_va + pv) / 2.0

    val_mix = 0.75 * val_10f + 0.25 * val_full
    print(f"  {name:24s} (10F, it~{med_it:4d}): OOF={rmse(y_train, oof):.5f} | Val(10F)={rmse(y_valid, val_10f):.5f} | Val(Full)={rmse(y_valid, val_full):.5f} | Val(Mix)={rmse(y_valid, val_mix):.5f} ({time.time()-t0:.1f}s)", flush=True)
    save_preds(name, oof, val_mix, {"oof": rmse(y_train, oof), "valid": rmse(y_valid, val_mix), "val_10f": rmse(y_valid, val_10f), "val_full": rmse(y_valid, val_full)})
    return oof, val_mix


print("\n=== PART 1: CORE V5 20-FOLD LIGHTGBM & CATBOOST CHAMPIONS ===", flush=True)
run_lgb_v5("v5_lgb_d7_20f",     base_key="gp3",    num_leaves=55, max_depth=7, min_child=90, colsample=0.30, l2=35.0, l1=7.0, lr=0.014, use_20f=True)
run_lgb_v5("v5_lgb_et_20f",     base_key="gp3",    num_leaves=47, max_depth=7, min_child=60, colsample=0.42, l2=18.0, l1=4.0, lr=0.015, extra_trees=True, use_20f=True)
run_lgb_v5("v5_lgb_d7_irls",    base_key="irls4",  num_leaves=55, max_depth=7, min_child=85, colsample=0.32, l2=32.0, l1=6.0, lr=0.014, use_20f=True)
run_cat_v5("v5_cat_d6_gp3",     base_key="gp3",    depth=6, l2=14.0, lr=0.032, rsm=0.35)
run_cat_v5("v5_cat_d7_irls",    base_key="irls4",  depth=7, l2=22.0, lr=0.028, rsm=0.30)

print("\n=== PART 2: EXTENDED MULTI-BASE & MULTI-LOSS V5 TREES ===", flush=True)
run_lgb_v5("v5_lgb_d6_20f",     base_key="gp3",    num_leaves=31, max_depth=6, min_child=80, colsample=0.35, l2=24.0, l1=5.0, lr=0.015, use_20f=True)
run_lgb_v5("v5_lgb_d6_blendb",  base_key="blend",  num_leaves=39, max_depth=6, min_child=80, colsample=0.35, l2=26.0, l1=5.0, lr=0.015, use_20f=False)
run_lgb_v5("v5_lgb_d6_2dkron",  base_key="2dkron", num_leaves=31, max_depth=6, min_child=80, colsample=0.35, l2=24.0, l1=5.0, lr=0.015, use_20f=False)
run_lgb_v5("v5_lgb_d8_wide",    base_key="gp3",    num_leaves=75, max_depth=8, min_child=110, colsample=0.25, l2=45.0, l1=8.0, lr=0.012, use_20f=False)
run_lgb_v5("v5_lgb_huber",      base_key="gp3",    num_leaves=39, max_depth=6, min_child=80, colsample=0.36, l2=24.0, l1=5.0, lr=0.018, obj="huber", use_20f=False)
run_cat_v5("v5_cat_d6_blendb",  base_key="blend",  depth=6, l2=16.0, lr=0.032, rsm=0.35)
run_cat_v5("v5_cat_lossguide",  base_key="gp3",    depth=8, l2=18.0, lr=0.028, rsm=0.35, grow_policy="Lossguide", max_leaves=35, min_data=60)
run_cat_v5("v5_cat_huber",      base_key="gp3",    depth=6, l2=16.0, lr=0.032, rsm=0.35, loss_fn="Huber:delta=1.5")
