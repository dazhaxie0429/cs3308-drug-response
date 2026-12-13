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
import xgboost as xgb
from catboost import CatBoostRegressor
from src.utils import load_data, get_known_cell_folds, rmse, save_preds

data = load_data()
train = data["train"]
valid = data["valid"]
y_train = train["target"].values.astype(np.float64)
y_valid = valid["target"].values.astype(np.float64)
folds_10 = get_known_cell_folds(train, n_splits=10, seed=42)

X_tr = pd.read_pickle(os.path.join(CACHE_DIR, "X_tr_10f.pkl"))
X_va = pd.read_pickle(os.path.join(CACHE_DIR, "X_va_10f.pkl"))
print(f"Loaded super-features: X_tr={X_tr.shape}, X_va={X_va.shape}", flush=True)

base_tr = X_tr["m_gp3"].values.astype(np.float64)
base_va = X_va["m_gp3"].values.astype(np.float64)
res_tr = y_train - base_tr
print(f"Base m_gp3: 10F OOF={rmse(y_train, base_tr):.5f}, Valid={rmse(y_valid, base_va):.5f}", flush=True)

cat_cols = ["drug_id", "cell_id", "tissue_id", "d_clus_12", "d_clus_28", "d_clus_60",
            "c_clus_12", "c_clus_28", "c_clus_60", "drug_x_tis", "dclus28_x_cell", "drug_x_cclus28"]
# Compact cat cols for LGBM/XGB (high-cardinality combo cols can overfit non-ordered GBDTs; keep clean ones)
cat_cols_tree = ["drug_id", "cell_id", "tissue_id", "d_clus_12", "d_clus_28", "d_clus_60",
                 "c_clus_12", "c_clus_28", "c_clus_60"]
num_cols_drop_combo = [c for c in X_tr.columns if c not in ["drug_x_tis", "dclus28_x_cell", "drug_x_cclus28"]]


def run_catboost(name, depth=6, l2=16.0, lr=0.025, iters=4000, grow_policy="SymmetricTree",
                 max_leaves=31, min_data=50, direct=False, use_combo_cats=True, loss_fn="RMSE"):
    t0 = time.time()
    use_cols = list(X_tr.columns) if use_combo_cats else num_cols_drop_combo
    c_cols = cat_cols if use_combo_cats else cat_cols_tree
    target = y_train if direct else res_tr
    oof = np.zeros(len(train), dtype=np.float64)
    val_10f = np.zeros(len(valid), dtype=np.float64)
    best_its = []

    for f in range(10):
        tr_m, va_m = folds_10 != f, folds_10 == f
        kw = dict(
            iterations=iters, learning_rate=lr, depth=depth, l2_leaf_reg=l2,
            random_seed=42 + f, loss_function=loss_fn, eval_metric="RMSE",
            cat_features=c_cols, verbose=0, thread_count=-1,
            grow_policy=grow_policy,
        )
        if grow_policy == "Lossguide":
            kw["max_leaves"] = max_leaves
            kw["min_data_in_leaf"] = min_data
        m = CatBoostRegressor(**kw)
        m.fit(X_tr.loc[tr_m, use_cols], target[tr_m],
              eval_set=(X_tr.loc[va_m, use_cols], target[va_m]),
              early_stopping_rounds=120, verbose=False)
        best_its.append(m.get_best_iteration())
        p_va = m.predict(X_tr.loc[va_m, use_cols])
        p_v = m.predict(X_va[use_cols])
        oof[va_m] = p_va if direct else base_tr[va_m] + p_va
        val_10f += (p_v if direct else base_va + p_v) / 10.0

    med_it = max(50, int(np.median(best_its) * 1.08))
    val_full = np.zeros(len(valid), dtype=np.float64)
    for s in range(2):
        kw = dict(
            iterations=med_it, learning_rate=lr, depth=depth, l2_leaf_reg=l2,
            random_seed=200 + s, loss_function=loss_fn,
            cat_features=c_cols, verbose=0, thread_count=-1,
            grow_policy=grow_policy,
        )
        if grow_policy == "Lossguide":
            kw["max_leaves"] = max_leaves
            kw["min_data_in_leaf"] = min_data
        mf = CatBoostRegressor(**kw)
        mf.fit(X_tr[use_cols], target, verbose=False)
        pv = mf.predict(X_va[use_cols])
        val_full += (pv if direct else base_va + pv) / 2.0

    val_mix = 0.55 * val_10f + 0.45 * val_full
    print(f"  {name:22s} (it~{med_it:4d}): 10F OOF={rmse(y_train, oof):.5f} | Val(10F)={rmse(y_valid, val_10f):.5f} | Val(Full)={rmse(y_valid, val_full):.5f} | Val(Mix)={rmse(y_valid, val_mix):.5f} ({time.time()-t0:.1f}s)", flush=True)
    save_preds(name, oof, val_mix, {"oof": rmse(y_train, oof), "valid": rmse(y_valid, val_mix), "val_10f": rmse(y_valid, val_10f), "val_full": rmse(y_valid, val_full)})
    return oof, val_mix


def run_lgbm(name, num_leaves=31, max_depth=6, min_child=80, colsample=0.45, l2=20.0, l1=5.0,
             lr=0.015, extra_trees=False, direct=False, obj="regression"):
    t0 = time.time()
    use_cols = num_cols_drop_combo
    target = y_train if direct else res_tr
    oof = np.zeros(len(train), dtype=np.float64)
    val_10f = np.zeros(len(valid), dtype=np.float64)
    best_its = []

    for f in range(10):
        tr_m, va_m = folds_10 != f, folds_10 == f
        m = lgb.LGBMRegressor(
            objective=obj, n_estimators=3000, learning_rate=lr, num_leaves=num_leaves,
            max_depth=max_depth, min_child_samples=min_child, subsample=0.78, subsample_freq=1,
            colsample_bytree=colsample, reg_alpha=l1, reg_lambda=l2, extra_trees=extra_trees,
            random_state=42 + f, n_jobs=-1, verbose=-1
        )
        m.fit(X_tr.loc[tr_m, use_cols], target[tr_m],
              eval_set=[(X_tr.loc[va_m, use_cols], target[va_m])],
              eval_metric="rmse", categorical_feature=cat_cols_tree,
              callbacks=[lgb.early_stopping(100, verbose=False)])
        best_its.append(m.best_iteration_)
        p_va = m.predict(X_tr.loc[va_m, use_cols])
        p_v = m.predict(X_va[use_cols])
        oof[va_m] = p_va if direct else base_tr[va_m] + p_va
        val_10f += (p_v if direct else base_va + p_v) / 10.0

    med_it = max(30, int(np.median(best_its) * 1.08))
    val_full = np.zeros(len(valid), dtype=np.float64)
    for s in range(3):
        mf = lgb.LGBMRegressor(
            objective=obj, n_estimators=med_it, learning_rate=lr, num_leaves=num_leaves,
            max_depth=max_depth, min_child_samples=min_child, subsample=0.78, subsample_freq=1,
            colsample_bytree=colsample, reg_alpha=l1, reg_lambda=l2, extra_trees=extra_trees,
            random_state=100 + s, n_jobs=-1, verbose=-1
        )
        mf.fit(X_tr[use_cols], target, categorical_feature=cat_cols_tree)
        pv = mf.predict(X_va[use_cols])
        val_full += (pv if direct else base_va + pv) / 3.0

    val_mix = 0.55 * val_10f + 0.45 * val_full
    print(f"  {name:22s} (it~{med_it:4d}): 10F OOF={rmse(y_train, oof):.5f} | Val(10F)={rmse(y_valid, val_10f):.5f} | Val(Full)={rmse(y_valid, val_full):.5f} | Val(Mix)={rmse(y_valid, val_mix):.5f} ({time.time()-t0:.1f}s)", flush=True)
    save_preds(name, oof, val_mix, {"oof": rmse(y_train, oof), "valid": rmse(y_valid, val_mix), "val_10f": rmse(y_valid, val_10f), "val_full": rmse(y_valid, val_full)})
    return oof, val_mix, mf


def run_xgboost(name, max_depth=5, min_child=60, colsample=0.45, l2=25.0, l1=6.0, lr=0.015, direct=False):
    t0 = time.time()
    use_cols = num_cols_drop_combo
    Xtr_x = X_tr[use_cols].copy()
    Xva_x = X_va[use_cols].copy()
    for c in cat_cols_tree:
        Xtr_x[c] = Xtr_x[c].astype("category")
        Xva_x[c] = Xva_x[c].astype("category")
    target = y_train if direct else res_tr
    oof = np.zeros(len(train), dtype=np.float64)
    val_10f = np.zeros(len(valid), dtype=np.float64)
    best_its = []

    for f in range(10):
        tr_m, va_m = folds_10 != f, folds_10 == f
        m = xgb.XGBRegressor(
            n_estimators=3000, learning_rate=lr, max_depth=max_depth, min_child_weight=min_child,
            subsample=0.78, colsample_bytree=colsample, colsample_bylevel=0.7,
            reg_alpha=l1, reg_lambda=l2, tree_method="hist", enable_categorical=True,
            max_cat_to_onehot=4, early_stopping_rounds=100, random_state=42 + f, n_jobs=-1, eval_metric="rmse"
        )
        m.fit(Xtr_x[tr_m], target[tr_m], eval_set=[(Xtr_x[va_m], target[va_m])], verbose=False)
        best_its.append(m.best_iteration)
        p_va = m.predict(Xtr_x[va_m])
        p_v = m.predict(Xva_x)
        oof[va_m] = p_va if direct else base_tr[va_m] + p_va
        val_10f += (p_v if direct else base_va + p_v) / 10.0

    med_it = max(30, int(np.median(best_its) * 1.08))
    val_full = np.zeros(len(valid), dtype=np.float64)
    for s in range(2):
        mf = xgb.XGBRegressor(
            n_estimators=med_it, learning_rate=lr, max_depth=max_depth, min_child_weight=min_child,
            subsample=0.78, colsample_bytree=colsample, colsample_bylevel=0.7,
            reg_alpha=l1, reg_lambda=l2, tree_method="hist", enable_categorical=True,
            max_cat_to_onehot=4, random_state=300 + s, n_jobs=-1
        )
        mf.fit(Xtr_x, target, verbose=False)
        pv = mf.predict(Xva_x)
        val_full += (pv if direct else base_va + pv) / 2.0

    val_mix = 0.55 * val_10f + 0.45 * val_full
    print(f"  {name:22s} (it~{med_it:4d}): 10F OOF={rmse(y_train, oof):.5f} | Val(10F)={rmse(y_valid, val_10f):.5f} | Val(Full)={rmse(y_valid, val_full):.5f} | Val(Mix)={rmse(y_valid, val_mix):.5f} ({time.time()-t0:.1f}s)", flush=True)
    save_preds(name, oof, val_mix, {"oof": rmse(y_train, oof), "valid": rmse(y_valid, val_mix), "val_10f": rmse(y_valid, val_10f), "val_full": rmse(y_valid, val_full)})
    return oof, val_mix


print("\n=== RUNNING V2 10-FOLD GBDT MEGA-SUITE ===", flush=True)
o_l1, v_l1, mf_l1 = run_lgbm("v2_lgb_d6", num_leaves=31, max_depth=6, min_child=80, colsample=0.45, l2=20.0, l1=5.0, lr=0.015)
imp = pd.Series(mf_l1.feature_importances_, index=num_cols_drop_combo).sort_values(ascending=False)
print("  Top 20 v2_lgb_d6 features:", list(imp.head(20).items()), flush=True)

o_l2, v_l2, _ = run_lgbm("v2_lgb_extratrees", num_leaves=47, max_depth=7, min_child=60, colsample=0.50, l2=18.0, l1=4.0, lr=0.015, extra_trees=True)
o_l3, v_l3, _ = run_lgbm("v2_lgb_huber", num_leaves=31, max_depth=6, min_child=80, colsample=0.45, l2=20.0, l1=5.0, lr=0.018, obj="huber")

o_x1, v_x1 = run_xgboost("v2_xgb_d5", max_depth=5, min_child=60, colsample=0.45, l2=25.0, l1=6.0, lr=0.015)
o_x2, v_x2 = run_xgboost("v2_xgb_d6", max_depth=6, min_child=80, colsample=0.40, l2=35.0, l1=8.0, lr=0.015)

o_c1, v_c1 = run_catboost("v2_cat_d6", depth=6, l2=14.0, lr=0.025, iters=4500, use_combo_cats=True)
o_c2, v_c2 = run_catboost("v2_cat_d7", depth=7, l2=22.0, lr=0.020, iters=4500, use_combo_cats=True)
o_c3, v_c3 = run_catboost("v2_cat_lossguide", depth=8, l2=18.0, lr=0.020, iters=3500, grow_policy="Lossguide", max_leaves=31, min_data=60, use_combo_cats=True)
o_c4, v_c4 = run_catboost("v2_cat_direct_d6", depth=6, l2=14.0, lr=0.025, iters=4500, direct=True, use_combo_cats=True)

# Print quick equal & ridge blend summary of V2 GBDT suite!
O_all = np.column_stack([o_l1, o_l2, o_l3, o_x1, o_x2, o_c1, o_c2, o_c3, o_c4])
V_all = np.column_stack([v_l1, v_l2, v_l3, v_x1, v_x2, v_c1, v_c2, v_c3, v_c4])
print(f"\nEqual blend of 9 V2 GBDTs: 10F OOF={rmse(y_train, O_all.mean(1)):.5f}, Valid={rmse(y_valid, V_all.mean(1)):.5f}", flush=True)
