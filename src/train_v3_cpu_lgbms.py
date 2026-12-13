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
from src.utils import load_data, get_known_cell_folds, rmse, save_preds

data = load_data()
y_train = data["train"]["target"].values.astype(np.float64)
y_valid = data["valid"]["target"].values.astype(np.float64)
folds_10 = get_known_cell_folds(data["train"], n_splits=10, seed=42)

X_tr = pd.read_pickle(os.path.join(CACHE_DIR, "X_tr_v3.pkl"))
X_va = pd.read_pickle(os.path.join(CACHE_DIR, "X_va_v3.pkl"))
base_tr = X_tr["m_gp3"].values.astype(np.float64)
base_va = X_va["m_gp3"].values.astype(np.float64)
res_tr = y_train - base_tr

all_cat_all = ["drug_id", "cell_id", "tissue_id", "d_clus_12", "d_clus_28", "d_clus_60", "d_clus_100",
               "c_clus_12", "c_clus_28", "c_clus_60", "c_clus_100",
               "d_fp_clus_20", "d_fp_clus_45", "c_om_clus_20", "c_om_clus_45",
               "drug_x_tis", "dclus28_x_cell", "drug_x_cclus28"]
cat_clean = ["drug_id", "tissue_id", "d_clus_28", "d_clus_60", "d_clus_100",
             "c_clus_28", "c_clus_60", "c_clus_100", "d_fp_clus_45", "c_om_clus_45"]
cols_nocell = [c for c in X_tr.columns if c not in ["cell_id", "dclus28_x_cell", "drug_x_tis", "drug_x_cclus28",
                                                    "d_clus_12", "c_clus_12", "d_fp_clus_20", "c_om_clus_20"]]
cols_purenum = [c for c in X_tr.columns if c not in all_cat_all]


def run_lgb(name, cols, cats, num_leaves=31, max_depth=6, min_child=80, colsample=0.40,
            l2=20.0, l1=5.0, lr=0.015, extra_trees=False, obj="regression", boosting="gbdt", n_est=3500):
    t0 = time.time()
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
            m.fit(X_tr.loc[tr_m, cols], res_tr[tr_m], categorical_feature=cats if cats else "auto")
            best_its.append(n_est)
        else:
            m.fit(X_tr.loc[tr_m, cols], res_tr[tr_m],
                  eval_set=[(X_tr.loc[va_m, cols], res_tr[va_m])],
                  eval_metric="rmse", categorical_feature=cats if cats else "auto",
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            best_its.append(m.best_iteration_)
        oof[va_m] = base_tr[va_m] + m.predict(X_tr.loc[va_m, cols])
        val_10f += (base_va + m.predict(X_va[cols])) / 10.0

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
        mf.fit(X_tr[cols], res_tr, categorical_feature=cats if cats else "auto")
        val_full += (base_va + mf.predict(X_va[cols])) / float(n_s)

    val_mix = 0.60 * val_10f + 0.40 * val_full
    print(f"  {name:24s} (it~{med_it:4d}): 10F OOF={rmse(y_train, oof):.5f} | Val(10F)={rmse(y_valid, val_10f):.5f} | Val(Full)={rmse(y_valid, val_full):.5f} | Val(Mix)={rmse(y_valid, val_mix):.5f} ({time.time()-t0:.1f}s)", flush=True)
    save_preds(name, oof, val_mix, {"oof": rmse(y_train, oof), "valid": rmse(y_valid, val_mix), "val_10f": rmse(y_valid, val_10f), "val_full": rmse(y_valid, val_full)})
    return oof, val_mix, mf


print("=== V3 CPU LIGHTGBM SUITE (NO cell_id + 2D BICLUSTERS!) ===", flush=True)
_, _, mf1 = run_lgb("v3_lgb_d6_nocell", cols_nocell, cat_clean, num_leaves=31, max_depth=6, min_child=80, colsample=0.38, l2=22.0, l1=5.0, lr=0.015)
imp = pd.Series(mf1.feature_importances_, index=cols_nocell).sort_values(ascending=False)
print("  Top 20 v3_lgb_d6_nocell:", list(imp.head(20).items()), flush=True)

run_lgb("v3_lgb_d7_nocell",     cols_nocell, cat_clean, num_leaves=55, max_depth=7, min_child=90, colsample=0.32, l2=30.0, l1=6.0, lr=0.015)
run_lgb("v3_lgb_et_nocell",     cols_nocell, cat_clean, num_leaves=47, max_depth=7, min_child=60, colsample=0.45, l2=18.0, l1=4.0, lr=0.015, extra_trees=True)
run_lgb("v3_lgb_purenum_d6",    cols_purenum, [],       num_leaves=31, max_depth=6, min_child=70, colsample=0.38, l2=20.0, l1=5.0, lr=0.015)
run_lgb("v3_lgb_huber_nocell",  cols_nocell, cat_clean, num_leaves=31, max_depth=6, min_child=80, colsample=0.38, l2=22.0, l1=5.0, lr=0.018, obj="huber")
run_lgb("v3_lgb_dart_nocell",   cols_nocell, cat_clean, num_leaves=31, max_depth=6, min_child=80, colsample=0.38, l2=22.0, l1=5.0, lr=0.035, boosting="dart", n_est=750)
