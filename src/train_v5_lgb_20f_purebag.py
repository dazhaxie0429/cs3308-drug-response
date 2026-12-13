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
from src.utils import load_data, rmse, save_preds

data = load_data()
y_tr = data["train"]["target"].values.astype(np.float64)
y_va = data["valid"]["target"].values.astype(np.float64)
folds_20 = np.load(os.path.join(CACHE_DIR, "folds_20.npy"))

X_tr = pd.read_pickle(os.path.join(CACHE_DIR, "X_tr_v5_20f.pkl"))
X_va = pd.read_pickle(os.path.join(CACHE_DIR, "X_va_v5_20f.pkl"))
cols = list(X_tr.columns)
cats = ["drug_id", "tissue_id"]

bases = {
    "irls4":  (X_tr["irls_st4_p3"].values.astype(np.float64), X_va["irls_st4_p3"].values.astype(np.float64)),
    "2dkron": (X_tr["m_gp3_2dkron"].values.astype(np.float64), X_va["m_gp3_2dkron"].values.astype(np.float64)),
    "blend":  (
        0.45 * X_tr["irls_st4_p3"].values.astype(np.float64) + 0.35 * X_tr["m_gp3_2dkron"].values.astype(np.float64) + 0.20 * X_tr["cop4_mean_s085"].values.astype(np.float64),
        0.45 * X_va["irls_st4_p3"].values.astype(np.float64) + 0.35 * X_va["m_gp3_2dkron"].values.astype(np.float64) + 0.20 * X_va["cop4_mean_s085"].values.astype(np.float64),
    ),
}


def run_pure20f(name, base_key, num_leaves=55, max_depth=7, min_child=85, colsample=0.28,
                l2=35.0, l1=7.0, lr=0.015, extra_trees=False, n_seeds=2):
    t0 = time.time()
    b_tr, b_va = bases[base_key]
    target = y_tr - b_tr
    oof = np.zeros(len(y_tr), dtype=np.float64)
    val_20f = np.zeros(len(y_va), dtype=np.float64)
    best_its = []
    for f in range(20):
        tr_m, va_m = folds_20 != f, folds_20 == f
        for s in range(n_seeds):
            m = lgb.LGBMRegressor(
                n_estimators=4500, learning_rate=lr, num_leaves=num_leaves, max_depth=max_depth,
                min_child_samples=min_child, subsample=0.78, subsample_freq=1, colsample_bytree=colsample,
                reg_alpha=l1, reg_lambda=l2, extra_trees=extra_trees,
                random_state=1000 + f * 17 + s * 197, n_jobs=6, verbose=-1
            )
            m.fit(X_tr.loc[tr_m, cols], target[tr_m], eval_set=[(X_tr.loc[va_m, cols], target[va_m])],
                  eval_metric="rmse", categorical_feature=cats, callbacks=[lgb.early_stopping(100, verbose=False)])
            best_its.append(m.best_iteration_)
            oof[va_m] += (b_tr[va_m] + m.predict(X_tr.loc[va_m, cols])) / n_seeds
            val_20f += (b_va + m.predict(X_va[cols])) / (20.0 * n_seeds)
    print(f"  {name:26s} (20Fx{n_seeds}s, it~{int(np.median(best_its)):4d}): OOF={rmse(y_tr, oof):.5f} | Val(Pure20F)={rmse(y_va, val_20f):.5f} ({time.time()-t0:.1f}s)", flush=True)
    save_preds(name, oof, val_20f, {"oof": rmse(y_tr, oof), "valid": rmse(y_va, val_20f)})


print("=== TRAINING PURE 20-FOLD MULTI-SEED BAGGED V5 LIGHTGBM CHAMPIONS (ZERO FULL-RETRAIN DILUTION!) ===", flush=True)
run_pure20f("v5_lgb_p20_irls_2s",   "irls4",  num_leaves=55, max_depth=7, min_child=85, colsample=0.28, l2=35.0, l1=7.0, lr=0.015, n_seeds=2)
run_pure20f("v5_lgb_p20_2dkron_2s", "2dkron", num_leaves=47, max_depth=7, min_child=85, colsample=0.30, l2=32.0, l1=6.0, lr=0.015, n_seeds=2)
run_pure20f("v5_lgb_p20_et_2s",     "blend",  num_leaves=63, max_depth=8, min_child=65, colsample=0.38, l2=22.0, l1=5.0, lr=0.015, extra_trees=True, n_seeds=2)
