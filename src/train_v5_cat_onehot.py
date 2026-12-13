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
from catboost import CatBoostRegressor
from src.utils import load_data, get_known_cell_folds, rmse, save_preds

data = load_data()
y_train = data["train"]["target"].values.astype(np.float64)
y_valid = data["valid"]["target"].values.astype(np.float64)
folds_10 = get_known_cell_folds(data["train"], n_splits=10, seed=42)
folds_20 = np.load(os.path.join(CACHE_DIR, "folds_20.npy"))

X_tr = pd.read_pickle(os.path.join(CACHE_DIR, "X_tr_v5_20f.pkl"))
X_va = pd.read_pickle(os.path.join(CACHE_DIR, "X_va_v5_20f.pkl"))
cols = list(X_tr.columns)
cats = ["drug_id", "tissue_id"]

bases = {
    "gp3":   (X_tr["m_gp3"].values.astype(np.float64), X_va["m_gp3"].values.astype(np.float64)),
    "irls4": (X_tr["irls_st4_p3"].values.astype(np.float64), X_va["irls_st4_p3"].values.astype(np.float64)),
}


def run_cat_oh(name, base_key="gp3", depth=6, l2=14.0, lr=0.035, rsm=0.30, iters=3800,
               grow_policy="SymmetricTree", max_leaves=35, min_data=60, use_20f=False):
    if os.path.exists(os.path.join(PROJECT_DIR, "predictions", f"{name}.npz")):
        print(f"  [SKIP] {name} already saved!", flush=True)
        return
    t0 = time.time()
    b_tr, b_va = bases[base_key]
    target = y_train - b_tr
    f_arr = folds_20 if use_20f else folds_10
    K = 20 if use_20f else 10
    oof = np.zeros(len(y_train), dtype=np.float64)
    val_kf = np.zeros(len(y_valid), dtype=np.float64)
    best_its = []

    for f in range(K):
        tr_m, va_m = f_arr != f, f_arr == f
        kw = dict(
            iterations=iters, learning_rate=lr, depth=depth, l2_leaf_reg=l2, rsm=rsm,
            one_hot_max_size=250, border_count=128,
            random_seed=42 + f, loss_function="RMSE", eval_metric="RMSE",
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
        oof[va_m] = b_tr[va_m] + m.predict(X_tr.loc[va_m, cols])
        val_kf += (b_va + m.predict(X_va[cols])) / float(K)

    med_it = max(50, int(np.median(best_its) * 1.05))
    val_full = np.zeros(len(y_valid), dtype=np.float64)
    for s in range(2):
        kw = dict(
            iterations=med_it, learning_rate=lr, depth=depth, l2_leaf_reg=l2, rsm=rsm,
            one_hot_max_size=250, border_count=128,
            random_seed=900 + s, loss_function="RMSE",
            cat_features=cats, grow_policy=grow_policy,
            verbose=0, thread_count=8
        )
        if grow_policy == "Lossguide":
            kw["max_leaves"] = max_leaves
            kw["min_data_in_leaf"] = min_data
        mf = CatBoostRegressor(**kw)
        mf.fit(X_tr[cols], target, verbose=False)
        val_full += (b_va + mf.predict(X_va[cols])) / 2.0

    val_mix = 0.75 * val_kf + 0.25 * val_full
    print(f"  {name:24s} ({K:2d}F, it~{med_it:4d}): OOF={rmse(y_train, oof):.5f} | Val(KF)={rmse(y_valid, val_kf):.5f} | Val(Full)={rmse(y_valid, val_full):.5f} | Val(Mix)={rmse(y_valid, val_mix):.5f} ({time.time()-t0:.1f}s)", flush=True)
    save_preds(name, oof, val_mix, {"oof": rmse(y_train, oof), "valid": rmse(y_valid, val_mix)})


print("=== TRAINING ONE-HOT DRUG_ID/TISSUE_ID V5 CATBOOST CHAMPIONS (NO CTR DISTORTION!) ===", flush=True)
run_cat_oh("v5_cat_oh_d6_gp3",   base_key="gp3",   depth=6, l2=14.0, lr=0.035, rsm=0.30, use_20f=False)
run_cat_oh("v5_cat_oh_d7_irls",  base_key="irls4", depth=7, l2=22.0, lr=0.030, rsm=0.28, use_20f=False)
run_cat_oh("v5_cat_oh_lossg",    base_key="gp3",   depth=8, l2=18.0, lr=0.030, rsm=0.30, grow_policy="Lossguide", max_leaves=35, min_data=60)
