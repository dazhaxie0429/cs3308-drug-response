import os, sys, time, warnings
warnings.filterwarnings("ignore")
PROJECT_DIR = r"C:\Users\17507\.gemini\antigravity\scratch\cs3308-drug-response"
sys.path.insert(0, os.path.join(PROJECT_DIR, "py_pkgs"))
sys.path.insert(0, PROJECT_DIR)

import numpy as np
import pandas as pd
import lightgbm as lgb
from src.utils import load_data, get_known_cell_folds, rmse

data = load_data()
y_tr = data["train"]["target"].values.astype(np.float64)
y_va = data["valid"]["target"].values.astype(np.float64)
folds = get_known_cell_folds(data["train"], n_splits=5, seed=42)

X_tr = pd.read_pickle(os.path.join(PROJECT_DIR, "data_cache", "X_tr_10f.pkl"))
X_va = pd.read_pickle(os.path.join(PROJECT_DIR, "data_cache", "X_va_10f.pkl"))
base_tr = X_tr["m_gp3"].values.astype(np.float64)
base_va = X_va["m_gp3"].values.astype(np.float64)
res_tr = y_tr - base_tr

all_base = [c for c in X_tr.columns if c not in ["drug_x_tis", "dclus28_x_cell", "drug_x_cclus28"]]
all_cats = ["drug_id", "cell_id", "tissue_id", "d_clus_12", "d_clus_28", "d_clus_60", "c_clus_12", "c_clus_28", "c_clus_60"]

ablations = [
    ("1. Full (all IDs + clusters)",      all_base, all_cats),
    ("2. Drop cell_id only",              [c for c in all_base if c != "cell_id"], [c for c in all_cats if c != "cell_id"]),
    ("3. Drop drug_id only",              [c for c in all_base if c != "drug_id"], [c for c in all_cats if c != "drug_id"]),
    ("4. Drop cell_id + drug_id",         [c for c in all_base if c not in ["cell_id", "drug_id"]], [c for c in all_cats if c not in ["cell_id", "drug_id"]]),
    ("5. Drop ALL IDs + ALL clus cats",   [c for c in all_base if c not in all_cats or c == "tissue_id"], ["tissue_id"]),
    ("6. Drop ALL cats (pure numeric!)",  [c for c in all_base if c not in all_cats], []),
    ("7. Full + stronger reg (l2=80)",    all_base, all_cats),
    ("8. Drop IDs + shallower (depth=4)", [c for c in all_base if c not in ["cell_id", "drug_id"]], [c for c in all_cats if c not in ["cell_id", "drug_id"]]),
]

for name, cols, cats in ablations:
    t0 = time.time()
    oof = np.zeros(len(y_tr))
    val = np.zeros(len(y_va))
    its = []
    l2 = 80.0 if "l2=80" in name else 20.0
    md = 4 if "depth=4" in name else 6
    nl = 15 if "depth=4" in name else 31
    for f in range(5):
        tr_m, va_m = folds != f, folds == f
        m = lgb.LGBMRegressor(
            n_estimators=2000, learning_rate=0.02, num_leaves=nl, max_depth=md,
            min_child_samples=80, subsample=0.78, subsample_freq=1, colsample_bytree=0.45,
            reg_alpha=5.0, reg_lambda=l2, random_state=42 + f, n_jobs=4, verbose=-1
        )
        m.fit(X_tr.loc[tr_m, cols], res_tr[tr_m], eval_set=[(X_tr.loc[va_m, cols], res_tr[va_m])],
              categorical_feature=cats if cats else "auto",
              callbacks=[lgb.early_stopping(80, verbose=False)])
        its.append(m.best_iteration_)
        oof[va_m] = base_tr[va_m] + m.predict(X_tr.loc[va_m, cols])
        val += (base_va + m.predict(X_va[cols])) / 5.0
    print(f"  {name:35s} (it~{int(np.median(its)):4d}): OOF={rmse(y_tr, oof):.5f} | Valid={rmse(y_va, val):.5f} ({time.time()-t0:.1f}s)", flush=True)
