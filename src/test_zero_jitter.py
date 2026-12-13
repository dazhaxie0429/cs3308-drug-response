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
train, valid = data["train"], data["valid"]
y_tr, y_va = train["target"].values.astype(np.float64), valid["target"].values.astype(np.float64)
folds_5 = get_known_cell_folds(train, n_splits=5, seed=42)
tr_c, tr_d = train["kc_idx"].values, train["d_idx"].values
va_c, va_d = valid["kc_idx"].values, valid["d_idx"].values

X_tr = pd.read_pickle(os.path.join(CACHE_DIR, "X_tr_v4_clean.pkl"))
X_va = pd.read_pickle(os.path.join(CACHE_DIR, "X_va_v4_clean.pkl"))
base_tr = X_tr["m_gp3"].values.astype(np.float64)
base_va = X_va["m_gp3"].values.astype(np.float64)
res_tr = y_tr - base_tr

d_jit_cols = ["d_skew", "d_kurt", "d_q05", "d_q10", "d_q90", "d_q95", "d_cnt_frac", "d_psi_est",
              "gp_x_dskew", "gp_x_dkurt", "gp_x_dq05"]
c_jit_cols = ["c_mean", "c_std", "c_skew", "c_q05", "c_q10", "c_q90", "c_q95",
              "c_fneg15", "c_fneg25", "c_fpos15", "c_cnt_frac", "c_tau_est", "gp_x_cstd"]
vsvd_cols = [c for c in X_tr.columns if c.startswith("v_svd_")]
cats = ["drug_id", "tissue_id"]


def compute_static_drug_stats(df_sub, d_ids_tr, d_ids_va, gp_tr_v, gp_va_v):
    g = df_sub.groupby("d_idx")["target"]
    st = pd.DataFrame({
        "sd_skew": g.skew(),
        "sd_kurt": g.apply(lambda s: s.kurt()),
        "sd_q05": g.quantile(0.05),
        "sd_q10": g.quantile(0.10),
        "sd_q90": g.quantile(0.90),
        "sd_q95": g.quantile(0.95),
    }).fillna(0.0)
    tr_o = st.loc[d_ids_tr].reset_index(drop=True)
    va_o = st.loc[d_ids_va].reset_index(drop=True)
    tr_o["sgp_x_dskew"] = gp_tr_v * tr_o["sd_skew"].values
    tr_o["sgp_x_dkurt"] = gp_tr_v * tr_o["sd_kurt"].values
    tr_o["sgp_x_dq05"]  = gp_tr_v * tr_o["sd_q05"].values
    va_o["sgp_x_dskew"] = gp_va_v * va_o["sd_skew"].values
    va_o["sgp_x_dkurt"] = gp_va_v * va_o["sd_kurt"].values
    va_o["sgp_x_dq05"]  = gp_va_v * va_o["sd_q05"].values
    return tr_o.astype(np.float32), va_o.astype(np.float32)


def compute_static_cell_stats(df_sub, c_ids_tr, c_ids_va, gp_tr_v, gp_va_v):
    g = df_sub.groupby("kc_idx")["target"]
    st = pd.DataFrame({
        "sc_mean": g.mean(),
        "sc_std": g.std(),
        "sc_skew": g.skew(),
        "sc_q05": g.quantile(0.05),
        "sc_q10": g.quantile(0.10),
        "sc_q90": g.quantile(0.90),
        "sc_q95": g.quantile(0.95),
        "sc_fneg15": g.apply(lambda s: (s < -1.5).mean()),
        "sc_fneg25": g.apply(lambda s: (s < -2.5).mean()),
        "sc_fpos15": g.apply(lambda s: (s > 1.5).mean()),
    }).fillna(0.0)
    tr_o = st.loc[c_ids_tr].reset_index(drop=True)
    va_o = st.loc[c_ids_va].reset_index(drop=True)
    tr_o["sgp_x_cstd"] = gp_tr_v * tr_o["sc_std"].values
    va_o["sgp_x_cstd"] = gp_va_v * va_o["sc_std"].values
    return tr_o.astype(np.float32), va_o.astype(np.float32)


def eval_variant(name, drop_cols, add_static_d=False, add_static_c=False):
    t0 = time.time()
    keep = [c for c in X_tr.columns if c not in drop_cols]
    oof = np.zeros(len(y_tr))
    val = np.zeros(len(y_va))
    for f in range(5):
        tr_m, va_m = folds_5 != f, folds_5 == f
        Xtr_f = X_tr.loc[tr_m, keep].reset_index(drop=True)
        Xva_f = X_tr.loc[va_m, keep].reset_index(drop=True)
        Xte_f = X_va[keep].reset_index(drop=True)
        if add_static_d:
            sd_tr, sd_va = compute_static_drug_stats(train[tr_m], tr_d[tr_m], tr_d[va_m], base_tr[tr_m], base_tr[va_m])
            _, sd_te = compute_static_drug_stats(train[tr_m], tr_d[tr_m], va_d, base_tr[tr_m], base_va)
            Xtr_f = pd.concat([Xtr_f, sd_tr], axis=1)
            Xva_f = pd.concat([Xva_f, sd_va], axis=1)
            Xte_f = pd.concat([Xte_f, sd_te], axis=1)
        if add_static_c:
            sc_tr, sc_va = compute_static_cell_stats(train[tr_m], tr_c[tr_m], tr_c[va_m], base_tr[tr_m], base_tr[va_m])
            _, sc_te = compute_static_cell_stats(train[tr_m], tr_c[tr_m], va_c, base_tr[tr_m], base_va)
            Xtr_f = pd.concat([Xtr_f, sc_tr], axis=1)
            Xva_f = pd.concat([Xva_f, sc_va], axis=1)
            Xte_f = pd.concat([Xte_f, sc_te], axis=1)

        m = lgb.LGBMRegressor(
            n_estimators=2500, learning_rate=0.025, num_leaves=31, max_depth=6,
            min_child_samples=80, subsample=0.78, subsample_freq=1, colsample_bytree=0.40,
            reg_alpha=5.0, reg_lambda=22.0, random_state=42 + f, n_jobs=4, verbose=-1
        )
        m.fit(Xtr_f, res_tr[tr_m], eval_set=[(Xva_f, res_tr[va_m])],
              eval_metric="rmse", categorical_feature=cats,
              callbacks=[lgb.early_stopping(70, verbose=False)])
        oof[va_m] = base_tr[va_m] + m.predict(Xva_f)
        val += (base_va + m.predict(Xte_f)) / 5.0
    print(f"  {name:34s} (cols={Xtr_f.shape[1]:3d}): 5F OOF={rmse(y_tr, oof):.5f} | Val(5F)={rmse(y_va, val):.5f} ({time.time()-t0:.1f}s)", flush=True)


print("=== ZERO-JITTER ABLATION ON V4 CLEAN (5F LIGHTGBM) ===", flush=True)
eval_variant("0. V4 Baseline (230 cols)",           [])
eval_variant("1. Drop drug-jitter cols",            d_jit_cols)
eval_variant("2. Drop cell-jitter cols",            c_jit_cols)
eval_variant("3. Drop BOTH drug+cell jitter",       d_jit_cols + c_jit_cols)
eval_variant("4. Drop BOTH + Static Drug ONLY",     d_jit_cols + c_jit_cols, add_static_d=True)
eval_variant("5. Drop BOTH + Static Drug + Cell",   d_jit_cols + c_jit_cols, add_static_d=True, add_static_c=True)
eval_variant("6. Drop BOTH + v_svd + Static Drug",  d_jit_cols + c_jit_cols + vsvd_cols, add_static_d=True)
