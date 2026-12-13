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
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse

t0_all = time.time()
data = load_data()
train, valid = data["train"], data["valid"]
N, P = len(data["known_cell_ids"]), len(data["drug_ids"])
y_tr, y_va = train["target"].values.astype(np.float64), valid["target"].values.astype(np.float64)
tr_c, tr_d = train["kc_idx"].values, train["d_idx"].values
va_c, va_d = valid["kc_idx"].values, valid["d_idx"].values
folds_10 = get_known_cell_folds(train, n_splits=10, seed=42)
folds_5 = get_known_cell_folds(train, n_splits=5, seed=42)
R_full = build_matrix(train, N, P)

X_tr = pd.read_pickle(os.path.join(CACHE_DIR, "X_tr_v4_clean.pkl"))
X_va = pd.read_pickle(os.path.join(CACHE_DIR, "X_va_v4_clean.pkl"))
C_tr = pd.read_pickle(os.path.join(CACHE_DIR, "copula_v4_tr.pkl"))
C_va = pd.read_pickle(os.path.join(CACHE_DIR, "copula_v4_va.pkl"))
I_tr = pd.read_pickle(os.path.join(CACHE_DIR, "irls_v4_tr.pkl"))
I_va = pd.read_pickle(os.path.join(CACHE_DIR, "irls_v4_va.pkl"))

base_tr = X_tr["m_gp3"].values.astype(np.float64)
base_va = X_va["m_gp3"].values.astype(np.float64)
res_tr = y_tr - base_tr


def extract_tail_and_rank_fold(R_ctx, c_arr, d_arr, gp_vec):
    """Strictly leak-free Tail Co-Sensitivity (S_tail_d, S_deep_d, S_tail_c) + ECDF Rank features!"""
    M = ~np.isnan(R_ctx)
    n_q = len(c_arr)

    H_neg = np.where(M, np.maximum(0.0, -R_ctx - 0.8), 0.0)
    H_deep = np.where(M, np.maximum(0.0, -R_ctx - 1.5), 0.0)
    H_pos = np.where(M, np.maximum(0.0, R_ctx - 0.8), 0.0)
    Y0 = np.where(M, R_ctx, 0.0)

    # Drug-side soft tail cosine similarities
    nd_neg = np.sqrt((H_neg ** 2).sum(axis=0)) + 0.4
    S_tail_d = (H_neg.T @ H_neg) / (nd_neg[:, None] * nd_neg[None, :])
    np.fill_diagonal(S_tail_d, 0.0)

    nd_deep = np.sqrt((H_deep ** 2).sum(axis=0)) + 0.3
    S_deep_d = (H_deep.T @ H_deep) / (nd_deep[:, None] * nd_deep[None, :])
    np.fill_diagonal(S_deep_d, 0.0)

    nd_pos = np.sqrt((H_pos ** 2).sum(axis=0)) + 0.4
    S_pos_d = (H_pos.T @ H_pos) / (nd_pos[:, None] * nd_pos[None, :])
    np.fill_diagonal(S_pos_d, 0.0)

    # Cell-side soft tail cosine similarities
    nc_neg = np.sqrt((H_neg ** 2).sum(axis=1)) + 0.4
    S_tail_c = (H_neg @ H_neg.T) / (nc_neg[:, None] * nc_neg[None, :])
    np.fill_diagonal(S_tail_c, 0.0)

    nc_deep = np.sqrt((H_deep ** 2).sum(axis=1)) + 0.3
    S_deep_c = (H_deep @ H_deep.T) / (nc_deep[:, None] * nc_deep[None, :])
    np.fill_diagonal(S_deep_c, 0.0)

    # Vectorized matrix-wide tail evidence!
    M_f = M.astype(np.float64)
    # Drug-side: weighted mean response & weighted hit evidence using S_tail_d^2 and S_deep_d^2
    Sd2 = S_tail_d ** 2
    Sd4 = S_tail_d ** 4
    Sdp2 = S_deep_d ** 2
    Sp2 = S_pos_d ** 2

    tail_d_wm2 = (Y0 @ Sd2) / (M_f @ Sd2 + 1e-4)
    tail_d_wm4 = (Y0 @ Sd4) / (M_f @ Sd4 + 1e-5)
    tail_d_hit = (H_neg @ Sd2) / (M_f @ Sd2 + 0.15)
    deep_d_hit = (H_deep @ Sdp2) / (M_f @ Sdp2 + 0.08)
    pos_d_hit  = (H_pos @ Sp2) / (M_f @ Sp2 + 0.15)
    # Top-1 tail sibling value & max hit
    tail_d_max_prod = np.max(H_neg[:, None, :] * S_tail_d[None, :, :], axis=2)  # wait: (491,232,232) is 200MB; do per cell!
    # Do fast loop per cell/drug for top-1 & ECDF ranks!
    tail_d_top1_v = np.zeros(n_q)
    tail_d_top1_s = np.zeros(n_q)
    tail_d_top1_h = np.zeros(n_q)
    ecdf_in_cell = np.zeros(n_q)
    dist_c_min = np.zeros(n_q)

    ord_c = np.argsort(c_arr)
    c_sp = np.searchsorted(c_arr[ord_c], np.arange(N + 1))
    for i in range(N):
        p0, p1 = c_sp[i], c_sp[i + 1]
        if p0 == p1: continue
        ridx = ord_c[p0:p1]
        ds_q = d_arr[ridx]
        O = np.where(M[i])[0]
        if len(O) == 0: continue
        yo = R_ctx[i, O]
        ho = H_neg[i, O]
        S_sub = S_tail_d[np.ix_(ds_q, O)]
        t1 = np.argmax(S_sub, axis=1)
        tail_d_top1_v[ridx] = yo[t1]
        tail_d_top1_s[ridx] = S_sub[np.arange(len(ds_q)), t1]
        tail_d_top1_h[ridx] = np.max(S_sub * ho[None, :], axis=1)
        # Exact ECDF rank of gp_vec[ridx] inside cell i!
        gp_q = gp_vec[ridx]
        ecdf_in_cell[ridx] = np.mean(yo[None, :] <= gp_q[:, None], axis=1)
        dist_c_min[ridx] = gp_q - yo.min()

    # Cell-side tail evidence!
    Sc2 = S_tail_c ** 2
    Sc4 = S_tail_c ** 4
    Scp2 = S_deep_c ** 2
    tail_c_wm2 = (Sc2 @ Y0) / (Sc2 @ M_f + 1e-4)
    tail_c_wm4 = (Sc4 @ Y0) / (Sc4 @ M_f + 1e-5)
    tail_c_hit = (Sc2 @ H_neg) / (Sc2 @ M_f + 0.15)
    deep_c_hit = (Scp2 @ H_deep) / (Scp2 @ M_f + 0.08)

    ecdf_in_drug = np.zeros(n_q)
    dist_d_min = np.zeros(n_q)
    tail_c_top1_h = np.zeros(n_q)
    ord_d = np.argsort(d_arr)
    d_sp = np.searchsorted(d_arr[ord_d], np.arange(P + 1))
    for d in range(P):
        p0, p1 = d_sp[d], d_sp[d + 1]
        if p0 == p1: continue
        ridx = ord_d[p0:p1]
        cs_q = c_arr[ridx]
        O = np.where(M[:, d])[0]
        if len(O) == 0: continue
        yo = R_ctx[O, d]
        ho = H_neg[O, d]
        S_sub = S_tail_c[np.ix_(cs_q, O)]
        tail_c_top1_h[ridx] = np.max(S_sub * ho[None, :], axis=1)
        gp_q = gp_vec[ridx]
        ecdf_in_drug[ridx] = np.mean(yo[None, :] <= gp_q[:, None], axis=1)
        dist_d_min[ridx] = gp_q - yo.min()

    out = {
        "tail_d_wm2": tail_d_wm2[c_arr, d_arr],
        "tail_d_wm4": tail_d_wm4[c_arr, d_arr],
        "tail_d_hit": tail_d_hit[c_arr, d_arr],
        "deep_d_hit": deep_d_hit[c_arr, d_arr],
        "pos_d_hit": pos_d_hit[c_arr, d_arr],
        "tail_d_top1_v": tail_d_top1_v,
        "tail_d_top1_s": tail_d_top1_s,
        "tail_d_top1_h": tail_d_top1_h,
        "tail_c_wm2": tail_c_wm2[c_arr, d_arr],
        "tail_c_wm4": tail_c_wm4[c_arr, d_arr],
        "tail_c_hit": tail_c_hit[c_arr, d_arr],
        "deep_c_hit": deep_c_hit[c_arr, d_arr],
        "tail_c_top1_h": tail_c_top1_h,
        "tail_d_minus_gp": tail_d_wm4[c_arr, d_arr] - gp_vec,
        "tail_c_minus_gp": tail_c_wm4[c_arr, d_arr] - gp_vec,
        "tail_dc_hit_prod": tail_d_hit[c_arr, d_arr] * tail_c_hit[c_arr, d_arr],
        "deep_dc_hit_prod": deep_d_hit[c_arr, d_arr] * deep_c_hit[c_arr, d_arr],
        "ecdf_in_cell": ecdf_in_cell,
        "ecdf_in_drug": ecdf_in_drug,
        "dist_c_min": dist_c_min,
        "dist_d_min": dist_d_min,
    }
    return pd.DataFrame(out).astype(np.float32)


print("=== EXTRACTING TAIL CO-SENSITIVITY & ECDF RANK FEATURES (10F + VALID) ===", flush=True)
parts = []
for f in range(10):
    R_tr = build_matrix(train[folds_10 != f], N, P)
    m = folds_10 == f
    parts.append((np.where(m)[0], extract_tail_and_rank_fold(R_tr, tr_c[m], tr_d[m], base_tr[m])))
T_cols = list(parts[0][1].columns)
T_tr = pd.DataFrame(index=np.arange(len(y_tr)), columns=T_cols, dtype=np.float32)
for idxs, sdf in parts:
    T_tr.iloc[idxs] = sdf.values
T_va = extract_tail_and_rank_fold(R_full, va_c, va_d, base_va)
T_tr.to_pickle(os.path.join(CACHE_DIR, "tail_rank_v5_tr.pkl"))
T_va.to_pickle(os.path.join(CACHE_DIR, "tail_rank_v5_va.pkl"))
print(f"Extracted tail_rank_v5 {T_tr.shape} in {time.time()-t0_all:.1f}s!", flush=True)

# Add Copula v4 diffs vs m_gp3
C_tr2 = C_tr.copy(); C_va2 = C_va.copy()
C_tr2["d_gp_cop4_2d"] = (base_tr - C_tr["cop4_mean_2d"].values).astype(np.float32)
C_va2["d_gp_cop4_2d"] = (base_va - C_va["cop4_mean_2d"].values).astype(np.float32)
C_tr2["d_gp_cop4_s85"] = (base_tr - C_tr["cop4_mean_s085"].values).astype(np.float32)
C_va2["d_gp_cop4_s85"] = (base_va - C_va["cop4_mean_s085"].values).astype(np.float32)
C_tr2["d_gp_cop4_med"] = (base_tr - C_tr["cop4_med"].values).astype(np.float32)
C_va2["d_gp_cop4_med"] = (base_va - C_va["cop4_med"].values).astype(np.float32)

cats = ["drug_id", "tissue_id"]
def eval_5f(name, Xtr_d, Xva_d):
    t0 = time.time()
    oof = np.zeros(len(y_tr)); val = np.zeros(len(y_va))
    for f in range(5):
        tr_m, va_m = folds_5 != f, folds_5 == f
        m = lgb.LGBMRegressor(
            n_estimators=2500, learning_rate=0.025, num_leaves=31, max_depth=6,
            min_child_samples=80, subsample=0.78, subsample_freq=1, colsample_bytree=0.38,
            reg_alpha=5.0, reg_lambda=22.0, random_state=42 + f, n_jobs=4, verbose=-1
        )
        m.fit(Xtr_d.loc[tr_m], res_tr[tr_m], eval_set=[(Xtr_d.loc[va_m], res_tr[va_m])],
              eval_metric="rmse", categorical_feature=cats,
              callbacks=[lgb.early_stopping(70, verbose=False)])
        oof[va_m] = base_tr[va_m] + m.predict(Xtr_d.loc[va_m])
        val += (base_va + m.predict(Xva_d)) / 5.0
    print(f"  {name:34s} ({Xtr_d.shape[1]:3d} cols): 5F OOF={rmse(y_tr, oof):.5f} | Val(5F)={rmse(y_va, val):.5f} ({time.time()-t0:.1f}s)", flush=True)

print("\n=== V5 NEW SIGNALS ABLATION (5F LIGHTGBM) ===", flush=True)
eval_5f("0. V4 Baseline",                   X_tr, X_va)
eval_5f("1. V4 + Copula v4 (19 cols)",      pd.concat([X_tr, C_tr2], axis=1), pd.concat([X_va, C_va2], axis=1))
eval_5f("2. V4 + IRLS v4 (11 cols)",        pd.concat([X_tr, I_tr], axis=1),  pd.concat([X_va, I_va], axis=1))
eval_5f("3. V4 + Tail CoSens & Rank (21c)", pd.concat([X_tr, T_tr], axis=1),  pd.concat([X_va, T_va], axis=1))
eval_5f("4. V4 + ALL NEW (Cop4+IRLS+Tail)", pd.concat([X_tr, C_tr2, I_tr, T_tr], axis=1), pd.concat([X_va, C_va2, I_va, T_va], axis=1))
