import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse, load_preds

data = load_data()
train = data["train"]
valid = data["valid"]
kcells = data["kcells"]
N_CELLS = len(data["known_cell_ids"])
N_DRUGS = len(data["drug_ids"])
y_tr = train["target"].values
y_va = valid["target"].values
tr_c, tr_d = train["kc_idx"].values, train["d_idx"].values
va_c, va_d = valid["kc_idx"].values, valid["d_idx"].values
folds = get_known_cell_folds(train, n_splits=5, seed=42)

oof_gp, val_gp = load_preds("m19_gp_v3_pass3")
oof_rl, val_rl = load_preds("m24_res_lgbm")

# 1. Inspect singular value spectrum of residual matrix E_oof = y_tr - oof_gp!
df_res = train[["kc_idx", "d_idx"]].copy()
df_res["res"] = y_tr - oof_gp
E_mat = build_matrix(df_res, N_CELLS, N_DRUGS, col="res")
M_tr = ~np.isnan(E_mat)
E_zero = np.where(M_tr, E_mat, 0.0)
s_e = np.linalg.svd(E_zero, compute_uv=False)
print("=== 1. RESIDUAL MATRIX E = Y - GP_v3 SINGULAR VALUES ===")
print("Top 15 singular values of E_zero:", np.round(s_e[:15], 2))
# Compare against shuffled random noise of exact same variance & mask!
rng = np.random.RandomState(42)
E_rand = np.where(M_tr, rng.normal(0, np.nanstd(E_mat), size=E_mat.shape), 0.0)
s_rand = np.linalg.svd(E_rand, compute_uv=False)
print("Random noise top 15 singular values:", np.round(s_rand[:15], 2))
print("Number of singular values ABOVE random Marchenko-Pastur edge:", int(np.sum(s_e > s_rand[0])))

# 2. Check drug-drug & cell-cell correlations STILL inside E_mat!!
corr_d_e = pd.DataFrame(E_mat).corr(min_periods=20).values
np.fill_diagonal(corr_d_e, np.nan)
corr_c_e = pd.DataFrame(E_mat.T).corr(min_periods=20).values
np.fill_diagonal(corr_c_e, np.nan)
print("\n=== 2. CORRELATIONS STILL LEFT INSIDE E = Y - GP_v3 ===")
print("Drug-drug max|corr| quantiles in E:", np.round(np.nanquantile(np.nanmax(np.abs(corr_d_e), axis=1), [0.1, 0.5, 0.9, 0.99]), 4))
print("Cell-cell max|corr| quantiles in E:", np.round(np.nanquantile(np.nanmax(np.abs(corr_c_e), axis=1), [0.1, 0.5, 0.9, 0.99]), 4))
# Compare with random noise!
corr_d_r = pd.DataFrame(np.where(M_tr, E_rand, np.nan)).corr(min_periods=20).values
np.fill_diagonal(corr_d_r, np.nan)
print("Random noise drug-drug max|corr| quantiles:", np.round(np.nanquantile(np.nanmax(np.abs(corr_d_r), axis=1), [0.1, 0.5, 0.9, 0.99]), 4))

# 3. WAIT A SECOND! Test Soft-Impute / EM-MVN on E_mat directly!
# Check on 5F CV whether low-rank Soft-Impute or EM on E_mat predicts E_val!
df_res_va = valid[["kc_idx", "d_idx"]].copy()
E_val = y_va - val_gp
# Fit truncated SVD / Soft-Impute on E_mat (train ONLY) and evaluate on E_val!
for lam in [10.0, 14.0, 18.0, 22.0, 26.0]:
    X = E_zero.copy()
    for _ in range(30):
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        X_lr = (U * np.maximum(s - lam, 0.0)) @ Vt
        X = np.where(M_tr, E_zero, X_lr)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    P_e = (U * np.maximum(s - lam, 0.0)) @ Vt
    r_eff = int(np.sum(s > lam))
    print(f"  Residual Soft-Impute (lam={lam:4.1f}, eff_rank={r_eff:2d}): Valid RMSE = {rmse(y_va, val_gp + P_e[va_c, va_d]):.5f}")

# 4. CHECK PER-DRUG EMPIRICAL-BAYES LINEAR BLEND OF OUR EXISTING BASE MODELS!
names = ["m19_gp_v3_pass3", "m20_gp_v3_sharp_knn", "m7_clean_stem", "m3_dual_cell_em", "m11_copula_em", "m21_pure_lgbm", "m22_pure_catboost", "m23_pure_xgboost"]
O_list, V_list = [], []
for n in names:
    o, v = load_preds(n)
    O_list.append(o)
    V_list.append(v)
O_mat = np.column_stack(O_list)
V_mat = np.column_stack(V_list)
# Global Ridge blend (fit strictly on OOF)
w_glob = np.linalg.solve(O_mat.T @ O_mat + 1.0 * np.eye(O_mat.shape[1]), O_mat.T @ y_tr)
print(f"\n=== 4. GLOBAL vs PER-DRUG EMPIRICAL-BAYES META-BLEND ===")
print("Global Ridge weights:", dict(zip(names, np.round(w_glob, 3))))
print(f"  Global Linear Blend: OOF={rmse(y_tr, O_mat @ w_glob):.5f}, Valid={rmse(y_va, V_mat @ w_glob):.5f}")

# Per-drug Ridge shrunk toward w_glob: min ||y_d - X_d w_d||^2 + alpha ||w_d - w_glob||^2
for alpha in [20.0, 50.0, 100.0, 200.0, 500.0]:
    oof_pd = np.zeros(len(y_tr))
    val_pd = np.zeros(len(y_va))
    for d in range(N_DRUGS):
        # 5-fold CV for OOF
        md = tr_d == d
        for f in range(5):
            fit_m = md & (folds != f)
            ev_m = md & (folds == f)
            Xd, yd = O_mat[fit_m], y_tr[fit_m]
            w_d = np.linalg.solve(Xd.T @ Xd + alpha * np.eye(O_mat.shape[1]), Xd.T @ yd + alpha * w_glob)
            oof_pd[ev_m] = O_mat[ev_m] @ w_d
        # Full train for valid
        Xd, yd = O_mat[md], y_tr[md]
        w_df = np.linalg.solve(Xd.T @ Xd + alpha * np.eye(O_mat.shape[1]), Xd.T @ yd + alpha * w_glob)
        mva = va_d == d
        val_pd[mva] = V_mat[mva] @ w_df
    print(f"  Per-Drug EB Blend (alpha={alpha:5.1f}): OOF={rmse(y_tr, oof_pd):.5f}, Valid={rmse(y_va, val_pd):.5f}")

# 5. CHECK WHAT HAPPENS IF WE BLEND Global/EB WITH Res-LGBM RIGHT NOW!
print(f"\n  50% Global-Blend + 50% Res-LGBM: Valid={rmse(y_va, 0.5*(V_mat @ w_glob) + 0.5*val_rl):.5f}")
for w in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
    print(f"  w_RL={w:.1f}: OOF={rmse(y_tr, w*oof_rl + (1-w)*(O_mat @ w_glob)):.5f}, Valid={rmse(y_va, w*val_rl + (1-w)*(V_mat @ w_glob)):.5f}")
