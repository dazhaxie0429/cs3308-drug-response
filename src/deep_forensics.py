import os
import numpy as np
import pandas as pd
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse, load_preds

data = load_data()
train = data["train"]
valid = data["valid"]
kcells = data["kcells"]
drugs = data["drugs"]

N_CELLS = len(data["known_cell_ids"])
N_DRUGS = len(data["drug_ids"])
y_train = train["target"].values
y_valid = valid["target"].values
tr_c, tr_d = train["kc_idx"].values, train["d_idx"].values
va_c, va_d = valid["kc_idx"].values, valid["d_idx"].values
R_full = build_matrix(train, N_CELLS, N_DRUGS)

oof_gp, val_gp = load_preds("m4_hetero_gp")
oof_cem, val_cem = load_preds("m3_dual_cell_em")
oof_blend = 0.75 * oof_gp + 0.25 * oof_cem
val_blend = 0.75 * val_gp + 0.25 * val_cem

print(f"Current blend: 5F OOF={rmse(y_train, oof_blend):.5f}, Valid={rmse(y_valid, val_blend):.5f}")

# 1. Calibration slope & intercept check!
slope, intercept = np.polyfit(val_blend, y_valid, 1)
slope_oof, int_oof = np.polyfit(oof_blend, y_train, 1)
print(f"\n1. GLOBAL CALIBRATION:")
print(f"   OOF:   y = {slope_oof:.4f} * pred + {int_oof:.5f}  -> calibrated OOF RMSE = {rmse(y_train, slope_oof*oof_blend + int_oof):.5f}")
print(f"   Valid: y = {slope:.4f} * pred + {intercept:.5f}  -> OOF-cal Valid RMSE = {rmse(y_valid, slope_oof*val_blend + int_oof):.5f}")

# Check binned calibration (nonlinearity in tails!)
print("\n2. BINNED CALIBRATION (Valid pred vs y_valid):")
bins = [-6, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 6]
for b0, b1 in zip(bins[:-1], bins[1:]):
    m = (val_blend >= b0) & (val_blend < b1)
    if m.sum() > 0:
        print(f"   pred in [{b0:5.1f}, {b1:5.1f}): n={m.sum():5d}, mean_pred={val_blend[m].mean():+.4f}, mean_y={y_valid[m].mean():+.4f}, bias={((y_valid[m]-val_blend[m]).mean()):+.4f}, RMSE={rmse(y_valid[m], val_blend[m]):.4f}")

# 3. Check MSE concentration in worst errors!
sq_err = (y_valid - val_blend) ** 2
order = np.argsort(sq_err)[::-1]
tot_mse = sq_err.sum()
print("\n3. MSE CONCENTRATION:")
for pct in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]:
    k = int(len(sq_err) * pct / 100.0)
    print(f"   Top {pct:4.1f}% ({k:4d} rows): share of total MSE = {100*sq_err[order[:k]].sum()/tot_mse:5.2f}%, min|err|={np.sqrt(sq_err[order[k]]):.3f}")

# 4. Per-drug RMSE extremes & per-drug slope check!
va_df = valid.copy()
va_df["pred"] = val_blend
va_df["err"] = y_valid - val_blend
va_df["sq_err"] = sq_err
d_stats = va_df.groupby("d_idx").agg(
    n=("sq_err", "size"),
    rmse=("sq_err", lambda s: np.sqrt(s.mean())),
    bias=("err", "mean"),
    pred_std=("pred", "std"),
    y_std=("target", "std"),
)
d_stats["tr_cnt"] = np.sum(~np.isnan(R_full), axis=0)
d_stats["drug_id"] = [data["drug_ids"][i] for i in d_stats.index]
print("\n4. WORST 15 DRUGS BY VALID RMSE:")
print(d_stats.sort_values("rmse", ascending=False).head(15)[["drug_id", "tr_cnt", "n", "rmse", "bias", "pred_std", "y_std"]].to_string(index=False))
print("\n   BEST 10 DRUGS BY VALID RMSE:")
print(d_stats.sort_values("rmse", ascending=True).head(10)[["drug_id", "tr_cnt", "n", "rmse", "bias", "pred_std", "y_std"]].to_string(index=False))

# 5. Check residual correlation with drug-level top sibling availability!
piv = pd.DataFrame(R_full)
corr_mat = piv.corr(min_periods=20).values
np.fill_diagonal(corr_mat, -2.0)
top1_d = np.argmax(corr_mat, axis=1)
top1_r = np.max(corr_mat, axis=1)
M_full = ~np.isnan(R_full)
top1_obs = M_full[va_c, top1_d[va_d]]
print("\n5. RMSE BY TOP-1 SIBLING DRUG AVAILABILITY:")
for flag, label in [(True, "Top-1 sibling OBSERVED"), (False, "Top-1 sibling MISSING ")]:
    m = top1_obs == flag
    print(f"   {label}: n={m.sum():5d}, RMSE={rmse(y_valid[m], val_blend[m]):.5f}")
for r_lo, r_hi in [(0.0, 0.70), (0.70, 0.80), (0.80, 0.88), (0.88, 1.0)]:
    m = (top1_r[va_d] >= r_lo) & (top1_r[va_d] < r_hi)
    m_obs = m & top1_obs
    m_mis = m & (~top1_obs)
    if m.sum() > 0:
        print(f"   top1_r in [{r_lo:.2f},{r_hi:.2f}): all={rmse(y_valid[m], val_blend[m]):.4f} | obs={rmse(y_valid[m_obs], val_blend[m_obs]):.4f} (n={m_obs.sum()}) | mis={rmse(y_valid[m_mis], val_blend[m_mis]):.4f} (n={m_mis.sum()})")

# 6. Check whether residuals still have signal in cell_features (per-drug R2 of residuals on expr/cnv/mut/tissue!)
from sklearn.linear_model import Ridge
expr_cols = [c for c in kcells.columns if c.startswith("expr_")]
cnv_cols = [c for c in kcells.columns if c.startswith("cnv_")]
mut_cols = [c for c in kcells.columns if c.startswith("mut_")]
X_all = np.hstack([
    kcells[expr_cols].values,
    kcells[cnv_cols].values,
    kcells[mut_cols].values,
    pd.get_dummies(kcells["tissue_id"], dtype=float).values * 5.0
])
X_all = (X_all - X_all.mean(0)) / (X_all.std(0) + 1e-8)
# Fit ridge on OOF residuals, evaluate on valid residuals!
res_oof = y_train - oof_blend
res_val = y_valid - val_blend
pred_res_val = np.zeros(len(valid))
for d in range(N_DRUGS):
    m_tr = tr_d == d
    m_va = va_d == d
    if m_va.sum() == 0:
        continue
    reg = Ridge(alpha=500.0)
    reg.fit(X_all[tr_c[m_tr]], res_oof[m_tr])
    pred_res_val[m_va] = reg.predict(X_all[va_c[m_va]])
print(f"\n6. RESIDUAL SIGNAL IN CELL OMICS (linear Ridge on OOF residuals -> Valid):")
print(f"   Before: {rmse(y_valid, val_blend):.5f} -> After adding linear omics residual: {rmse(y_valid, val_blend + pred_res_val):.5f}")

# 7. Check why 10-fold -> Valid gap was larger than 5-fold -> 10-fold!
# Compare per-cell and per-drug distributions of train vs valid!
tr_d_std = train.groupby("d_idx")["target"].std()
va_d_std = valid.groupby("d_idx")["target"].std()
print(f"\n7. TRAIN vs VALID STATS CHECK:")
print(f"   Train overall std={y_train.std():.5f}, Valid overall std={y_valid.std():.5f}")
print(f"   Mean per-drug std: train={tr_d_std.mean():.5f}, valid={va_d_std.mean():.5f}")
# Check if valid has slightly more high-coverage drugs or cells
print(f"   Mean cell train_cnt: train rows={np.sum(~np.isnan(R_full), axis=1)[tr_c].mean():.2f}, valid rows={np.sum(~np.isnan(R_full), axis=1)[va_c].mean():.2f}")
print(f"   Mean drug train_cnt: train rows={np.sum(~np.isnan(R_full), axis=0)[tr_d].mean():.2f}, valid rows={np.sum(~np.isnan(R_full), axis=0)[va_d].mean():.2f}")

# 8. Check correlation of abs_err with missingness SVD components!
U_m, s_m, Vt_m = np.linalg.svd(M_full.astype(float) - M_full.mean(axis=0), full_matrices=False)
print(f"   Corr(sq_err, cell_mask_PC1): {np.corrcoef(sq_err, U_m[va_c, 0])[0,1]:.4f}")
print(f"   Corr(sq_err, drug_mask_PC1): {np.corrcoef(sq_err, Vt_m[0, va_d])[0,1]:.4f}")
print(f"   Corr(err, cell_mask_PC1):    {np.corrcoef(res_val, U_m[va_c, 0])[0,1]:.4f}")
print(f"   Corr(err, drug_mask_PC1):    {np.corrcoef(res_val, Vt_m[0, va_d])[0,1]:.4f}")
