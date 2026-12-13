import numpy as np
import pandas as pd
from src.utils import load_data, build_matrix, rmse, load_preds

data = load_data()
train = data["train"]
valid = data["valid"]
y_tr = train["target"].values
y_va = valid["target"].values
tr_c, tr_d = train["kc_idx"].values, train["d_idx"].values
va_c, va_d = valid["kc_idx"].values, valid["d_idx"].values

oof_gp, val_gp = load_preds("m19_gp_v3_pass3")
oof_rl, val_rl = load_preds("m24_res_lgbm")

delta_va = val_rl - val_gp
delta_oof = oof_rl - oof_gp

print(f"GP_v3   : OOF={rmse(y_tr, oof_gp):.5f}, Valid={rmse(y_va, val_gp):.5f}")
print(f"Res-LGBM: OOF={rmse(y_tr, oof_rl):.5f}, Valid={rmse(y_va, val_rl):.5f}")
print(f"Delta stats on Valid: mean={delta_va.mean():+.5f}, std={delta_va.std():.5f}, min={delta_va.min():+.4f}, max={delta_va.max():+.4f}")

# Decompose delta_va into:
# 1. Pure per-drug mean shift
# 2. Pure per-cell mean shift
# 3. Remaining pairwise / nonlinear interaction!
df_v = pd.DataFrame({"c": va_c, "d": va_d, "y": y_va, "gp": val_gp, "rl": val_rl, "delta": delta_va})
d_shift = df_v.groupby("d")["delta"].transform("mean").values
c_shift = df_v.groupby("c")["delta"].transform("mean").values
inter_shift = delta_va - d_shift - c_shift

print("\n=== DECOMPOSITION OF RES-LGBM's -0.0078 GAIN ON VALID ===")
print(f"  GP alone:                       {rmse(y_va, val_gp):.5f}")
print(f"  GP + drug_mean(delta) only:     {rmse(y_va, val_gp + d_shift):.5f}")
print(f"  GP + cell_mean(delta) only:     {rmse(y_va, val_gp + c_shift):.5f}")
print(f"  GP + drug+cell mean(delta):     {rmse(y_va, val_gp + d_shift + c_shift):.5f}")
print(f"  GP + interaction(delta) only:   {rmse(y_va, val_gp + inter_shift):.5f}")
print(f"  GP + full delta (Res-LGBM):     {rmse(y_va, val_rl):.5f}")

# Check OOF per-drug and per-cell systematic residual bias of GP_v3!!
df_t = pd.DataFrame({"c": tr_c, "d": tr_d, "res_gp": y_tr - oof_gp})
d_bias_tr = df_t.groupby("d")["res_gp"].mean()
c_bias_tr = df_t.groupby("c")["res_gp"].mean()
d_bias_va = pd.Series(y_va - val_gp).groupby(va_d).mean()
c_bias_va = pd.Series(y_va - val_gp).groupby(va_c).mean()
print("\n=== HUGE DIAGNOSTIC: GP_v3 SYSTEMATIC PER-DRUG & PER-CELL RESIDUAL BIAS ===")
print(f"  GP_v3 per-drug bias std: OOF={d_bias_tr.std():.5f}, Valid={d_bias_va.std():.5f}, Corr(OOF, Valid)={np.corrcoef(d_bias_tr, d_bias_va)[0,1]:.4f}")
print(f"  GP_v3 per-cell bias std: OOF={c_bias_tr.std():.5f}, Valid={c_bias_va.std():.5f}, Corr(OOF, Valid)={np.corrcoef(c_bias_tr, c_bias_va)[0,1]:.4f}")
print(f"  Top 5 GP_v3 cell bias magnitudes (OOF): {np.round(c_bias_tr.abs().sort_values(ascending=False).head(5).values, 4)}")
print(f"  Top 5 GP_v3 drug bias magnitudes (OOF): {np.round(d_bias_tr.abs().sort_values(ascending=False).head(5).values, 4)}")

# Check binned calibration of Res-LGBM vs GP_v3!
print("\n=== BINNED CALIBRATION: GP_v3 vs Res-LGBM ===")
bins = [-6, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 6]
for b0, b1 in zip(bins[:-1], bins[1:]):
    m = (val_gp >= b0) & (val_gp < b1)
    if m.sum() > 0:
        print(f"  gp in [{b0:4.1f},{b1:4.1f}): n={m.sum():4d} | GP_RMSE={rmse(y_va[m], val_gp[m]):.4f} -> RL_RMSE={rmse(y_va[m], val_rl[m]):.4f} | mean_delta={delta_va[m].mean():+.4f}")

# Check Pure GBDTs + GP_v3 blend too!
oof_pl, val_pl = load_preds("m21_pure_lgbm")
oof_pc, val_pc = load_preds("m22_pure_catboost")
oof_px, val_px = load_preds("m23_pure_xgboost")
print("\n=== PURE GBDT + GP_v3 CHECK ===")
for name, o, v in [("Pure-LGBM", oof_pl, val_pl), ("Pure-CatBoost", oof_pc, val_pc), ("Pure-XGBoost", oof_px, val_px)]:
    print(f"  {name:14s}: OOF={rmse(y_tr, o):.5f}, Valid={rmse(y_va, v):.5f}, Corr(GP_v3, {name})={np.corrcoef(val_gp, v)[0,1]:.4f}")
print(f"  50% GP_v3 + 50% Pure-GBDT-avg: Valid={rmse(y_va, 0.5*val_gp + 0.5*(val_pl+val_pc+val_px)/3):.5f}")
print(f"  30% GP_v3 + 70% Res-LGBM:      Valid={rmse(y_va, 0.3*val_gp + 0.7*val_rl):.5f}")
