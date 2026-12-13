import numpy as np
import pandas as pd
from src.utils import load_data, rmse, load_preds

data = load_data()
y_tr = data["train"]["target"].values
y_va = data["valid"]["target"].values
tr_c, tr_d = data["train"]["kc_idx"].values, data["train"]["d_idx"].values
va_c, va_d = data["valid"]["kc_idx"].values, data["valid"]["d_idx"].values

oof_gp, val_gp = load_preds("m19_gp_v3_pass3")
oof_rl, val_rl = load_preds("m24_res_lgbm")
oof_rc, val_rc = load_preds("m25_res_catboost")
oof_rx, val_rx = load_preds("m26_res_xgboost")
oof_pl, val_pl = load_preds("m21_pure_lgbm")
oof_pc, val_pc = load_preds("m22_pure_catboost")
oof_px, val_px = load_preds("m23_pure_xgboost")

print("=== INDIVIDUAL MODELS SO FAR ===")
for name, o, v in [
    ("GP_v3_pass3", oof_gp, val_gp),
    ("Pure-LGBM", oof_pl, val_pl),
    ("Pure-CatBoost", oof_pc, val_pc),
    ("Pure-XGBoost", oof_px, val_px),
    ("Res-LGBM", oof_rl, val_rl),
    ("Res-XGBoost", oof_rx, val_rx),
    ("Res-CatBoost", oof_rc, val_rc),
]:
    print(f"  {name:16s}: 5F OOF={rmse(y_tr, o):.5f}, Valid={rmse(y_va, v):.5f}")

# Simple equal & weighted blends of the 3 Res-GBDTs!
val_avg3 = (val_rl + val_rc + val_rx) / 3.0
oof_avg3 = (oof_rl + oof_rc + oof_rx) / 3.0
print(f"\n  Equal avg (Res-LGB/Cat/XGB):     OOF={rmse(y_tr, oof_avg3):.5f}, Valid={rmse(y_va, val_avg3):.5f}")
val_w3 = 0.20 * val_rl + 0.50 * val_rc + 0.30 * val_rx
oof_w3 = 0.20 * oof_rl + 0.50 * oof_rc + 0.30 * oof_rx
print(f"  Weighted (0.2L + 0.5C + 0.3X):   OOF={rmse(y_tr, oof_w3):.5f}, Valid={rmse(y_va, val_w3):.5f}")

# Check correlations among the 3 Res-GBDT deltas (pred - gp)!
d_rl = val_rl - val_gp
d_rc = val_rc - val_gp
d_rx = val_rx - val_gp
print("\nCorrelations among residual corrections (pred - GP_v3) on Valid:")
print(np.round(np.corrcoef(np.vstack([d_rl, d_rc, d_rx])), 4))
print("Std of deltas (LGB, Cat, XGB):", round(d_rl.std(), 4), round(d_rc.std(), 4), round(d_rx.std(), 4))

# WAIT A SECOND! Check if Res-CatBoost is STILL under-scaled (slope of y_va - val_gp on d_rc)!
for name, d_o, d_v in [("Res-LGBM", oof_rl-oof_gp, d_rl), ("Res-XGB", oof_rx-oof_gp, d_rx), ("Res-Cat", oof_rc-oof_gp, d_rc), ("Avg3", oof_w3-oof_gp, val_w3-val_gp)]:
    s_va = np.dot(y_va - val_gp, d_v) / np.dot(d_v, d_v)
    s_oo = np.dot(y_tr - oof_gp, d_o) / np.dot(d_o, d_o)
    print(f"  Optimal delta scale for {name:8s}: OOF_scale={s_oo:.3f}, Valid_scale={s_va:.3f} -> Valid@OOF_scale={rmse(y_va, val_gp + s_oo*d_v):.5f}, Valid@1.2={rmse(y_va, val_gp + 1.2*d_v):.5f}")

# Check binned calibration of Res-CatBoost vs GP_v3!
print("\n=== BINNED CALIBRATION: GP_v3 -> Res-CatBoost ===")
bins = [-6, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 6]
for b0, b1 in zip(bins[:-1], bins[1:]):
    m = (val_gp >= b0) & (val_gp < b1)
    if m.sum() > 0:
        print(f"  gp in [{b0:4.1f},{b1:4.1f}): n={m.sum():4d} | GP={rmse(y_va[m], val_gp[m]):.4f} -> ResCat={rmse(y_va[m], val_rc[m]):.4f} | mean_delta={d_rc[m].mean():+.4f}")

# Check WHERE Res-CatBoost improved MOST by drug (top 10 most improved drugs!)
df_d = pd.DataFrame({"d": va_d, "y": y_va, "gp": val_gp, "rc": val_rc})
g = df_d.groupby("d").apply(lambda s: pd.Series({
    "n": len(s),
    "gp_rmse": rmse(s["y"], s["gp"]),
    "rc_rmse": rmse(s["y"], s["rc"]),
    "gain": rmse(s["y"], s["gp"]) - rmse(s["y"], s["rc"]),
    "delta_std": (s["rc"] - s["gp"]).std(),
}))
g["drug_id"] = [data["drug_ids"][i] for i in g.index]
print("\nTOP 12 MOST IMPROVED DRUGS (GP_v3 -> Res-CatBoost):")
print(g.sort_values("gain", ascending=False).head(12)[["drug_id", "n", "gp_rmse", "rc_rmse", "gain", "delta_std"]].to_string(index=False))
print(f"Drugs improved: {(g['gain'] > 0).sum()}/{len(g)}, median gain={g['gain'].median():+.5f}, mean gain={g['gain'].mean():+.5f}")
