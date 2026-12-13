import os, sys
PROJECT_DIR = r"C:\Users\17507\.gemini\antigravity\scratch\cs3308-drug-response"
sys.path.insert(0, PROJECT_DIR)

import numpy as np
import pandas as pd
from src.utils import load_data, build_matrix, rmse, load_preds

data = load_data()
tr, va = data["train"], data["valid"]
y_tr, y_va = tr["target"].values, va["target"].values
tr_c, tr_d = tr["kc_idx"].values, tr["d_idx"].values
va_c, va_d = va["kc_idx"].values, va["d_idx"].values

models = [
    ("base10f_m_gp3", "GP3-10F"),
    ("m25_res_catboost", "V1-ResCat"),
    ("v2_lgb_d6", "V2-LGB-d6"),
    ("v2_lgb_extratrees", "V2-LGB-ET"),
    ("v2_lgb_huber", "V2-LGB-Hub"),
    ("v2_xgb_d5", "V2-XGB-d5"),
]
# Also load any newer finished models dynamically!
for fn, lbl in [
    ("v2_xgb_d6", "V2-XGB-d6"),
    ("v2_cat_d6", "V2-Cat-d6"),
    ("v2_cat_d7", "V2-Cat-d7"),
    ("v2_cat_lossguide", "V2-Cat-LG"),
    ("v2_cat_direct_d6", "V2-Cat-Dir"),
    ("v2_gpu_plr_resnet", "V2-GPU-PLR"),
    ("v2_gpu_dcnv2", "V2-GPU-DCN"),
    ("v2_gpu_ft_transformer", "V2-GPU-FT"),
]:
    if os.path.exists(os.path.join(PROJECT_DIR, "predictions", f"{fn}.npz")):
        models.append((fn, lbl))

O_list, V_list, names = [], [], []
print("=== AVAILABLE MODELS SO FAR ===")
for fn, lbl in models:
    o, v = load_preds(fn)
    O_list.append(o); V_list.append(v); names.append(lbl)
    print(f"  {lbl:14s}: OOF={rmse(y_tr, o):.5f} | Valid={rmse(y_va, v):.5f}")

# Blend of V2 models only (indices >= 2)
O_v2 = np.column_stack(O_list[2:])
V_v2 = np.column_stack(V_list[2:])
print(f"\nEqual blend of {len(O_list)-2} V2 models: OOF={rmse(y_tr, O_v2.mean(1)):.5f} | Valid={rmse(y_va, V_v2.mean(1)):.5f}")

# Non-negative least squares blend fit strictly on OOF!
from scipy.optimize import minimize
O_m = np.column_stack(O_list[1:])  # exclude raw GP3
V_m = np.column_stack(V_list[1:])
k = O_m.shape[1]
res = minimize(lambda w: rmse(y_tr, O_m @ w), np.ones(k)/k, bounds=[(0, 1)]*k,
               constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0})
w = res.x
print("NNLS weights (fit on OOF):", dict(zip(names[1:], np.round(w, 3))))
o_ens = O_m @ w
v_ens = V_m @ w
print(f"NNLS Blend: OOF={rmse(y_tr, o_ens):.5f} | Valid={rmse(y_va, v_ens):.5f}")

# Calibration slope check on NNLS blend
sl_o, ic_o = np.polyfit(o_ens, y_tr, 1)
sl_v, ic_v = np.polyfit(v_ens, y_va, 1)
print(f"Calibration slope: OOF={sl_o:.4f} (int={ic_o:+.4f}), Valid={sl_v:.4f} (int={ic_v:+.4f}) -> Valid@OOF_cal={rmse(y_va, sl_o*v_ens+ic_o):.5f}")

# Binned calibration on v_ens
print("\n=== BINNED CALIBRATION OF CURRENT V2 ENSEMBLE ===")
bins = [-6, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 6]
for b0, b1 in zip(bins[:-1], bins[1:]):
    m = (v_ens >= b0) & (v_ens < b1)
    if m.sum() > 0:
        print(f"  pred in [{b0:4.1f},{b1:4.1f}): n={m.sum():4d} | mean_p={v_ens[m].mean():+.3f}, mean_y={y_va[m].mean():+.3f}, bias={(y_va[m]-v_ens[m]).mean():+.4f}, RMSE={rmse(y_va[m], v_ens[m]):.4f}")

# Check 2-ms 2D Bicluster Residual Smoother ON TOP OF THIS V2 ENSEMBLE!!
R_full = build_matrix(tr, 491, 232)
df_e = tr[["kc_idx", "d_idx"]].copy()
df_e["e"] = y_tr - o_ens
E_full = build_matrix(df_e, 491, 232, col="e")
M_full = (~np.isnan(E_full)).astype(np.float64)
E0 = np.nan_to_num(E_full, nan=0.0)

def corr_m(Mat, m_sh=15.0):
    Mm = ~np.isnan(Mat)
    mu = np.nan_to_num(np.nanmean(Mat, axis=0), nan=0.0)
    Yc = np.where(Mm, Mat - mu, 0.0)
    cnt = Mm.T.astype(float) @ Mm.astype(float)
    vi = (Yc**2).T @ Mm.astype(float)
    c = (Yc.T @ Yc) / np.sqrt(np.maximum(vi * vi.T, 1e-8))
    c = c * (cnt / (cnt + m_sh))
    np.fill_diagonal(c, 1.0)
    return np.nan_to_num(c, nan=0.0)

R_res = R_full - np.nanmean(R_full, axis=1, keepdims=True)
Sd = np.maximum(0.5*corr_m(R_full) + 0.5*corr_m(R_res), 0.0)
Sc = np.maximum(0.6*corr_m(R_res.T, 20.0) + 0.4*corr_m(R_full.T, 20.0), 0.0)
print("\n=== CHECK 2D BICLUSTER SMOOTHER ON TOP OF V2 ENSEMBLE RESIDUALS ===")
for p in [4, 6, 8]:
    Kc, Kd = Sc**p, Sd**p
    num = (Kc @ E0) @ Kd.T - E0
    den = (Kc @ M_full) @ Kd.T - M_full
    for lam in [0.1, 0.5, 2.0, 8.0]:
        ev = num[va_c, va_d] / (den[va_c, va_d] + lam)
        print(f"  pow={p}, lam={lam:3.1f}: Valid = {rmse(y_va, v_ens + ev):.5f}")
