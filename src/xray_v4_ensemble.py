import os
import sys
import glob
import warnings
warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "py_pkgs"))
sys.path.insert(0, PROJECT_DIR)
PRED_DIR = os.path.join(PROJECT_DIR, "predictions")
CACHE_DIR = os.path.join(PROJECT_DIR, "data_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import RidgeCV
from src.utils import load_data, get_known_cell_folds, rmse, load_preds

data = load_data()
train, valid = data["train"], data["valid"]
y_tr = train["target"].values.astype(np.float64)
y_va = valid["target"].values.astype(np.float64)
folds_10 = get_known_cell_folds(train, n_splits=10, seed=42)
tr_d = train["d_idx"].values
va_d = valid["d_idx"].values
tr_c = train["kc_idx"].values
va_c = valid["kc_idx"].values

# Load all v4_* models + key base10f & v2 diverse models
prefixes = ("v4_", "base10f_", "m30_gp3_plus_2dkron")
model_names = []
for fp in sorted(glob.glob(os.path.join(PRED_DIR, "*.npz"))):
    nm = os.path.basename(fp)[:-4]
    if nm.startswith(prefixes) or nm in ["v2_xgb_d5", "v2_xgb_d6", "v2_lgb_d6", "v2_gpu_plr_resnet"]:
        if nm == "gp_v3_matrices":
            continue
        model_names.append(nm)

oofs, vals, valid_names = [], [], []
print("=== AVAILABLE MODELS SUMMARY ===")
for nm in model_names:
    try:
        o, v = load_preds(nm)
        if len(o) != len(y_tr) or len(v) != len(y_va):
            continue
        if np.isnan(o).any() or np.isnan(v).any():
            continue
        osc, vsc = rmse(y_tr, o), rmse(y_va, v)
        print(f"  {nm:28s}: OOF={osc:.5f} | Valid={vsc:.5f}")
        oofs.append(o); vals.append(v); valid_names.append(nm)
    except Exception as e:
        print(f"  Skip {nm}: {e}")

O = np.column_stack(oofs)
V = np.column_stack(vals)
M = len(valid_names)

# 1. Nested 10-fold Non-Negative Convex Ensemble (strictly zero-leak OOF weight selection!)
def fit_simplex(X, y, l2=1e-3):
    m = X.shape[1]
    def obj(w):
        r = X @ w - y
        return np.mean(r * r) + l2 * np.sum(w * w)
    def jac(w):
        r = X @ w - y
        return (2.0 / len(y)) * (X.T @ r) + 2.0 * l2 * w
    res = minimize(obj, np.ones(m) / m, jac=jac, method="SLSQP",
                   bounds=[(0.0, 1.0)] * m,
                   constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0})
    return res.x

ens_oof_nn = np.zeros(len(y_tr))
w_folds = np.zeros((10, M))
for f in range(10):
    tr_m, va_m = folds_10 != f, folds_10 == f
    wf = fit_simplex(O[tr_m], y_tr[tr_m], l2=5e-4)
    w_folds[f] = wf
    ens_oof_nn[va_m] = O[va_m] @ wf
w_mean = w_folds.mean(axis=0)
ens_val_nn = V @ w_mean

print(f"\n=== 1. NESTED 10F SIMPLEX ENSEMBLE (ALL {M} MODELS) ===")
print(f"  Nested 10F OOF = {rmse(y_tr, ens_oof_nn):.5f} | Valid = {rmse(y_va, ens_val_nn):.5f}")
for nm, w in sorted(zip(valid_names, w_mean), key=lambda x: -x[1]):
    if w >= 0.005:
        print(f"    w={w:.4f}  {nm}")

# 2. V4-Only Nested 10F Simplex Ensemble + Ridge Meta
v4_idx = [i for i, nm in enumerate(valid_names) if nm.startswith("v4_")]
if len(v4_idx) >= 2:
    Ov4, Vv4 = O[:, v4_idx], V[:, v4_idx]
    v4_names = [valid_names[i] for i in v4_idx]
    oof_v4 = np.zeros(len(y_tr))
    wf4 = np.zeros((10, len(v4_idx)))
    for f in range(10):
        tr_m, va_m = folds_10 != f, folds_10 == f
        wf4[f] = fit_simplex(Ov4[tr_m], y_tr[tr_m], l2=5e-4)
        oof_v4[va_m] = Ov4[va_m] @ wf4[f]
    val_v4 = Vv4 @ wf4.mean(0)
    print(f"\n=== 2. V4-ONLY NESTED SIMPLEX ENSEMBLE ({len(v4_idx)} MODELS) ===")
    print(f"  Nested 10F OOF = {rmse(y_tr, oof_v4):.5f} | Valid = {rmse(y_va, val_v4):.5f}")

# 3. Regularized Ridge (unconstrained affine) nested 10F
ens_oof_r = np.zeros(len(y_tr))
ens_val_r = np.zeros(len(y_va))
for f in range(10):
    tr_m, va_m = folds_10 != f, folds_10 == f
    rc = RidgeCV(alphas=np.logspace(0, 5, 30)).fit(O[tr_m], y_tr[tr_m])
    ens_oof_r[va_m] = rc.predict(O[va_m])
    ens_val_r += rc.predict(V) / 10.0
print(f"\n=== 3. NESTED 10F RIDGECV ENSEMBLE ===")
print(f"  Nested 10F OOF = {rmse(y_tr, ens_oof_r):.5f} | Valid = {rmse(y_va, ens_val_r):.5f}")

# 4. Deep Residual X-Ray on the Best Nested Ensemble!
p_oof = ens_oof_nn
p_val = ens_val_nn
res_oof = y_tr - p_oof
res_val = y_va - p_val

print(f"\n=== 4. DEEP ERROR X-RAY ON ENSEMBLE (Valid={rmse(y_va, p_val):.5f}) ===")
bins = [(-10, -2.5), (-2.5, -1.5), (-1.5, -0.5), (-0.5, 0.5), (0.5, 1.5), (1.5, 10)]
print("  By predicted bin (OOF -> Valid):")
for lo, hi in bins:
    mo = (p_oof >= lo) & (p_oof < hi)
    mv = (p_val >= lo) & (p_val < hi)
    if mv.sum() > 20:
        print(f"    [{lo:+4.1f}, {hi:+4.1f}): n_va={mv.sum():5d} | OOF bias={res_oof[mo].mean():+.4f} rmse={np.sqrt(np.mean(res_oof[mo]**2)):.4f} | Val bias={res_val[mv].mean():+.4f} rmse={np.sqrt(np.mean(res_val[mv]**2)):.4f}")

# Top 12 hardest drugs on Valid (and OOF)
df_err = pd.DataFrame({"d": va_d, "e2": res_val**2, "e": res_val, "y": y_va, "p": p_val})
d_agg = df_err.groupby("d").agg(n=("e2", "count"), rmse=("e2", lambda s: np.sqrt(s.mean())), bias=("e", "mean"), y_std=("y", "std"))
print("\n  Top 12 hardest drugs on Valid:")
print(d_agg.sort_values("rmse", ascending=False).head(12).to_string())

# Check residual correlation with V4 features on OOF!
X_tr_v4 = pd.read_pickle(os.path.join(CACHE_DIR, "X_tr_v4_clean.pkl"))
corrs = []
for c in X_tr_v4.columns:
    if c in ["drug_id", "tissue_id"]: continue
    v = np.nan_to_num(X_tr_v4[c].values.astype(np.float64), nan=0.0)
    if v.std() < 1e-8: continue
    r = np.corrcoef(v, res_oof)[0, 1]
    corrs.append((abs(r), r, c))
corrs.sort(reverse=True)
print("\n  Top 10 linear residual correlations on OOF:")
for _, r, c in corrs[:10]:
    print(f"    {c:26s}: r={r:+.5f}")
