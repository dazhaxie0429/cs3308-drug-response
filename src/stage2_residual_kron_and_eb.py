import os
import sys
import glob
import time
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
from scipy.spatial.distance import cdist
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse, load_preds, save_preds

data = load_data()
train, valid, kcells, drugs = data["train"], data["valid"], data["kcells"], data["drugs"]
N, P = len(data["known_cell_ids"]), len(data["drug_ids"])
y_tr = train["target"].values.astype(np.float64)
y_va = valid["target"].values.astype(np.float64)
tr_c, tr_d = train["kc_idx"].values, train["d_idx"].values
va_c, va_d = valid["kc_idx"].values, valid["d_idx"].values
folds_10 = get_known_cell_folds(train, n_splits=10, seed=42)
R_full = build_matrix(train, N, P)

# =====================================================================
# 1. Load All Clean V5, V4 (excluding purenum/leaking V2), & Base20F Models
# =====================================================================
all_files = sorted(glob.glob(os.path.join(PRED_DIR, "*.npz")))
v5_names, v4_names, base_names = [], [], []
for fp in all_files:
    nm = os.path.basename(fp)[:-4]
    if nm.startswith("v5_"):
        v5_names.append(nm)
    elif nm.startswith("v4_") and ("purenum" not in nm):
        v4_names.append(nm)
    elif nm.startswith("base20f_") or nm in ["m30_gp3_plus_2dkron"]:
        base_names.append(nm)

def load_group(names):
    O, V, kept = [], [], []
    for nm in names:
        try:
            o, v = load_preds(nm)
            if len(o) == len(y_tr) and len(v) == len(y_va) and (not np.isnan(o).any()) and (not np.isnan(v).any()):
                O.append(o); V.append(v); kept.append(nm)
        except Exception:
            pass
    return (np.column_stack(O) if O else np.empty((len(y_tr), 0)),
            np.column_stack(V) if V else np.empty((len(y_va), 0)),
            kept)

O5, V5, n5 = load_group(v5_names)
O4, V4, n4 = load_group(v4_names)
Ob, Vb, nb = load_group(base_names)

print("=== ALL CLEAN MODELS LOADED ===")
for tag, O_g, V_g, ns in [("V5 CHAMPIONS", O5, V5, n5), ("V4 CLEAN", O4, V4, n4), ("PURE KERNEL/GP", Ob, Vb, nb)]:
    print(f"\n--- {tag} ({len(ns)}) ---")
    rows = [(rmse(y_va, V_g[:, i]), rmse(y_tr, O_g[:, i]), ns[i]) for i in range(len(ns))]
    for vsc, osc, nm in sorted(rows):
        print(f"  {nm:28s}: OOF={osc:.5f} | Valid={vsc:.5f}")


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


def eval_nested_simplex(O_mat, V_mat, names, label, l2=5e-4):
    M = O_mat.shape[1]
    if M == 0: return None, None, None
    oof = np.zeros(len(y_tr))
    wf = np.zeros((10, M))
    for f in range(10):
        tr_m, va_m = folds_10 != f, folds_10 == f
        wf[f] = fit_simplex(O_mat[tr_m], y_tr[tr_m], l2=l2)
        oof[va_m] = O_mat[va_m] @ wf[f]
    w_mean = wf.mean(0)
    val = V_mat @ w_mean
    print(f"\n=== {label} ({M} models, l2={l2}) ===")
    print(f"  Nested 10F OOF = {rmse(y_tr, oof):.5f} | Valid = {rmse(y_va, val):.5f}")
    for nm, w in sorted(zip(names, w_mean), key=lambda x: -x[1]):
        if w >= 0.005:
            print(f"    w={w:.4f}  {nm}")
    return oof, val, w_mean


# Evaluate V5-only, V5+V4, and V5+V4+GP across regularization strengths
oof_v5, val_v5, w_v5 = eval_nested_simplex(O5, V5, n5, "V5-ONLY NESTED SIMPLEX", l2=5e-4)
O_all = np.hstack([O5, O4, Ob])
V_all = np.hstack([V5, V4, Vb])
n_all = n5 + n4 + nb
oof_all, val_all, w_all = eval_nested_simplex(O_all, V_all, n_all, "V5 + V4 + GP NESTED SIMPLEX (l2=5e-4)", l2=5e-4)
oof_all2, val_all2, w_all2 = eval_nested_simplex(O_all, V_all, n_all, "V5 + V4 + GP NESTED SIMPLEX (l2=5e-3)", l2=5e-3)

# =====================================================================
# 2. Family-Level Diversity Matrix (Residual vs GP3 on Valid)
# =====================================================================
_, gp_va = load_preds("base20f_m_gp3")
fams = {
    "V5_LGB": [i for i, nm in enumerate(n5) if nm.startswith("v5_lgb_")],
    "V5_CAT": [i for i, nm in enumerate(n5) if nm.startswith("v5_cat_")],
    "V5_XGB": [i for i, nm in enumerate(n5) if nm.startswith("v5_xgb_")],
    "V5_NN":  [i for i, nm in enumerate(n5) if nm.startswith("v5_gpu_")],
    "V4_ALL": [i for i, nm in enumerate(n4)],
}
fam_o, fam_v, fam_n = [], [], []
print("\n=== FAMILY CHAMPIONS SUMMARY ===")
for fn, idxs in fams.items():
    if not idxs: continue
    if fn == "V4_ALL":
        fo, fv = O4.mean(1), V4.mean(1)
    else:
        fo, fv = O5[:, idxs].mean(1), V5[:, idxs].mean(1)
    print(f"  {fn:10s} ({len(idxs):2d} models): OOF={rmse(y_tr, fo):.5f} | Valid={rmse(y_va, fv):.5f}")
    fam_o.append(fo); fam_v.append(fv); fam_n.append(fn)
if len(fam_n) >= 2:
    FO = np.column_stack(fam_o); FV = np.column_stack(fam_v)
    R_fam = FV - gp_va[:, None]
    print("\n  Family Residual Correlation Matrix (vs m_gp3 on Valid):")
    print(pd.DataFrame(np.round(np.corrcoef(R_fam.T), 4), index=fam_n, columns=fam_n).to_string())

# =====================================================================
# 3. Hierarchical Per-Drug Empirical-Bayes Meta-Stacker (Strictly Nested 10F!)
# =====================================================================
# Select active top models (w >= 0.005 in global simplex) for clean EB per-drug shrinkage!
use_mat_O, use_mat_V, use_names, p_base_oof, p_base_val = O5, V5, n5, oof_v5, val_v5
if oof_all is not None and rmse(y_tr, oof_all) < rmse(y_tr, oof_v5):
    use_mat_O, use_mat_V, use_names, p_base_oof, p_base_val = O_all, V_all, n_all, oof_all, val_all

print("\n=== 3. HIERARCHICAL PER-DRUG EMPIRICAL-BAYES META-STACKING (NESTED 10F) ===")
top_idx = [i for i, w in enumerate(fit_simplex(use_mat_O, y_tr, l2=5e-4)) if w >= 0.01]
if len(top_idx) >= 2:
    Ot, Vt = use_mat_O[:, top_idx], use_mat_V[:, top_idx]
    K_m = Ot.shape[1]
    I_m = np.eye(K_m)
    for lam_eb in [50.0, 150.0, 400.0, 1000.0, 3000.0]:
        eb_oof = np.zeros(len(y_tr))
        eb_val = np.zeros(len(y_va))
        for f in range(10):
            tr_m, va_m = folds_10 != f, folds_10 == f
            w_g = fit_simplex(Ot[tr_m], y_tr[tr_m], l2=1e-3)
            # Per-drug closed-form Ridge shrunk toward w_g!
            W_d = np.tile(w_g, (P, 1))
            for d in range(P):
                md = tr_m & (tr_d == d)
                if md.sum() < 10: continue
                Xd = Ot[md]; yd = y_tr[md]
                # Solve (Xd^T Xd + lam_eb I) w_d = Xd^T yd + lam_eb w_g
                wd = np.linalg.solve(Xd.T @ Xd + lam_eb * I_m, Xd.T @ yd + lam_eb * w_g)
                # Normalize weights to sum to 1 softly? Keep exact Ridge solution!
                W_d[d] = wd
            eb_oof[va_m] = np.sum(Ot[va_m] * W_d[tr_d[va_m]], axis=1)
            eb_val += np.sum(Vt * W_d[va_d], axis=1) / 10.0
        print(f"  Per-Drug EB Ridge (lam_eb={lam_eb:6.1f}, K={K_m}): Nested OOF={rmse(y_tr, eb_oof):.5f} | Valid={rmse(y_va, eb_val):.5f}")

# =====================================================================
# 4. Stage-2 Localized 2D Kronecker & Strict Off-Diagonal Residual Boosting!
# =====================================================================
print("\n=== 4. STAGE-2 2D RESIDUAL SMOOTHER ON ENSEMBLE RESIDUALS (y - P_ens) ===")
e_tr = y_tr - p_base_oof
df_e = train[["kc_idx", "d_idx"]].copy()
df_e["e"] = e_tr
E_full = build_matrix(df_e, N, P, col="e")

# Build similarities strictly from R_obs!
expr_cols = [c for c in kcells.columns if c.startswith("expr_")]
X_expr = kcells[expr_cols].values.astype(np.float64)
X_expr = (X_expr - X_expr.mean(0)) / (np.sqrt(np.mean(np.sum((X_expr - X_expr.mean(0))**2, axis=1))) + 1e-8)
d2_e = cdist(X_expr, X_expr, "sqeuclidean")
K_c_expr = np.exp(-d2_e / (np.median(d2_e) + 1e-8))
tis_c = pd.Categorical(kcells["tissue_id"]).codes
SAME_TIS = (tis_c[:, None] == tis_c[None, :]).astype(np.float64)
fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
FP = drugs[fp_cols].values.astype(np.float64)
dot_fp = FP @ FP.T; n_fp = FP.sum(1)
K_d_tan = dot_fp / np.maximum(n_fp[:, None] + n_fp[None, :] - dot_fp, 1e-8)

def corr_m(Mat, m_sh=18.0):
    Mm = ~np.isnan(Mat); mu = np.nan_to_num(np.nanmean(Mat, axis=0), nan=0.0)
    Yc = np.where(Mm, Mat - mu, 0.0)
    cnt = Mm.T.astype(float) @ Mm.astype(float)
    vi = (Yc ** 2).T @ Mm.astype(float)
    c = (Yc.T @ Yc) / np.sqrt(np.maximum(vi * vi.T, 1e-8)) * (cnt / (cnt + m_sh))
    np.fill_diagonal(c, 1.0)
    return np.nan_to_num(c, nan=0.0)

def get_sim(R_obs):
    R_res = R_obs - np.nanmean(R_obs, axis=1, keepdims=True)
    Sd = 0.45 * np.maximum(corr_m(R_obs, 15.0), 0.0) + 0.45 * np.maximum(corr_m(R_res, 15.0), 0.0) + 0.10 * K_d_tan
    Sc = 0.45 * np.maximum(corr_m(R_res.T, 20.0), 0.0) + 0.25 * np.maximum(corr_m(R_obs.T, 20.0), 0.0) + 0.22 * K_c_expr + 0.08 * SAME_TIS
    return Sc, Sd

def make_psd(K):
    K = 0.5 * (K + K.T); ev, ec = np.linalg.eigh(K)
    return (ec * np.maximum(ev, 1e-4)) @ ec.T

def solve_kron_e(E_obs, Sc, Sd, lam=4.0):
    M = ~np.isnan(E_obs); r_obs = np.where(M, E_obs, 0.0)
    terms = [(0.3, make_psd(Sc**2), make_psd(Sd**2)), (0.6, make_psd(Sc**4), make_psd(Sd**4)), (0.6, make_psd(Sc**8), make_psd(Sd**8))]
    def mv(V):
        out = np.zeros_like(V)
        for w, Kc, Kd in terms: out += w * ((Kc @ V) @ Kd.T)
        return out
    dk = sum(w * np.outer(np.diag(Kc), np.diag(Kd)) for w, Kc, Kd in terms)
    inv_d = np.where(M, 1.0 / (dk + lam), 0.0)
    x = np.zeros((N, P)); r = r_obs.copy(); z = inv_d * r; p = z.copy(); rz = np.sum(r * z); bn = np.sqrt(np.sum(r_obs**2)) + 1e-12
    for _ in range(55):
        Ap = np.where(M, mv(p) + lam * p, 0.0); pAp = np.sum(p * Ap)
        if pAp <= 1e-20: break
        a = rz / pAp; x += a * p; r -= a * Ap
        if np.sqrt(np.sum(r*r)) / bn < 1e-5: break
        z = inv_d * r; rzn = np.sum(r * z); p = z + (rzn / (rz + 1e-20)) * p; rz = rzn
    return mv(x)

# Precompute fold Sc, Sd, E_tr
f_sk = []
for f in range(10):
    tr_m = folds_10 != f
    Sc, Sd = get_sim(build_matrix(train[tr_m], N, P))
    f_sk.append((build_matrix(df_e[tr_m], N, P, col="e"), Sc, Sd))
Sc_f, Sd_f = get_sim(R_full)

# Test Strict Off-Diagonal 2D NW Smoother (zero self-cell AND zero self-drug!)
for pw in [4, 6, 8]:
    for alpha in [0.25, 0.50, 0.75, 1.0]:
        oof_s = np.zeros(len(y_tr))
        for f in range(10):
            E_tr, Sc, Sd = f_sk[f]
            Mf = (~np.isnan(E_tr)).astype(float); E0 = np.where(~np.isnan(E_tr), E_tr, 0.0)
            Sco = Sc.copy(); np.fill_diagonal(Sco, 0.0); Sdo = Sd.copy(); np.fill_diagonal(Sdo, 0.0)
            Wc, Wd = Sco ** pw, Sdo ** pw
            delta = ((Wc @ E0) @ Wd) / ((Wc @ Mf) @ Wd + 1e-4)
            m = folds_10 == f
            oof_s[m] = p_base_oof[m] + alpha * delta[tr_c[m], tr_d[m]]
        Mf = (~np.isnan(E_full)).astype(float); E0 = np.where(~np.isnan(E_full), E_full, 0.0)
        Sco = Sc_f.copy(); np.fill_diagonal(Sco, 0.0); Sdo = Sd_f.copy(); np.fill_diagonal(Sdo, 0.0)
        Wc, Wd = Sco ** pw, Sdo ** pw
        delta_f = ((Wc @ E0) @ Wd) / ((Wc @ Mf) @ Wd + 1e-4)
        val_s = p_base_val + alpha * delta_f[va_c, va_d]
        if alpha in [0.50, 1.0]:
            print(f"  Off-Diag 2D-NW (p={pw}, a={alpha:.2f}): OOF={rmse(y_tr, oof_s):.5f} | Valid={rmse(y_va, val_s):.5f}")

# Test Multi-Scale 2D Kronecker GP on E_v5!
for lam in [2.0, 5.0, 10.0, 20.0]:
    oof_k = np.zeros(len(y_tr))
    for f in range(10):
        E_tr, Sc, Sd = f_sk[f]
        P_e = solve_kron_e(E_tr, Sc, Sd, lam=lam)
        m = folds_10 == f
        oof_k[m] = p_base_oof[m] + P_e[tr_c[m], tr_d[m]]
    P_ef = solve_kron_e(E_full, Sc_f, Sd_f, lam=lam)
    val_k = p_base_val + P_ef[va_c, va_d]
    print(f"  2D Kron GP on E_ens (lam={lam:4.1f}): OOF={rmse(y_tr, oof_k):.5f} | Valid={rmse(y_va, val_k):.5f}")
