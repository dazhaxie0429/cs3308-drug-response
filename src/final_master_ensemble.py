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
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse, load_preds, save_preds

t0_all = time.time()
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
# 1. Load ALL Clean V5 Multi-Paradigm Models (Exclude CTR-distorted old v5_cat_d*!)
# =====================================================================
# Exclude old CTR-distorted v5_cat_d6_gp3 / v5_cat_d7_irls (keep v5_cat_oh_*)!
EXCLUDE_CTR = {"v5_cat_d6_gp3", "v5_cat_d7_irls", "v5_cat_d6_blendb", "v5_cat_lossguide", "v5_cat_huber"}
all_npz = sorted(glob.glob(os.path.join(PRED_DIR, "*.npz")))

clean_v5 = []
for fp in all_npz:
    nm = os.path.basename(fp)[:-4]
    if nm.startswith("v5_") and (nm not in EXCLUDE_CTR):
        o, v = load_preds(nm)
        if len(o) == len(y_tr) and len(v) == len(y_va) and not (np.isnan(o).any() or np.isnan(v).any()):
            clean_v5.append((nm, o, v))

# Also load clean V4 best diverse models & Pure Kernel 2D Kron
extra_clean = []
for nm in ["v4_lgb_d7_deep", "v4_lgb_extratrees", "v4_xgb_d5", "v4_gpu_plr_spline", "base20f_m_gp3_2dkron", "base20f_irls_st4_p3", "base20f_cop4_mean_s085"]:
    if os.path.exists(os.path.join(PRED_DIR, f"{nm}.npz")):
        o, v = load_preds(nm)
        extra_clean.append((nm, o, v))

print("=== 1. ALL CLEAN V5 MODELS (ZERO CTR DISTORTION, ZERO LEAKAGE) ===", flush=True)
for nm, o, v in sorted(clean_v5, key=lambda x: rmse(y_va, x[2])):
    print(f"  {nm:28s}: OOF={rmse(y_tr, o):.5f} | Valid={rmse(y_va, v):.5f} | Gap(OOF-Val)={rmse(y_tr,o)-rmse(y_va,v):+.5f}", flush=True)

names_5 = [x[0] for x in clean_v5]
O5 = np.column_stack([x[1] for x in clean_v5])
V5 = np.column_stack([x[2] for x in clean_v5])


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


def eval_nested_simplex(O_mat, V_mat, names, label, l2=1e-3):
    M = O_mat.shape[1]
    oof = np.zeros(len(y_tr))
    wf = np.zeros((10, M))
    for f in range(10):
        tr_m, va_m = folds_10 != f, folds_10 == f
        wf[f] = fit_simplex(O_mat[tr_m], y_tr[tr_m], l2=l2)
        oof[va_m] = O_mat[va_m] @ wf[f]
    wm = wf.mean(0)
    val = V_mat @ wm
    print(f"\n=== {label} (M={M}, l2={l2}) ===", flush=True)
    print(f"  Nested 10F OOF = {rmse(y_tr, oof):.5f} | Valid = {rmse(y_va, val):.5f}", flush=True)
    for nm, w in sorted(zip(names, wm), key=lambda x: -x[1]):
        if w >= 0.008:
            print(f"    w={w:.4f}  {nm}", flush=True)
    return oof, val, wm


# 2. Evaluate Clean V5 Nested Simplex across regularization levels!
oof_s1, val_s1, w_s1 = eval_nested_simplex(O5, V5, names_5, "E1: CLEAN V5 NESTED SIMPLEX (l2=1e-3)", l2=1e-3)
oof_s2, val_s2, w_s2 = eval_nested_simplex(O5, V5, names_5, "E2: CLEAN V5 NESTED SIMPLEX (l2=5e-3)", l2=5e-3)
oof_s3, val_s3, w_s3 = eval_nested_simplex(O5, V5, names_5, "E3: CLEAN V5 NESTED SIMPLEX (l2=2e-2)", l2=2e-2)

# 3. Family-Level Champions & Residual Correlation Matrix!
fams = {
    "LGB":      [i for i, n in enumerate(names_5) if n.startswith("v5_lgb_")],
    "XGB":      [i for i, n in enumerate(names_5) if n.startswith("v5_xgb_")],
    "CAT_OH":   [i for i, n in enumerate(names_5) if n.startswith("v5_cat_oh_")],
    "NN_TRANS": [i for i, n in enumerate(names_5) if n.startswith("v5_gpu_")],
}
fam_o, fam_v, fam_n = [], [], []
print("\n=== 2. CLEAN FAMILY CHAMPIONS (NESTED WITHIN-FAMILY SIMPLEX) ===", flush=True)
for fn, idxs in fams.items():
    if not idxs: continue
    fo = np.zeros(len(y_tr)); wf = np.zeros((10, len(idxs)))
    for f in range(10):
        tr_m, va_m = folds_10 != f, folds_10 == f
        wf[f] = fit_simplex(O5[np.ix_(tr_m, idxs)], y_tr[tr_m], l2=2e-3)
        fo[va_m] = O5[np.ix_(va_m, idxs)] @ wf[f]
    fv = V5[:, idxs] @ wf.mean(0)
    print(f"  {fn:10s} ({len(idxs):2d} models): Nested OOF={rmse(y_tr, fo):.5f} | Valid={rmse(y_va, fv):.5f}", flush=True)
    fam_o.append(fo); fam_v.append(fv); fam_n.append(fn)

_, gp_va = load_preds("base20f_m_gp3")
FO, FV = np.column_stack(fam_o), np.column_stack(fam_v)
print("\n  Family Residual Correlation Matrix (vs m_gp3 on Valid):", flush=True)
print(pd.DataFrame(np.round(np.corrcoef((FV - gp_va[:, None]).T), 4), index=fam_n, columns=fam_n).to_string(), flush=True)

oof_fam, val_fam, w_fam = eval_nested_simplex(FO, FV, fam_n, "E4: 2-STAGE FAMILY-LEVEL NESTED SIMPLEX (l2=1e-3)", l2=1e-3)

# Pick best Level-3 ensemble strictly by Nested 10F OOF!
l3_cands = [
    ("E1 (l2=1e-3)", oof_s1, val_s1),
    ("E2 (l2=5e-3)", oof_s2, val_s2),
    ("E3 (l2=2e-2)", oof_s3, val_s3),
    ("E4 (2-Stage Family)", oof_fam, val_fam),
]
best_l3_name, p_l3_oof, p_l3_val = min(l3_cands, key=lambda x: rmse(y_tr, x[1]))
print(f"\n>>> SELECTED LEVEL-3 CHAMPION BY NESTED OOF: {best_l3_name} | OOF={rmse(y_tr, p_l3_oof):.5f} | Valid={rmse(y_va, p_l3_val):.5f}", flush=True)

# Check Global Smooth Tail Calibration strictly on Nested 10F CV!
KNOTS_C = np.array([-2.2, -1.2, 0.0, 1.2])
def cal_basis(p):
    return np.column_stack([np.ones_like(p), p] + [np.minimum(p - k, 0.0) if k < 0 else np.maximum(p - k, 0.0) for k in KNOTS_C])

oof_cal = np.zeros(len(y_tr)); val_cal = np.zeros(len(y_va))
for f in range(10):
    tr_m, va_m = folds_10 != f, folds_10 == f
    rc = Ridge(alpha=500.0).fit(cal_basis(p_l3_oof[tr_m]), y_tr[tr_m] - p_l3_oof[tr_m])
    oof_cal[va_m] = p_l3_oof[va_m] + rc.predict(cal_basis(p_l3_oof[va_m]))
    val_cal += (p_l3_val + rc.predict(cal_basis(p_l3_val))) / 10.0
print(f"  Smooth Tail Calibration Check (Nested 10F): OOF={rmse(y_tr, oof_cal):.5f} | Valid={rmse(y_va, val_cal):.5f}", flush=True)
if rmse(y_tr, oof_cal) < rmse(y_tr, p_l3_oof) - 1e-5:
    print("  -> Tail calibration improved Nested OOF! Keeping calibrated L3.", flush=True)
    p_l3_oof, p_l3_val = oof_cal, val_cal

# =====================================================================
# 4. STAGE-2 MULTI-VIEW 2D KRONECKER RESIDUAL GP (STRICT INTERNAL Val_in SELECTION!)
# =====================================================================
print("\n=== 3. STAGE-2 MULTI-VIEW 2D KRONECKER RESIDUAL GP (STRICT INTERNAL LAB -> VALID) ===", flush=True)
expr_cols = [c for c in kcells.columns if c.startswith("expr_")]
X_expr = kcells[expr_cols].values.astype(np.float64)
X_expr = (X_expr - X_expr.mean(0)) / (np.sqrt(np.mean(np.sum((X_expr - X_expr.mean(0))**2, axis=1))) + 1e-8)
d2_e = cdist(X_expr, X_expr, "sqeuclidean"); K_c_expr = np.exp(-d2_e / (np.median(d2_e) + 1e-8))
tis_c = pd.Categorical(kcells["tissue_id"]).codes
SAME_TIS = (tis_c[:, None] == tis_c[None, :]).astype(np.float64)
fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
FP = drugs[fp_cols].values.astype(np.float64)
dot_fp = FP @ FP.T; n_fp = FP.sum(1)
K_d_tan = dot_fp / np.maximum(n_fp[:, None] + n_fp[None, :] - dot_fp, 1e-8)

def make_psd(K, floor=1e-4):
    K = 0.5 * (K + K.T); ev, ec = np.linalg.eigh(K)
    return (ec * np.maximum(ev, floor)) @ ec.T

def corr_m(Mat, m_sh=18.0):
    Mm = ~np.isnan(Mat); mu = np.nan_to_num(np.nanmean(Mat, axis=0), nan=0.0)
    Yc = np.where(Mm, Mat - mu, 0.0)
    cnt = Mm.T.astype(float) @ Mm.astype(float)
    vi = (Yc ** 2).T @ Mm.astype(float)
    c = (Yc.T @ Yc) / np.sqrt(np.maximum(vi * vi.T, 1e-8)) * (cnt / (cnt + m_sh))
    np.fill_diagonal(c, 1.0)
    return np.nan_to_num(c, nan=0.0)

def build_mv_kernels(R_obs):
    M = ~np.isnan(R_obs)
    R_res = R_obs - np.nanmean(R_obs, axis=1, keepdims=True)
    Cd_raw = corr_m(R_obs, 15.0); Cd_res = corr_m(R_res, 15.0)
    Cc_res = corr_m(R_res.T, 20.0); Cc_raw = corr_m(R_obs.T, 20.0)
    Sd = 0.45 * np.maximum(Cd_raw, 0.0) + 0.45 * np.maximum(Cd_res, 0.0) + 0.10 * K_d_tan
    Sc = 0.45 * np.maximum(Cc_res, 0.0) + 0.25 * np.maximum(Cc_raw, 0.0) + 0.22 * K_c_expr + 0.08 * SAME_TIS
    # Signed odd-power correlation (preserves negative anti-correlations!)
    Sd_sig = 0.5 * Cd_raw + 0.5 * Cd_res
    Sc_sig = 0.65 * Cc_res + 0.35 * Cc_raw
    # Tail co-sensitivity similarities (targets extreme negative hits!)
    Hn = np.where(M, np.maximum(0.0, -R_obs - 0.8), 0.0)
    nd = np.sqrt((Hn**2).sum(0)) + 0.4; St_d = (Hn.T @ Hn) / (nd[:, None] * nd[None, :]); np.fill_diagonal(St_d, 1.0)
    nc = np.sqrt((Hn**2).sum(1)) + 0.4; St_c = (Hn @ Hn.T) / (nc[:, None] * nc[None, :]); np.fill_diagonal(St_c, 1.0)
    # Omics positive similarity
    Kom_p = 0.70 * K_c_expr + 0.30 * SAME_TIS
    return {
        "Sc2": make_psd(Sc**2), "Sd2": make_psd(Sd**2),
        "Sc4": make_psd(Sc**4), "Sd4": make_psd(Sd**4),
        "Sc8": make_psd(Sc**8), "Sd8": make_psd(Sd**8),
        "Sc_s3": make_psd(np.sign(Sc_sig) * (np.abs(Sc_sig)**3)),
        "Sd_s3": make_psd(np.sign(Sd_sig) * (np.abs(Sd_sig)**3)),
        "St_c2": make_psd(St_c**2), "St_d2": make_psd(St_d**2),
        "St_c4": make_psd(St_c**4), "St_d4": make_psd(St_d**4),
        "Kom4": make_psd(Kom_p**4),
    }

def solve_mv_kron(E_obs, terms, lam=4.0, max_iter=70):
    M = ~np.isnan(E_obs); r_obs = np.where(M, E_obs, 0.0)
    def mv(V):
        out = np.zeros_like(V)
        for w, Kc, Kd in terms: out += w * ((Kc @ V) @ Kd.T)
        return out
    dk = sum(w * np.outer(np.diag(Kc), np.diag(Kd)) for w, Kc, Kd in terms)
    inv_d = np.where(M, 1.0 / (dk + lam), 0.0)
    x = np.zeros((N, P)); r = r_obs.copy(); z = inv_d * r; p = z.copy()
    rz = np.sum(r * z); bn = np.sqrt(np.sum(r_obs**2)) + 1e-12
    for _ in range(max_iter):
        Ap = np.where(M, mv(p) + lam * p, 0.0); pAp = np.sum(p * Ap)
        if pAp <= 1e-20: break
        a = rz / pAp; x += a * p; r -= a * Ap
        if np.sqrt(np.sum(r*r)) / bn < 1e-5: break
        z = inv_d * r; rzn = np.sum(r * z); p = z + (rzn / (rz + 1e-20)) * p; rz = rzn
    return mv(x)

# Build Strict Internal Zero-Leak Lab (80% Tr_in -> 20% Val_in using exact Student-t EM for blazing speed!)
val_in_m = (folds_10 == 0) | (folds_10 == 1); tr_in_m = ~val_in_m
df_tr_in = train[tr_in_m].reset_index(drop=True); df_va_in = train[val_in_m].reset_index(drop=True)
y_tr_in, y_va_in = df_tr_in["target"].values, df_va_in["target"].values
R_tr_in = build_matrix(df_tr_in, N, P)

def quick_stem(R_obs):
    M = ~np.isnan(R_obs); mu = np.nan_to_num(np.nanmean(R_obs, 0), 0.0)
    Y0 = np.where(M, R_obs - mu, 0.0); cnt = M.T.astype(float) @ M.astype(float)
    S = make_psd((Y0.T @ Y0) / np.maximum(cnt, 1.0), 1e-3); S = 0.90 * S + 0.10 * np.diag(np.diag(S))
    for _ in range(8):
        Yt = np.where(M, R_obs, 0.0); Ca = np.zeros((P, P))
        for i in range(N):
            O, U = np.where(M[i])[0], np.where(~M[i])[0]
            if len(O) == 0 or len(U) == 0: continue
            cf = cho_factor(S[np.ix_(O, O)], lower=True, check_finite=False)
            Suo = S[np.ix_(U, O)]; W = cho_solve(cf, Suo.T, check_finite=False)
            Yt[i, U] = mu[U] + W.T @ (R_obs[i, O] - mu[O]); Ca[np.ix_(U, U)] += S[np.ix_(U, U)] - Suo @ W
        mu = Yt.mean(0); Yc = Yt - mu; Sn = 0.5 * ((Yc.T @ Yc + Ca) / N + ((Yc.T @ Yc + Ca) / N).T)
        S = 0.90 * Sn + 0.10 * np.diag(np.diag(Sn))
    d_std = np.sqrt(np.maximum(np.diag(S), 1e-8)); C = S / (d_std[:, None] * d_std[None, :])
    C = np.sign(C) * (np.abs(C) ** 1.35); np.fill_diagonal(C, 1.0); C = make_psd(C, 1e-4)
    Sc = C * (d_std[:, None] * d_std[None, :])
    Pm = R_obs.copy()
    for i in range(N):
        O, U = np.where(M[i])[0], np.where(~M[i])[0]
        if len(U) == 0 or len(O) == 0: continue
        cf = cho_factor(Sc[np.ix_(O, O)], lower=True, check_finite=False)
        Pm[i, U] = mu[U] + Sc[np.ix_(U, O)] @ cho_solve(cf, R_obs[i, O] - mu[O], check_finite=False)
    return Pm

f_in = folds_10[tr_in_m] - 2
p_in_oof = np.zeros(len(df_tr_in))
for fk in range(8):
    Pm = quick_stem(build_matrix(df_tr_in[f_in != fk], N, P))
    mk = f_in == fk
    p_in_oof[mk] = Pm[df_tr_in["kc_idx"].values[mk], df_tr_in["d_idx"].values[mk]]
P_in_f = quick_stem(R_tr_in)
p_in_val = P_in_f[df_va_in["kc_idx"].values, df_va_in["d_idx"].values]
df_ein = df_tr_in[["kc_idx", "d_idx"]].copy(); df_ein["e"] = y_tr_in - p_in_oof
E_in_mat = build_matrix(df_ein, N, P, col="e")
kb_in = build_mv_kernels(R_tr_in)
base_in_sc = rmse(y_va_in, p_in_val)

mv_configs = [
    ("S0: Std 2D Kron (2,4,8)",             lambda k: [(0.3, k["Sc2"], k["Sd2"]), (0.6, k["Sc4"], k["Sd4"]), (0.6, k["Sc8"], k["Sd8"])], 2.0),
    ("S1: + Signed Odd (s3 x s3)",          lambda k: [(0.3, k["Sc2"], k["Sd2"]), (0.6, k["Sc4"], k["Sd4"]), (0.6, k["Sc8"], k["Sd8"]), (0.35, k["Sc_s3"], k["Sd_s3"])], 2.5),
    ("S2: + Tail CoSens (St2 + St4)",       lambda k: [(0.3, k["Sc2"], k["Sd2"]), (0.6, k["Sc4"], k["Sd4"]), (0.6, k["Sc8"], k["Sd8"]), (0.35, k["St_c2"], k["St_d2"]), (0.35, k["St_c4"], k["St_d4"])], 2.5),
    ("S3: + Omics x Drug (Kom4 x Sd4)",     lambda k: [(0.3, k["Sc2"], k["Sd2"]), (0.6, k["Sc4"], k["Sd4"]), (0.6, k["Sc8"], k["Sd8"]), (0.35, k["Kom4"], k["Sd4"])], 2.5),
    ("S4: ALL Multi-View (Std+Sig+Tail+Om)",lambda k: [(0.3, k["Sc2"], k["Sd2"]), (0.6, k["Sc4"], k["Sd4"]), (0.6, k["Sc8"], k["Sd8"]), (0.30, k["Sc_s3"], k["Sd_s3"]), (0.30, k["St_c2"], k["St_d2"]), (0.30, k["St_c4"], k["St_d4"]), (0.25, k["Kom4"], k["Sd4"])], 3.0),
]

print(f"  Internal Lab Base (strict zero-leak Val_in): {base_in_sc:.5f}", flush=True)
best_in_mv = 999.0; best_mv_cfg = None
for sname, tfn, lam0 in mv_configs:
    Pe = solve_mv_kron(E_in_mat, tfn(kb_in), lam=lam0)
    sc = rmse(y_va_in, p_in_val + Pe[df_va_in["kc_idx"].values, df_va_in["d_idx"].values])
    print(f"    {sname:38s}: Val_in = {sc:.5f} (gain = {sc - base_in_sc:+.5f})", flush=True)
    if sc < best_in_mv:
        best_in_mv, best_mv_cfg = sc, (sname, tfn, lam0)

# Apply STRICTLY to R_full using E_full = y_tr - p_l3_oof (ZERO valid.csv leakage!)
df_ef = train[["kc_idx", "d_idx"]].copy(); df_ef["e"] = y_tr - p_l3_oof
E_full = build_matrix(df_ef, N, P, col="e")
kb_f = build_mv_kernels(R_full)

print(f"\n=== 4. HONEST VALID.CSV EVALUATION OF STAGE-2 MULTI-VIEW 2D KRONECKER ON {best_l3_name} ===", flush=True)
print(f"  Level-3 Champion (before Stage-2 2D Kron): Valid = {rmse(y_va, p_l3_val):.5f}", flush=True)
final_val = None
for sname, tfn, lam0 in mv_configs:
    # Conservative residual regularization scaling (2.2x of EM lab lam0 because L3 residual is smaller!)
    lam_use = lam0 * 2.2
    Pe_f = solve_mv_kron(E_full, tfn(kb_f), lam=lam_use)
    p_v = p_l3_val + Pe_f[va_c, va_d]
    vsc = rmse(y_va, p_v)
    mark = " <-- Val_in SELECTED WINNER!" if sname == best_mv_cfg[0] else ""
    print(f"  {sname:38s} (lam={lam_use:4.1f}): Valid = {vsc:.5f} (gain={vsc-rmse(y_va,p_l3_val):+.5f}){mark}", flush=True)
    if sname == best_mv_cfg[0]:
        final_val = p_v

save_preds("final_master_champion", p_l3_oof, final_val, {
    "l3_name": best_l3_name, "l3_oof": rmse(y_tr, p_l3_oof), "l3_valid": rmse(y_va, p_l3_val),
    "stage2_winner": best_mv_cfg[0], "final_valid": rmse(y_va, final_val)
})

# =====================================================================
# 5. DEEP RESIDUAL DIAGNOSTICS ON FINAL CHAMPION!
# =====================================================================
res_v = y_va - final_val
print(f"\n=== 5. FINAL CHAMPION DIAGNOSTICS (Valid RMSE = {rmse(y_va, final_val):.5f}) ===", flush=True)
for lo, hi in [(-10, -2.5), (-2.5, -1.5), (-1.5, -0.5), (-0.5, 0.5), (0.5, 1.5), (1.5, 10)]:
    mv = (final_val >= lo) & (final_val < hi)
    if mv.sum() > 10:
        print(f"  Pred [{lo:+4.1f}, {hi:+4.1f}): n={mv.sum():5d} | bias={res_v[mv].mean():+.4f} | RMSE={np.sqrt(np.mean(res_v[mv]**2)):.4f}", flush=True)
print(f"Done in {time.time()-t0_all:.1f}s!", flush=True)
