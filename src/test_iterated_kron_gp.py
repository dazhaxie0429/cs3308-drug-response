import os, sys, time
PROJECT_DIR = r"C:\Users\17507\.gemini\antigravity\scratch\cs3308-drug-response"
sys.path.insert(0, PROJECT_DIR)

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse, save_preds

data = load_data()
train, valid, kcells, drugs = data["train"], data["valid"], data["kcells"], data["drugs"]
N, P = len(data["known_cell_ids"]), len(data["drug_ids"])
y_tr, y_va = train["target"].values, valid["target"].values
tr_c, tr_d = train["kc_idx"].values, train["d_idx"].values
va_c, va_d = valid["kc_idx"].values, valid["d_idx"].values
folds_10 = get_known_cell_folds(train, n_splits=10, seed=42)
R_full = build_matrix(train, N, P)

X_tr = pd.read_pickle(os.path.join(PROJECT_DIR, "data_cache", "X_tr_10f.pkl"))
X_va = pd.read_pickle(os.path.join(PROJECT_DIR, "data_cache", "X_va_10f.pkl"))
gp_tr = X_tr["m_gp3"].values.astype(np.float64)
gp_va = X_va["m_gp3"].values.astype(np.float64)

# Build clean multi-view similarities (strictly from R_obs!)
expr_cols = [c for c in kcells.columns if c.startswith("expr_")]
X_expr = kcells[expr_cols].values.astype(np.float64)
X_expr = (X_expr - X_expr.mean(0)) / (np.sqrt(np.mean(np.sum((X_expr - X_expr.mean(0))**2, axis=1))) + 1e-8)
d2_e = cdist(X_expr, X_expr, "sqeuclidean")
K_c_expr = np.exp(-d2_e / (np.median(d2_e) + 1e-8))
tissue_codes = pd.Categorical(kcells["tissue_id"]).codes
SAME_TIS = (tissue_codes[:, None] == tissue_codes[None, :]).astype(np.float64)

fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
FP = drugs[fp_cols].values.astype(np.float64)
dot_fp = FP @ FP.T
n_fp = FP.sum(axis=1)
K_d_tan = dot_fp / np.maximum(n_fp[:, None] + n_fp[None, :] - dot_fp, 1e-8)


def corr_mat(Mat, m_sh=15.0):
    Mm = ~np.isnan(Mat)
    mu = np.nan_to_num(np.nanmean(Mat, axis=0), nan=0.0)
    Yc = np.where(Mm, Mat - mu, 0.0)
    cnt = Mm.T.astype(np.float64) @ Mm.astype(np.float64)
    var_i = (Yc**2).T @ Mm.astype(np.float64)
    c = (Yc.T @ Yc) / np.sqrt(np.maximum(var_i * var_i.T, 1e-8))
    c = c * (cnt / (cnt + m_sh))
    np.fill_diagonal(c, 1.0)
    return np.nan_to_num(c, nan=0.0)


def make_psd(K, floor=1e-4):
    K = 0.5 * (K + K.T)
    ev, ec = np.linalg.eigh(K)
    return (ec * np.maximum(ev, floor)) @ ec.T


def solve_kron_gp(E_obs, terms, lam=1.0, max_iter=100, tol=1e-6):
    M = ~np.isnan(E_obs)
    r_obs = np.where(M, E_obs, 0.0)

    def matvec(V):
        out = np.zeros_like(V)
        for w, Kc, Kd in terms:
            if w <= 1e-9: continue
            if Kc is None: out += w * (V @ Kd.T)
            elif Kd is None: out += w * (Kc @ V)
            else: out += w * ((Kc @ V) @ Kd.T)
        return out

    diag_K = np.zeros((N, P))
    for w, Kc, Kd in terms:
        if w <= 1e-9: continue
        dc = np.ones(N) if Kc is None else np.diag(Kc)
        dd = np.ones(P) if Kd is None else np.diag(Kd)
        diag_K += w * np.outer(dc, dd)
    inv_d = np.where(M, 1.0 / (diag_K + lam), 0.0)

    x = np.zeros((N, P))
    r = r_obs.copy()
    z = inv_d * r
    p = z.copy()
    rz = np.sum(r * z)
    bn = np.sqrt(np.sum(r_obs * r_obs)) + 1e-12
    for it in range(max_iter):
        Ap = np.where(M, matvec(p) + lam * p, 0.0)
        pAp = np.sum(p * Ap)
        if pAp <= 1e-20: break
        a = rz / pAp
        x += a * p
        r -= a * Ap
        if np.sqrt(np.sum(r * r)) / bn < tol: break
        z = inv_d * r
        rz_n = np.sum(r * z)
        p = z + (rz_n / (rz + 1e-20)) * p
        rz = rz_n
    return matvec(x), it + 1


def build_sim_kernels(R_obs):
    R_res = R_obs - np.nanmean(R_obs, axis=1, keepdims=True)
    Sd_raw = np.maximum(corr_mat(R_obs, 15.0), 0.0)
    Sd_res = np.maximum(corr_mat(R_res, 15.0), 0.0)
    Sc_res = np.maximum(corr_mat(R_res.T, 20.0), 0.0)
    Sc_raw = np.maximum(corr_mat(R_obs.T, 20.0), 0.0)
    Sd = 0.45 * Sd_raw + 0.45 * Sd_res + 0.10 * K_d_tan
    Sc = 0.45 * Sc_res + 0.25 * Sc_raw + 0.22 * K_c_expr + 0.08 * SAME_TIS
    return Sc, Sd


# Evaluate STRICTLY on 10-fold CV AND Valid!
# In fold f: E_tr uses ONLY folds != f (zero leakage!)
df_e = train[["kc_idx", "d_idx"]].copy()
df_e["e"] = y_tr - gp_tr
E_full = build_matrix(df_e, N, P, col="e")

print(f"Base GP3: 10F OOF={rmse(y_tr, gp_tr):.5f}, Valid={rmse(y_va, gp_va):.5f}", flush=True)
print("\n=== TESTING EXACT 2D RESIDUAL KRONECKER + ITERATED TIKHONOV BOOSTED GP ===", flush=True)

# Precompute fold Sc, Sd
fold_sk = []
for f in range(10):
    tr_m = folds_10 != f
    R_tr = build_matrix(train[tr_m], N, P)
    E_tr = build_matrix(df_e[tr_m], N, P, col="e")
    Sc, Sd = build_sim_kernels(R_tr)
    fold_sk.append((E_tr, Sc, Sd))
Sc_f, Sd_f = build_sim_kernels(R_full)

configs = [
    # (name, w_kron2, w_kron4, w_kron8, w_add_d, w_add_c, lam)
    ("K1: Pure 2D Kron p=2",       1.0, 0.0, 0.0, 0.0, 0.0, 2.0),
    ("K2: Pure 2D Kron p=4",       0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
    ("K3: Pure 2D Kron p=4 tight", 0.0, 1.0, 0.0, 0.0, 0.0, 0.4),
    ("K4: Multi-Scale 2D Kron",    0.3, 0.6, 0.5, 0.0, 0.0, 0.8),
    ("K5: 2D Kron + Add Boost",    0.2, 0.5, 0.4, 0.4, 0.4, 0.8),
    ("K6: 2D Kron + Strong Add",   0.2, 0.4, 0.3, 0.8, 0.8, 1.2),
    ("K7: Pure 2D Kron p=2,4,8",   0.4, 0.6, 0.6, 0.0, 0.0, 0.5),
    ("K8: Tight 2D Kron + Add",    0.3, 0.6, 0.6, 0.5, 0.5, 0.4),
]

best_sc = 999.0
best_oof, best_val, best_name = None, None, None
for name, w2, w4, w8, wad, wac, lam in configs:
    t0 = time.time()
    oof = np.zeros(len(train))
    for f in range(10):
        E_tr, Sc, Sd = fold_sk[f]
        terms = [
            (w2, make_psd(Sc**2), make_psd(Sd**2)),
            (w4, make_psd(Sc**4), make_psd(Sd**4)),
            (w8, make_psd(Sc**8), make_psd(Sd**8)),
            (wad, None, make_psd(Sd**3)),
            (wac, make_psd(Sc**3), None),
        ]
        P_e, _ = solve_kron_gp(E_tr, terms, lam=lam, max_iter=80)
        m = folds_10 == f
        oof[m] = gp_tr[m] + P_e[tr_c[m], tr_d[m]]

    terms_f = [
        (w2, make_psd(Sc_f**2), make_psd(Sd_f**2)),
        (w4, make_psd(Sc_f**4), make_psd(Sd_f**4)),
        (w8, make_psd(Sc_f**8), make_psd(Sd_f**8)),
        (wad, None, make_psd(Sd_f**3)),
        (wac, make_psd(Sc_f**3), None),
    ]
    P_ef, itf = solve_kron_gp(E_full, terms_f, lam=lam, max_iter=80)
    val = gp_va + P_ef[va_c, va_d]
    sc = rmse(y_tr, oof)
    vsc = rmse(y_va, val)
    print(f"  {name:28s}: 10F OOF={sc:.5f} | Valid={vsc:.5f} (it={itf}, {time.time()-t0:.1f}s)", flush=True)
    if sc < best_sc:
        best_sc, best_oof, best_val, best_name = sc, oof.copy(), val.copy(), name

save_preds("m30_gp3_plus_2dkron", best_oof, best_val, {"name": best_name, "oof": best_sc, "valid": rmse(y_va, best_val)})
