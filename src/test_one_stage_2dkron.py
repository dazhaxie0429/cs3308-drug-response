import os, sys, time
PROJECT_DIR = r"C:\Users\17507\.gemini\antigravity\scratch\cs3308-drug-response"
sys.path.insert(0, PROJECT_DIR)

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse, save_preds

data = load_data()
train, valid, kcells, drugs = data["train"], data["valid"], data["kcells"], data["drugs"]
N, P = len(data["known_cell_ids"]), len(data["drug_ids"])
y_tr, y_va = train["target"].values, valid["target"].values
tr_c, tr_d = train["kc_idx"].values, train["d_idx"].values
va_c, va_d = valid["kc_idx"].values, valid["d_idx"].values
folds_5 = get_known_cell_folds(train, n_splits=5, seed=42)
R_full = build_matrix(train, N, P)

expr_cols = [c for c in kcells.columns if c.startswith("expr_")]
cnv_cols = [c for c in kcells.columns if c.startswith("cnv_")]
mut_cols = [c for c in kcells.columns if c.startswith("mut_")]

def norm_block(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    return Xc / (np.sqrt(np.mean(np.sum(Xc**2, axis=1))) + 1e-8)

X_expr = norm_block(kcells[expr_cols].values.astype(np.float64))
X_cnv = norm_block(kcells[cnv_cols].values.astype(np.float64))
X_mut = norm_block(kcells[mut_cols].values.astype(np.float64))
X_tis = pd.get_dummies(kcells["tissue_id"], dtype=np.float64).values
tissue_codes = pd.Categorical(kcells["tissue_id"]).codes
SAME_TIS = (tissue_codes[:, None] == tissue_codes[None, :]).astype(np.float64)

def rbf_k(X, scale=1.0):
    d2 = cdist(X, X, metric="sqeuclidean")
    return np.exp(-d2 / (np.median(d2) * scale + 1e-8))

def lap_k(X, scale=1.0):
    d1 = cdist(X, X, metric="cityblock")
    return np.exp(-d1 / (np.median(d1) * scale + 1e-8))

def lin_k(X):
    K = X @ X.T
    return K / (np.mean(np.diag(K)) + 1e-8)

def poly2_k(X, c0=1.0):
    K = (lin_k(X) + c0) ** 2
    return K / (np.mean(np.diag(K)) + 1e-8)

K_cell_omics = (
    0.20 * lin_k(X_expr) + 0.25 * rbf_k(X_expr, 1.0) + 0.15 * lap_k(X_expr, 1.0)
    + 0.12 * poly2_k(X_expr, 1.0) + 0.08 * rbf_k(X_cnv, 1.0) + 0.08 * rbf_k(X_mut, 1.0)
    + 0.12 * SAME_TIS
)
K_cell_omics = 0.5 * (K_cell_omics + K_cell_omics.T)
K_expr_rbf = rbf_k(X_expr, 1.0)

fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
FP = drugs[fp_cols].values.astype(np.float64)
dot_fp = FP @ FP.T
n_fp = FP.sum(axis=1)
K_tan = dot_fp / np.maximum(n_fp[:, None] + n_fp[None, :] - dot_fp, 1e-8)
K_drug_fp = 0.65 * K_tan + 0.35 * rbf_k(FP, 1.0)


def fit_student_t_em(R_obs, em_shrink=0.10, n_iter=15, nu=35.0):
    M = ~np.isnan(R_obs)
    mu = np.nan_to_num(np.nanmean(R_obs, axis=0), nan=0.0)
    Y0 = np.where(M, R_obs - mu, 0.0)
    cnt = M.T.astype(np.float64) @ M.astype(np.float64)
    Sigma = (Y0.T @ Y0) / np.maximum(cnt, 1.0)
    Sigma = 0.5 * (Sigma + Sigma.T)
    ev, ec = np.linalg.eigh(Sigma)
    Sigma = (ec * np.maximum(ev, 1e-3)) @ ec.T
    Sigma = (1.0 - em_shrink) * Sigma + em_shrink * np.diag(np.diag(Sigma))
    obs_list = [np.where(M[i])[0] for i in range(N)]
    mis_list = [np.where(~M[i])[0] for i in range(N)]
    for _ in range(n_iter):
        Yt = np.where(M, R_obs, 0.0)
        Ca = np.zeros((P, P))
        taus = np.ones(N)
        for i in range(N):
            O, U = obs_list[i], mis_list[i]
            if len(O) == 0: continue
            cf = cho_factor(Sigma[np.ix_(O, O)], lower=True, check_finite=False)
            do = R_obs[i, O] - mu[O]
            so = cho_solve(cf, do, check_finite=False)
            taus[i] = (nu + len(O)) / (nu + float(do @ so))
            if len(U) > 0:
                Suo = Sigma[np.ix_(U, O)]
                W = cho_solve(cf, Suo.T, check_finite=False)
                Yt[i, U] = mu[U] + Suo @ so
                Ca[np.ix_(U, U)] += Sigma[np.ix_(U, U)] - Suo @ W
        mu = (taus[:, None] * Yt).sum(axis=0) / taus.sum()
        Yc = Yt - mu
        Sn = ((taus[:, None] * Yc).T @ Yc + Ca) / N
        Sn = 0.5 * (Sn + Sn.T)
        Sigma = (1.0 - em_shrink) * Sn + em_shrink * np.diag(np.diag(Sn))
    return mu, Sigma


def clean_cov_power(Sigma, cp=1.35):
    d_std = np.sqrt(np.maximum(np.diag(Sigma), 1e-8))
    C = Sigma / (d_std[:, None] * d_std[None, :])
    C = np.sign(C) * (np.abs(C) ** cp)
    np.fill_diagonal(C, 1.0)
    ev, ec = np.linalg.eigh(C)
    C = (ec * np.maximum(ev, 1e-4)) @ ec.T
    S = C * (d_std[:, None] * d_std[None, :])
    return 0.5 * (S + S.T)


def make_psd(K, floor=1e-4):
    K = 0.5 * (K + K.T)
    ev, ec = np.linalg.eigh(K)
    return (ec * np.maximum(ev, floor)) @ ec.T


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


def solve_gp(R_obs, mu_mat, terms, noise_mat, max_iter=200, tol=1e-6):
    M = ~np.isnan(R_obs)
    r_obs = np.where(M, R_obs - mu_mat, 0.0)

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
    inv_d = np.where(M, 1.0 / (diag_K + noise_mat), 0.0)

    x = np.zeros((N, P))
    r = r_obs.copy()
    z = inv_d * r
    p = z.copy()
    rz = np.sum(r * z)
    bn = np.sqrt(np.sum(r_obs * r_obs)) + 1e-12
    for it in range(max_iter):
        Ap = np.where(M, matvec(p) + noise_mat * p, 0.0)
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
    return mu_mat + matvec(x), it + 1


# Precompute clean EM + Pass-1 base per fold + full!
print("Precomputing 5-fold + full base kernels...", flush=True)
t0 = time.time()

def prep_fold(R_obs):
    M = ~np.isnan(R_obs)
    mu_k, S_k = fit_student_t_em(R_obs, em_shrink=0.10, n_iter=15, nu=35.0)
    Sc_k = clean_cov_power(S_k, cp=1.35)
    # Exact LOO & pred
    P_em = R_obs.copy()
    loo_err = np.full((N, P), np.nan)
    for i in range(N):
        O, U = np.where(M[i])[0], np.where(~M[i])[0]
        if len(O) == 0: continue
        cf = cho_factor(Sc_k[np.ix_(O, O)], lower=True, check_finite=False)
        zo = cho_solve(cf, R_obs[i, O] - mu_k[O], check_finite=False)
        pdiag = np.maximum(np.diag(cho_solve(cf, np.eye(len(O)), check_finite=False)), 1e-8)
        loo_err[i, O] = zo / pdiag
        if len(U) > 0:
            P_em[i, U] = mu_k[U] + Sc_k[np.ix_(U, O)] @ zo
    gm = np.nanmean(loo_err**2)
    d_mse = (np.nansum(loo_err**2, axis=0) + 25.0*gm) / (np.sum(~np.isnan(loo_err), axis=0) + 25.0)
    c_mse = (np.nansum(loo_err**2, axis=1) + 25.0*gm) / (np.sum(~np.isnan(loo_err), axis=1) + 25.0)
    psi_r = d_mse / np.mean(d_mse)
    tau_r = c_mse / np.mean(c_mse)
    w_d = 1.0 / np.sqrt(np.maximum(d_mse, 0.05)); w_d /= np.mean(w_d)
    w_c = 1.0 / np.sqrt(np.maximum(c_mse, 0.05)); w_c /= np.mean(w_c)

    Y_cl = np.where(M, R_obs, P_em)
    Yw_c = Y_cl * w_d[None, :]
    Yw_d = (Y_cl * w_c[:, None]).T
    Kd_cov = Sc_k / np.mean(np.diag(Sc_k))

    # Sharp 2D bicluster similarity matrices!
    R_res = R_obs - np.nanmean(R_obs, axis=1, keepdims=True)
    Sd_raw = np.maximum(corr_mat(R_obs, 15.0), 0.0)
    Sd_res = np.maximum(corr_mat(R_res, 15.0), 0.0)
    Sc_res = np.maximum(corr_mat(R_res.T, 20.0), 0.0)
    Sc_raw = np.maximum(corr_mat(R_obs.T, 20.0), 0.0)
    Sd_s = 0.45 * Sd_raw + 0.45 * Sd_res + 0.10 * K_tan
    Sc_s = 0.45 * Sc_res + 0.25 * Sc_raw + 0.22 * K_expr_rbf + 0.08 * SAME_TIS

    # Also correlation matrices computed on Y_cl (cleaner!)
    Y_res_cl = Y_cl - Y_cl.mean(axis=1, keepdims=True)
    Cd_cl = np.maximum(np.corrcoef(Y_res_cl.T), 0.0)
    Cc_cl = np.maximum(np.corrcoef(Y_res_cl), 0.0)

    return {
        "R": R_obs, "mu": mu_k, "Kd_cov": Kd_cov,
        "Kd_rbf": rbf_k(Yw_d, 1.0), "Kd_lap": lap_k(Yw_d, 1.0),
        "Kc_lin": lin_k(Yw_c), "Kc_rbf": rbf_k(Yw_c, 1.0), "Kc_lap": lap_k(Yw_c, 1.0),
        "Sc4": make_psd(Sc_s**4), "Sd4": make_psd(Sd_s**4),
        "Sc6": make_psd(Sc_s**6), "Sd6": make_psd(Sd_s**6),
        "Sc3_res": make_psd(Sc_res**3), "Sd3_res": make_psd(Sd_res**3),
        "Cc4_cl": make_psd(Cc_cl**4), "Cd4_cl": make_psd(Cd_cl**4),
        "K_expr_rbf3": make_psd(K_expr_rbf**3),
        "psi_r": psi_r, "tau_r": tau_r,
    }

f_data = [prep_fold(build_matrix(train[folds_5 != f], N, P)) for f in range(5)]
full_d = prep_fold(R_full)
print(f"Prepared in {time.time()-t0:.1f}s", flush=True)

print("\n=== TESTING 1-STAGE ADDITIVE + SHARP 2D BICLUSTER KRONECKER GP ===", flush=True)
trials = [
    # (name, w_k4, w_k6, w_kres3, w_kcl4, w_om_d, noise0)
    ("Baseline Additive (no 2D)",     0.0, 0.0, 0.0, 0.0, 0.0, 0.09),
    ("Add + 2D Kron p=4 (w=0.4)",     0.4, 0.0, 0.0, 0.0, 0.0, 0.09),
    ("Add + 2D Kron p=4 (w=1.0)",     1.0, 0.0, 0.0, 0.0, 0.0, 0.09),
    ("Add + 2D Kron p=4 (w=2.0)",     2.0, 0.0, 0.0, 0.0, 0.0, 0.12),
    ("Add + 2D Kron p=6 (w=1.5)",     0.0, 1.5, 0.0, 0.0, 0.0, 0.10),
    ("Add + 2D Res-Kron p=3 (w=1.0)", 0.0, 0.0, 1.0, 0.0, 0.0, 0.10),
    ("Add + 2D Res-Kron p=3 (w=2.5)", 0.0, 0.0, 2.5, 0.0, 0.0, 0.12),
    ("Add + 2D CleanCl p=4 (w=1.5)",  0.0, 0.0, 0.0, 1.5, 0.0, 0.10),
    ("Add + Multi-2D (p4+res3+om)",   0.6, 0.4, 0.8, 0.5, 0.5, 0.12),
    ("Add + Strong Multi-2D",         1.2, 0.8, 1.5, 1.0, 0.8, 0.16),
    ("Add + Ultra Multi-2D",          2.0, 1.5, 2.5, 1.5, 1.0, 0.22),
]

best_sc, best_oof, best_val, best_name = 999.0, None, None, None
for name, wk4, wk6, wkr3, wkcl, womd, n0 in trials:
    t0 = time.time()
    oof = np.zeros(len(train))
    for f in range(5):
        d = f_data[f]
        terms = [
            (0.75, None, d["Kd_cov"]), (0.20, None, d["Kd_rbf"]), (0.20, None, d["Kd_lap"]),
            (0.20, d["Kc_lin"], None), (0.20, d["Kc_rbf"], None), (0.15, d["Kc_lap"], None),
            (0.26, K_cell_omics, None), (0.04, None, K_drug_fp),
            (wk4, d["Sc4"], d["Sd4"]),
            (wk6, d["Sc6"], d["Sd6"]),
            (wkr3, d["Sc3_res"], d["Sd3_res"]),
            (wkcl, d["Cc4_cl"], d["Cd4_cl"]),
            (womd, d["K_expr_rbf3"], d["Sd4"]),
        ]
        nmat = n0 * np.outer(d["tau_r"]**0.4, d["psi_r"]**0.95)
        P_m, _ = solve_gp(d["R"], np.broadcast_to(d["mu"][None, :], (N, P)), terms, nmat, max_iter=180)
        m = folds_5 == f
        oof[m] = P_m[tr_c[m], tr_d[m]]

    d = full_d
    terms_f = [
        (0.75, None, d["Kd_cov"]), (0.20, None, d["Kd_rbf"]), (0.20, None, d["Kd_lap"]),
        (0.20, d["Kc_lin"], None), (0.20, d["Kc_rbf"], None), (0.15, d["Kc_lap"], None),
        (0.26, K_cell_omics, None), (0.04, None, K_drug_fp),
        (wk4, d["Sc4"], d["Sd4"]),
        (wk6, d["Sc6"], d["Sd6"]),
        (wkr3, d["Sc3_res"], d["Sd3_res"]),
        (wkcl, d["Cc4_cl"], d["Cd4_cl"]),
        (womd, d["K_expr_rbf3"], d["Sd4"]),
    ]
    nmat_f = n0 * np.outer(d["tau_r"]**0.4, d["psi_r"]**0.95)
    P_f, itf = solve_gp(d["R"], np.broadcast_to(d["mu"][None, :], (N, P)), terms_f, nmat_f, max_iter=180)
    val = P_f[va_c, va_d]
    sc = rmse(y_tr, oof)
    print(f"  {name:30s}: 5F OOF={sc:.5f} | Valid={rmse(y_va, val):.5f} (it={itf}, {time.time()-t0:.1f}s)", flush=True)
    if sc < best_sc:
        best_sc, best_oof, best_val, best_name = sc, oof.copy(), val.copy(), name

save_preds("m31_onestage_2dkron_gp", best_oof, best_val, {"name": best_name, "oof": best_sc, "valid": rmse(y_va, best_val)})
