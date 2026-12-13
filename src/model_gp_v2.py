import os
import time
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.stats import norm, rankdata
from scipy.optimize import minimize
from sklearn.linear_model import ElasticNetCV, RidgeCV
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse, save_preds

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
folds = get_known_cell_folds(train, n_splits=5, seed=42)
R_full = build_matrix(train, N_CELLS, N_DRUGS)

# =====================================================================
# Rich Multi-Modality Cell & Drug Kernels
# =====================================================================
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

# Also standardized (unit-var per PC) for sparse biomarker discovery (Lasso/ElasticNet)
X_raw_all = np.hstack([
    kcells[expr_cols].values.astype(np.float64),
    kcells[cnv_cols].values.astype(np.float64),
    kcells[mut_cols].values.astype(np.float64),
    X_tis,
])
X_std_all = (X_raw_all - X_raw_all.mean(0)) / (X_raw_all.std(0) + 1e-8)

def rbf_k(X, scale=1.0):
    d2 = cdist(X, X, metric="sqeuclidean")
    return np.exp(-d2 / (np.median(d2) * scale + 1e-8))

def lap_k(X, scale=1.0):
    d1 = cdist(X, X, metric="cityblock")
    return np.exp(-d1 / (np.median(d1) * scale + 1e-8))

def lin_k(X):
    K = X @ X.T
    return K / (np.mean(np.diag(K)) + 1e-8)

def cos_pow_k(X, power=2.0):
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    C = Xn @ Xn.T
    Cp = np.sign(C) * (np.abs(C) ** power)
    np.fill_diagonal(Cp, 1.0)
    ev, ec = np.linalg.eigh(Cp)
    return (ec * np.maximum(ev, 1e-4)) @ ec.T

K_cell_omics = (
    0.32 * lin_k(X_expr)
    + 0.25 * rbf_k(X_expr, 1.0)
    + 0.18 * lap_k(X_expr, 1.0)
    + 0.08 * lin_k(X_cnv)
    + 0.07 * lin_k(X_mut)
    + 0.10 * (X_tis @ X_tis.T)
)
K_cell_omics = 0.5 * (K_cell_omics + K_cell_omics.T)

fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
FP = drugs[fp_cols].values.astype(np.float64)
dot_fp = FP @ FP.T
n_fp = FP.sum(axis=1)
K_tanimoto = dot_fp / np.maximum(n_fp[:, None] + n_fp[None, :] - dot_fp, 1e-8)
K_drug_fp = 0.65 * K_tanimoto + 0.35 * rbf_k(FP, 1.0)
K_drug_fp = 0.5 * (K_drug_fp + K_drug_fp.T)


# =====================================================================
# Clean Student-t EM (no adaptive_m bug!) + Exact LOO
# =====================================================================
def fit_student_t_em(R_obs, em_shrink=0.10, n_iter=18, nu=35.0):
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    mu = np.nan_to_num(np.nanmean(R_obs, axis=0), nan=0.0)
    Y0 = np.where(M, R_obs - mu, 0.0)
    C_cnt = M.T.astype(np.float64) @ M.astype(np.float64)
    Sigma = (Y0.T @ Y0) / np.maximum(C_cnt, 1.0)
    Sigma = 0.5 * (Sigma + Sigma.T)
    ev, ec = np.linalg.eigh(Sigma)
    Sigma = (ec * np.maximum(ev, 1e-3)) @ ec.T
    Sigma = (1.0 - em_shrink) * Sigma + em_shrink * np.diag(np.diag(Sigma))
    obs_list = [np.where(M[i])[0] for i in range(N)]
    mis_list = [np.where(~M[i])[0] for i in range(N)]

    for _ in range(n_iter):
        Y_tilde = np.where(M, R_obs, 0.0)
        C_accum = np.zeros((P, P), dtype=np.float64)
        taus = np.ones(N, dtype=np.float64)
        for i in range(N):
            O = obs_list[i]
            U = mis_list[i]
            if len(O) == 0:
                continue
            S_oo = Sigma[np.ix_(O, O)]
            cf = cho_factor(S_oo, lower=True, check_finite=False)
            diff_o = R_obs[i, O] - mu[O]
            sol_o = cho_solve(cf, diff_o, check_finite=False)
            if nu is not None:
                maha = float(diff_o @ sol_o)
                taus[i] = (nu + len(O)) / (nu + maha)
            if len(U) > 0:
                S_uo = Sigma[np.ix_(U, O)]
                W = cho_solve(cf, S_uo.T, check_finite=False)
                Y_tilde[i, U] = mu[U] + S_uo @ sol_o
                C_accum[np.ix_(U, U)] += (Sigma[np.ix_(U, U)] - S_uo @ W)
        mu = (taus[:, None] * Y_tilde).sum(axis=0) / taus.sum()
        Yc = Y_tilde - mu
        S_new = ((taus[:, None] * Yc).T @ Yc + C_accum) / N
        S_new = 0.5 * (S_new + S_new.T)
        Sigma = (1.0 - em_shrink) * S_new + em_shrink * np.diag(np.diag(S_new))
    return mu, Sigma, Y_tilde


def clean_cov_power(Sigma, corr_power=1.35):
    d_std = np.sqrt(np.maximum(np.diag(Sigma), 1e-8))
    C = Sigma / (d_std[:, None] * d_std[None, :])
    C = np.sign(C) * (np.abs(C) ** corr_power)
    np.fill_diagonal(C, 1.0)
    ev, ec = np.linalg.eigh(C)
    C = (ec * np.maximum(ev, 1e-4)) @ ec.T
    S = C * (d_std[:, None] * d_std[None, :])
    return 0.5 * (S + S.T)


def exact_loo_and_pred(R_obs, mu, S):
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    P_hat = R_obs.copy()
    loo_err = np.full((N, P), np.nan, dtype=np.float64)
    for i in range(N):
        O = np.where(M[i])[0]
        U = np.where(~M[i])[0]
        if len(O) == 0:
            continue
        S_oo = S[np.ix_(O, O)]
        cf = cho_factor(S_oo, lower=True, check_finite=False)
        diff_o = R_obs[i, O] - mu[O]
        z_o = cho_solve(cf, diff_o, check_finite=False)
        S_oo_inv = cho_solve(cf, np.eye(len(O)), check_finite=False)
        p_diag = np.maximum(np.diag(S_oo_inv), 1e-8)
        loo_err[i, O] = z_o / p_diag
        if len(U) > 0:
            P_hat[i, U] = mu[U] + S[np.ix_(U, O)] @ z_o
    return P_hat, loo_err


def solve_gp(R_obs, mu_mat, terms, noise_mat, max_iter=200, tol=1e-6):
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    r_obs = np.where(M, R_obs - mu_mat, 0.0)

    def matvec_full(V_mat):
        out = np.zeros((N, P), dtype=np.float64)
        for w, Kc, Kd in terms:
            if w == 0.0:
                continue
            if Kc is None:
                out += w * (V_mat @ Kd.T)
            elif Kd is None:
                out += w * (Kc @ V_mat)
            else:
                out += w * ((Kc @ V_mat) @ Kd.T)
        return out

    diag_K = np.zeros((N, P), dtype=np.float64)
    for w, Kc, Kd in terms:
        if w == 0.0:
            continue
        dc = np.ones(N) if Kc is None else np.diag(Kc)
        dd = np.ones(P) if Kd is None else np.diag(Kd)
        diag_K += w * np.outer(dc, dd)
    inv_diag = np.where(M, 1.0 / (diag_K + noise_mat), 0.0)

    x = np.zeros((N, P), dtype=np.float64)
    r = r_obs.copy()
    z = inv_diag * r
    p = z.copy()
    rz_old = np.sum(r * z)
    b_norm = np.sqrt(np.sum(r_obs * r_obs)) + 1e-12

    for it in range(max_iter):
        Ap = np.where(M, matvec_full(p) + noise_mat * p, 0.0)
        pAp = np.sum(p * Ap)
        if pAp <= 1e-20:
            break
        alpha = rz_old / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        if np.sqrt(np.sum(r * r)) / b_norm < tol:
            break
        z = inv_diag * r
        rz_new = np.sum(r * z)
        p = z + (rz_new / (rz_old + 1e-20)) * p
        rz_old = rz_new
    return mu_mat + matvec_full(x), it + 1


# =====================================================================
# STEP 1: Clean Student-t EM on 5 folds + full
# =====================================================================
print("=== STEP 1: CLEAN STUDENT-t EM (nu=35, sh=0.10) ===", flush=True)
t0 = time.time()
fold_em = []
oof_stem = np.zeros(len(train))
for f in range(5):
    R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
    mu_k, S_k, Yf_k = fit_student_t_em(R_tr, em_shrink=0.10, n_iter=18, nu=35.0)
    Sc_k = clean_cov_power(S_k, corr_power=1.35)
    P_k, loo_k = exact_loo_and_pred(R_tr, mu_k, Sc_k)
    m = folds == f
    oof_stem[m] = P_k[tr_c[m], tr_d[m]]
    fold_em.append((R_tr, mu_k, S_k, Sc_k, P_k, loo_k))

mu_f, S_f, Yf_f = fit_student_t_em(R_full, em_shrink=0.10, n_iter=18, nu=35.0)
Sc_f = clean_cov_power(S_f, corr_power=1.35)
P_stem_f, loo_f = exact_loo_and_pred(R_full, mu_f, Sc_f)
val_stem = P_stem_f[va_c, va_d]
print(f"Clean Student-t EM: 5F OOF={rmse(y_train, oof_stem):.5f}, Valid={rmse(y_valid, val_stem):.5f} ({time.time()-t0:.1f}s)", flush=True)
save_preds("m7_clean_stem", oof_stem, val_stem, {"oof": rmse(y_train, oof_stem), "valid": rmse(y_valid, val_stem)})


# =====================================================================
# STEP 2: Build Stage-1 & 2-Pass Refined Multi-Kernel Hetero GP!
# =====================================================================
def build_kernels_from_mat(R_obs, mu_k, S_k, P_init, loo_err, cp=1.35, use_poly=False):
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    global_mse = np.nanmean(loo_err ** 2)
    d_cnt = np.sum(~np.isnan(loo_err), axis=0)
    c_cnt = np.sum(~np.isnan(loo_err), axis=1)
    d_mse = (np.nansum(loo_err ** 2, axis=0) + 25.0 * global_mse) / (d_cnt + 25.0)
    c_mse = (np.nansum(loo_err ** 2, axis=1) + 25.0 * global_mse) / (c_cnt + 25.0)
    psi_rel = d_mse / np.mean(d_mse)
    tau_rel = c_mse / np.mean(c_mse)

    Y_clean = np.where(M, R_obs, P_init)
    # Precision-weighted cell representation
    w_d = 1.0 / np.sqrt(np.maximum(d_mse, 0.05))
    w_d /= np.mean(w_d)
    Yw_c = Y_clean * w_d[None, :]
    Kc_lin = lin_k(Yw_c)
    Kc_rbf = rbf_k(Yw_c, 1.0)
    Kc_lap = lap_k(Yw_c, 1.0)
    Kc_cos2 = cos_pow_k(Yw_c, 2.0)

    # Precision-weighted drug representation
    w_c = 1.0 / np.sqrt(np.maximum(c_mse, 0.05))
    w_c /= np.mean(w_c)
    Yw_d = (Y_clean * w_c[:, None]).T
    Kd_cov = clean_cov_power(S_k, corr_power=cp)
    Kd_cov /= np.mean(np.diag(Kd_cov))
    Kd_rbf = rbf_k(Yw_d, 1.0)
    Kd_lap = lap_k(Yw_d, 1.0)
    Kd_cos2 = cos_pow_k(Yw_d, 2.0)

    # Re-estimated empirical drug covariance from cleaner Y_clean!
    Yc_d = Y_clean - Y_clean.mean(axis=0, keepdims=True)
    S_emp = (Yc_d.T @ Yc_d) / N
    S_emp = 0.5 * (S_emp + S_emp.T)
    S_emp = 0.92 * S_emp + 0.08 * np.diag(np.diag(S_emp))
    Kd_emp = clean_cov_power(S_emp, corr_power=cp)
    Kd_emp /= np.mean(np.diag(Kd_emp))

    return {
        "Kc_lin": Kc_lin, "Kc_rbf": Kc_rbf, "Kc_lap": Kc_lap, "Kc_cos2": Kc_cos2,
        "Kd_cov": Kd_cov, "Kd_emp": Kd_emp, "Kd_rbf": Kd_rbf, "Kd_lap": Kd_lap, "Kd_cos2": Kd_cos2,
        "psi_rel": psi_rel, "tau_rel": tau_rel,
    }


print("\n=== STEP 2: CLEAN MULTI-KERNEL HETERO-GP SWEEP (PASS 1) ===", flush=True)
k_folds = [build_kernels_from_mat(R_tr, mu_k, S_k, P_k, loo_k, cp=1.35) for (R_tr, mu_k, S_k, _, P_k, loo_k) in fold_em]
k_full = build_kernels_from_mat(R_full, mu_f, S_f, P_stem_f, loo_f, cp=1.35)

gp_specs = [
    # (name, w_Kd_cov, w_Kd_rbf, w_Kd_lap, w_Kd_cos2, w_Kc_lin, w_Kc_rbf, w_Kc_lap, w_Kc_cos2, w_Kom, w_Kfp, noise0, ap, bt)
    ("A: Clean Add base",         0.80, 0.15, 0.15, 0.00, 0.25, 0.15, 0.10, 0.00, 0.25, 0.04, 0.14, 0.8, 0.4),
    ("B: Tighter noise 0.09",     0.80, 0.15, 0.15, 0.00, 0.25, 0.15, 0.10, 0.00, 0.25, 0.04, 0.09, 0.8, 0.4),
    ("C: Tighter noise 0.06",     0.80, 0.15, 0.15, 0.00, 0.25, 0.15, 0.10, 0.00, 0.25, 0.04, 0.06, 0.8, 0.4),
    ("D: Higher Drug+Cos2 NL",    0.75, 0.20, 0.20, 0.15, 0.20, 0.20, 0.15, 0.15, 0.25, 0.04, 0.10, 0.9, 0.4),
    ("E: Pure Strong NL RBF+Lap", 0.45, 0.35, 0.35, 0.20, 0.10, 0.30, 0.30, 0.15, 0.30, 0.05, 0.10, 0.9, 0.4),
    ("F: Stronger Drug Weight",   1.00, 0.20, 0.15, 0.10, 0.18, 0.15, 0.12, 0.10, 0.22, 0.03, 0.09, 0.9, 0.4),
    ("G: Strong Hetero a=1.2",    0.90, 0.20, 0.15, 0.10, 0.20, 0.15, 0.12, 0.10, 0.25, 0.04, 0.08, 1.2, 0.5),
]

best_p1_name = None
best_p1_sc = 999.0
best_p1_mats_folds = None
best_p1_mat_full = None
saved_gp = {}

for spec in gp_specs:
    name, wdc, wdr, wdl, wdc2, wcl, wcr, wcl2, wcc2, wom, wfp, n0, ap, bt = spec
    t0 = time.time()
    oof = np.zeros(len(train))
    mats_f = []
    for f in range(5):
        R_tr, mu_k, _, _, _, _ = fold_em[f]
        kf = k_folds[f]
        terms = [
            (wdc, None, kf["Kd_cov"]),
            (wdr, None, kf["Kd_rbf"]),
            (wdl, None, kf["Kd_lap"]),
            (wdc2, None, kf["Kd_cos2"]),
            (wcl, kf["Kc_lin"], None),
            (wcr, kf["Kc_rbf"], None),
            (wcl2, kf["Kc_lap"], None),
            (wcc2, kf["Kc_cos2"], None),
            (wom, K_cell_omics, None),
            (wfp, None, K_drug_fp),
        ]
        nmat = n0 * np.outer(kf["tau_rel"] ** bt, kf["psi_rel"] ** ap)
        P_mat, _ = solve_gp(R_tr, np.broadcast_to(mu_k[None, :], (N_CELLS, N_DRUGS)), terms, nmat, max_iter=200)
        mats_f.append(P_mat)
        m = folds == f
        oof[m] = P_mat[tr_c[m], tr_d[m]]

    terms_f = [
        (wdc, None, k_full["Kd_cov"]),
        (wdr, None, k_full["Kd_rbf"]),
        (wdl, None, k_full["Kd_lap"]),
        (wdc2, None, k_full["Kd_cos2"]),
        (wcl, k_full["Kc_lin"], None),
        (wcr, k_full["Kc_rbf"], None),
        (wcl2, k_full["Kc_lap"], None),
        (wcc2, k_full["Kc_cos2"], None),
        (wom, K_cell_omics, None),
        (wfp, None, K_drug_fp),
    ]
    nmat_f = n0 * np.outer(k_full["tau_rel"] ** bt, k_full["psi_rel"] ** ap)
    P_full_gp, itf = solve_gp(R_full, np.broadcast_to(mu_f[None, :], (N_CELLS, N_DRUGS)), terms_f, nmat_f, max_iter=200)
    val = P_full_gp[va_c, va_d]
    sc = rmse(y_train, oof)
    print(f"  {name:28s}: OOF={sc:.5f}, Valid={rmse(y_valid, val):.5f} (it={itf}, {time.time()-t0:.1f}s)", flush=True)
    saved_gp[name] = (oof.copy(), val.copy())
    if sc < best_p1_sc:
        best_p1_sc = sc
        best_p1_name = name
        best_p1_mats_folds = mats_f
        best_p1_mat_full = P_full_gp

save_preds("m5_gp_v2_best", saved_gp[best_p1_name][0], saved_gp[best_p1_name][1], {"name": best_p1_name, "oof": best_p1_sc, "valid": rmse(y_valid, saved_gp[best_p1_name][1])})
save_preds("m6_gp_v2_nl", saved_gp["E: Pure Strong NL RBF+Lap"][0], saved_gp["E: Pure Strong NL RBF+Lap"][1], {"oof": rmse(y_train, saved_gp["E: Pure Strong NL RBF+Lap"][0]), "valid": rmse(y_valid, saved_gp["E: Pure Strong NL RBF+Lap"][1])})


# =====================================================================
# STEP 3: PASS-2 ITERATIVE REFINED GP (Rebuild kernels from Pass-1 GP matrix!)
# =====================================================================
print("\n=== STEP 3: PASS-2 ITERATIVE REFINED MULTI-KERNEL GP ===", flush=True)
t0 = time.time()
k2_folds = [build_kernels_from_mat(fold_em[f][0], fold_em[f][1], fold_em[f][2], best_p1_mats_folds[f], fold_em[f][5], cp=1.35) for f in range(5)]
k2_full = build_kernels_from_mat(R_full, mu_f, S_f, best_p1_mat_full, loo_f, cp=1.35)

for use_emp, tag in [(False, "Pass2 (StEM Kd + GP1 Cell/Drug NL)"), (True, "Pass2 (Blended GP1-Emp Kd + NL)")]:
    oof = np.zeros(len(train))
    for f in range(5):
        R_tr, mu_k, _, _, _, _ = fold_em[f]
        kf = k2_folds[f]
        Kd_main = 0.6 * kf["Kd_cov"] + 0.4 * kf["Kd_emp"] if use_emp else kf["Kd_cov"]
        terms = [
            (0.95, None, Kd_main),
            (0.20, None, kf["Kd_rbf"]),
            (0.18, None, kf["Kd_lap"]),
            (0.12, None, kf["Kd_cos2"]),
            (0.20, kf["Kc_lin"], None),
            (0.18, kf["Kc_rbf"], None),
            (0.15, kf["Kc_lap"], None),
            (0.10, kf["Kc_cos2"], None),
            (0.25, K_cell_omics, None),
            (0.04, None, K_drug_fp),
        ]
        nmat = 0.085 * np.outer(kf["tau_rel"] ** 0.4, kf["psi_rel"] ** 1.0)
        P_mat, _ = solve_gp(R_tr, np.broadcast_to(mu_k[None, :], (N_CELLS, N_DRUGS)), terms, nmat, max_iter=200)
        m = folds == f
        oof[m] = P_mat[tr_c[m], tr_d[m]]

    Kd_main_f = 0.6 * k2_full["Kd_cov"] + 0.4 * k2_full["Kd_emp"] if use_emp else k2_full["Kd_cov"]
    terms_f = [
        (0.95, None, Kd_main_f),
        (0.20, None, k2_full["Kd_rbf"]),
        (0.18, None, k2_full["Kd_lap"]),
        (0.12, None, k2_full["Kd_cos2"]),
        (0.20, k2_full["Kc_lin"], None),
        (0.18, k2_full["Kc_rbf"], None),
        (0.15, k2_full["Kc_lap"], None),
        (0.10, k2_full["Kc_cos2"], None),
        (0.25, K_cell_omics, None),
        (0.04, None, K_drug_fp),
    ]
    nmat_f = 0.085 * np.outer(k2_full["tau_rel"] ** 0.4, k2_full["psi_rel"] ** 1.0)
    P_full_p2, itf = solve_gp(R_full, np.broadcast_to(mu_f[None, :], (N_CELLS, N_DRUGS)), terms_f, nmat_f, max_iter=200)
    val = P_full_p2[va_c, va_d]
    print(f"  {tag:36s}: OOF={rmse(y_train, oof):.5f}, Valid={rmse(y_valid, val):.5f} (it={itf})", flush=True)
    if not use_emp:
        oof_p2, val_p2 = oof.copy(), val.copy()
        save_preds("m8_gp_pass2", oof_p2, val_p2, {"oof": rmse(y_train, oof_p2), "valid": rmse(y_valid, val_p2)})
    else:
        oof_p2e, val_p2e = oof.copy(), val.copy()
        save_preds("m9_gp_pass2_emp", oof_p2e, val_p2e, {"oof": rmse(y_train, oof_p2e), "valid": rmse(y_valid, val_p2e)})


# =====================================================================
# STEP 4: PER-DRUG SPARSE BIOMARKER (ELASTICNET) RESIDUAL CHECK!
# =====================================================================
print("\n=== STEP 4: PER-DRUG SPARSE BIOMARKER ELASTICNET ON GP RESIDUALS ===", flush=True)
# Test strictly leak-free: fit ElasticNet per drug on GP OOF residuals inside 5 folds (using GroupKFold or same 5F),
# check if sparse individual PCs/tissues predict targeted drug residuals!
t0 = time.time()
oof_gp_best = oof_p2
val_gp_best = val_p2
res_tr_all = y_train - oof_gp_best

# Fast coordinate-descent L1+L2 per drug with internal CV (using 4 folds to fit, predict 5th fold + full -> valid)
oof_bio_res = np.zeros(len(train))
val_bio_res = np.zeros(len(valid))
n_nonzero_drugs = 0
for d in range(N_DRUGS):
    m_va = va_d == d
    m_tr_d = tr_d == d
    # Check inner 5-fold CV for this drug
    for f in range(5):
        fit_m = m_tr_d & (folds != f)
        eval_m = m_tr_d & (folds == f)
        if eval_m.sum() == 0:
            continue
        en = ElasticNetCV(l1_ratio=[0.3, 0.7, 0.95], alphas=[0.05, 0.1, 0.2, 0.4, 0.8], cv=3, max_iter=1000, random_state=42)
        en.fit(X_std_all[tr_c[fit_m]], res_tr_all[fit_m])
        oof_bio_res[eval_m] = en.predict(X_std_all[tr_c[eval_m]])
    en_f = ElasticNetCV(l1_ratio=[0.3, 0.7, 0.95], alphas=[0.05, 0.1, 0.2, 0.4, 0.8], cv=4, max_iter=1000, random_state=42)
    en_f.fit(X_std_all[tr_c[m_tr_d]], res_tr_all[m_tr_d])
    if np.any(en_f.coef_ != 0):
        n_nonzero_drugs += 1
    if m_va.sum() > 0:
        val_bio_res[m_va] = en_f.predict(X_std_all[va_c[m_va]])

print(f"Biomarker ElasticNet done in {time.time()-t0:.1f}s (nonzero drugs={n_nonzero_drugs}/{N_DRUGS})", flush=True)
for scale in [0.0, 0.25, 0.5, 0.75, 1.0]:
    print(f"  GP2 + {scale:.2f}*BioEN: OOF={rmse(y_train, oof_gp_best + scale*oof_bio_res):.5f}, Valid={rmse(y_valid, val_gp_best + scale*val_bio_res):.5f}", flush=True)
save_preds("m10_gp_plus_bioen", oof_gp_best + 0.5*oof_bio_res, val_gp_best + 0.5*val_bio_res)


# =====================================================================
# STEP 5: GAUSSIAN COPULA EM (Clean nu=35) — Save for Diversity!
# =====================================================================
print("\n=== STEP 5: CLEAN COPULA EM (SAVE FOR DIVERSITY) ===", flush=True)
gh_x, gh_w = np.polynomial.hermite.hermgauss(15)
gh_z = np.sqrt(2.0) * gh_x
gh_w = gh_w / np.sqrt(np.pi)

def copula_em_clean(R_obs, em_shrink=0.10, corr_power=1.35, n_iter=16):
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    Z_obs = np.full_like(R_obs, np.nan)
    sorted_vals, sorted_z = [], []
    for d in range(P):
        obs = M[:, d]
        vals = R_obs[obs, d]
        u = (rankdata(vals) - 0.375) / (len(vals) + 0.25)
        z = norm.ppf(u)
        Z_obs[obs, d] = z
        order = np.argsort(z)
        sorted_z.append(z[order])
        sorted_vals.append(vals[order])
    mu, Sigma, _ = fit_student_t_em(Z_obs, em_shrink=em_shrink, n_iter=n_iter, nu=35.0)
    S = clean_cov_power(Sigma, corr_power=corr_power)
    Z_mu = np.zeros((N, P))
    Z_sd = np.zeros((N, P))
    for i in range(N):
        O = np.where(M[i])[0]
        U = np.where(~M[i])[0]
        if len(U) == 0:
            continue
        cf = cho_factor(S[np.ix_(O, O)], lower=True, check_finite=False)
        S_uo = S[np.ix_(U, O)]
        Z_mu[i, U] = mu[U] + S_uo @ cho_solve(cf, Z_obs[i, O] - mu[O], check_finite=False)
        W = cho_solve(cf, S_uo.T, check_finite=False)
        Z_sd[i, U] = np.sqrt(np.maximum(np.diag(S)[U] - np.sum(S_uo * W.T, axis=1), 1e-4))
    P_hat = R_obs.copy()
    for d in range(P):
        U_c = np.where(~M[:, d])[0]
        if len(U_c) == 0:
            continue
        sz, sv = sorted_z[d], sorted_vals[d]
        kt = max(5, len(sz) // 10)
        slo = (sv[kt] - sv[0]) / max(sz[kt] - sz[0], 1e-3)
        shi = (sv[-1] - sv[-1 - kt]) / max(sz[-1] - sz[-1 - kt], 1e-3)
        zq = Z_mu[U_c, d][:, None] + Z_sd[U_c, d][:, None] * gh_z[None, :]
        vq = np.interp(zq, sz, sv)
        b = zq < sz[0]
        a = zq > sz[-1]
        if b.any(): vq[b] = sv[0] + slo * (zq[b] - sz[0])
        if a.any(): vq[a] = sv[-1] + shi * (zq[a] - sz[-1])
        P_hat[U_c, d] = vq @ gh_w
    return P_hat

oof_cop = np.zeros(len(train))
for f in range(5):
    R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
    P_k = copula_em_clean(R_tr)
    m = folds == f
    oof_cop[m] = P_k[tr_c[m], tr_d[m]]
val_cop = copula_em_clean(R_full)[va_c, va_d]
print(f"  Clean Copula-EM: OOF={rmse(y_train, oof_cop):.5f}, Valid={rmse(y_valid, val_cop):.5f}", flush=True)
save_preds("m11_copula_em", oof_cop, val_cop, {"oof": rmse(y_train, oof_cop), "valid": rmse(y_valid, val_cop)})
