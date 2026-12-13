import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "py_pkgs"))
sys.path.insert(0, PROJECT_DIR)
CACHE_DIR = os.path.join(PROJECT_DIR, "data_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse, save_preds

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

# Static Multi-Scale Cell Omics & Drug Fingerprint Kernels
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
X_expr_std = norm_block((kcells[expr_cols].values - kcells[expr_cols].values.mean(0)) / (kcells[expr_cols].values.std(0) + 1e-8))

def rbf_k(X, scale=1.0):
    d2 = cdist(X, X, metric="sqeuclidean")
    return np.exp(-d2 / (np.median(d2) * scale + 1e-8))

def lap_k(X, scale=1.0):
    d1 = cdist(X, X, metric="cityblock")
    return np.exp(-d1 / (np.median(d1) * scale + 1e-8))

def lin_k(X):
    K = X @ X.T
    return K / (np.mean(np.diag(K)) + 1e-8)

def knn_local_kernel(K_sim, k_top=15, floor=1e-4):
    n = K_sim.shape[0]
    S = K_sim.copy()
    np.fill_diagonal(S, -1e9)
    mask = np.zeros_like(S, dtype=np.float64)
    top_idx = np.argpartition(S, -k_top, axis=1)[:, -k_top:]
    mask[np.arange(n)[:, None], top_idx] = 1.0
    A = np.maximum(mask, mask.T) * np.maximum(K_sim, 0.0)
    np.fill_diagonal(A, 1.0)
    ev, ec = np.linalg.eigh(A)
    A_psd = (ec * np.maximum(ev, floor)) @ ec.T
    d = np.sqrt(np.maximum(np.diag(A_psd), 1e-8))
    return A_psd / (d[:, None] * d[None, :])

K_cell_omics = (
    0.20 * lin_k(X_expr) + 0.25 * rbf_k(X_expr, 1.0) + 0.12 * rbf_k(X_expr, 0.4)
    + 0.15 * lap_k(X_expr, 1.0) + 0.10 * rbf_k(X_expr_std, 1.0)
    + 0.05 * rbf_k(X_cnv, 1.0) + 0.05 * rbf_k(X_mut, 1.0) + 0.08 * (X_tis @ X_tis.T)
)
K_cell_omics = 0.5 * (K_cell_omics + K_cell_omics.T)
Kom_spec = K_cell_omics / (np.max(np.linalg.eigvalsh(K_cell_omics)) + 1e-8)

fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
FP = drugs[fp_cols].values.astype(np.float64)
dot_fp = FP @ FP.T
n_fp = FP.sum(axis=1)
K_tanimoto = dot_fp / np.maximum(n_fp[:, None] + n_fp[None, :] - dot_fp, 1e-8)
K_drug_fp = 0.65 * K_tanimoto + 0.35 * rbf_k(FP, 1.0)
K_drug_fp = 0.5 * (K_drug_fp + K_drug_fp.T)


def clean_cov_power(Sigma, cp=1.35):
    d_std = np.sqrt(np.maximum(np.diag(Sigma), 1e-8))
    C = Sigma / (d_std[:, None] * d_std[None, :])
    C = np.sign(C) * (np.abs(C) ** cp)
    np.fill_diagonal(C, 1.0)
    ev, ec = np.linalg.eigh(C)
    C = (ec * np.maximum(ev, 1e-4)) @ ec.T
    S = C * (d_std[:, None] * d_std[None, :])
    return 0.5 * (S + S.T)


def fit_student_t_em(R_obs, em_shrink=0.10, n_iter=12, nu=35.0):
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
        Cacc = np.zeros((P, P), dtype=np.float64)
        taus = np.ones(N, dtype=np.float64)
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
                Cacc[np.ix_(U, U)] += Sigma[np.ix_(U, U)] - Suo @ W
        mu = (taus[:, None] * Yt).sum(axis=0) / taus.sum()
        Yc = Yt - mu
        Sn = 0.5 * (((taus[:, None] * Yc).T @ Yc + Cacc) / N + (((taus[:, None] * Yc).T @ Yc + Cacc) / N).T)
        Sigma = (1.0 - em_shrink) * Sn + em_shrink * np.diag(np.diag(Sn))
    return mu, Sigma


def exact_loo_and_pred(R_obs, mu, S):
    M = ~np.isnan(R_obs)
    P_hat = R_obs.copy()
    loo_err = np.full((N, P), np.nan, dtype=np.float64)
    for i in range(N):
        O, U = np.where(M[i])[0], np.where(~M[i])[0]
        if len(O) == 0: continue
        cf = cho_factor(S[np.ix_(O, O)], lower=True, check_finite=False)
        do = R_obs[i, O] - mu[O]
        zo = cho_solve(cf, do, check_finite=False)
        S_inv = cho_solve(cf, np.eye(len(O)), check_finite=False)
        p_diag = np.maximum(np.diag(S_inv), 1e-8)
        loo_err[i, O] = zo / p_diag
        if len(U) > 0:
            P_hat[i, U] = mu[U] + S[np.ix_(U, O)] @ zo
    return P_hat, loo_err


def solve_gp(R_obs, mu_mat, terms, noise_mat, max_iter=150, tol=1e-6):
    M = ~np.isnan(R_obs)
    r_obs = np.where(M, R_obs - mu_mat, 0.0)

    def matvec(V):
        out = np.zeros((N, P), dtype=np.float64)
        for w, Kc, Kd in terms:
            if w <= 1e-9: continue
            if Kc is None: out += w * (V @ Kd.T)
            elif Kd is None: out += w * (Kc @ V)
            else: out += w * ((Kc @ V) @ Kd.T)
        return out

    diag_K = np.zeros((N, P), dtype=np.float64)
    for w, Kc, Kd in terms:
        if w <= 1e-9: continue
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
    for _ in range(max_iter):
        Ap = np.where(M, matvec(p) + noise_mat * p, 0.0)
        pAp = np.sum(p * Ap)
        if pAp <= 1e-20: break
        alpha = rz_old / pAp
        x += alpha * p
        r -= alpha * Ap
        if np.sqrt(np.sum(r * r)) / b_norm < tol: break
        z = inv_diag * r
        rz_new = np.sum(r * z)
        p = z + (rz_new / (rz_old + 1e-20)) * p
        rz_old = rz_new
    return mu_mat + matvec(x)


def build_terms(R_obs, Sc, P_init, d_mse, c_mse, emp_w=0.35):
    M = ~np.isnan(R_obs)
    w_d = 1.0 / np.sqrt(np.maximum(d_mse, 0.05)); w_d /= np.mean(w_d)
    w_c = 1.0 / np.sqrt(np.maximum(c_mse, 0.05)); w_c /= np.mean(w_c)
    Yc = np.where(M, R_obs, P_init)
    Yw_c = Yc * w_d[None, :]
    Yw_d = (Yc * w_c[:, None]).T

    Kd_cov = Sc / np.mean(np.diag(Sc))
    Ycd = Yc - Yc.mean(axis=0, keepdims=True)
    Semp = 0.92 * ((Ycd.T @ Ycd) / N) + 0.08 * np.diag(np.diag((Ycd.T @ Ycd) / N))
    Kd_emp = clean_cov_power(Semp, cp=1.35); Kd_emp /= np.mean(np.diag(Kd_emp))
    Kd_main = (1.0 - emp_w) * Kd_cov + emp_w * Kd_emp

    return [
        (0.75, None, Kd_main), (0.20, None, rbf_k(Yw_d, 1.0)), (0.20, None, lap_k(Yw_d, 1.0)),
        (0.20, lin_k(Yw_c), None), (0.20, rbf_k(Yw_c, 1.0), None), (0.15, lap_k(Yw_c, 1.0), None),
        (0.26, K_cell_omics, None), (0.04, None, K_drug_fp),
    ]


def run_irls_gp_fold(R_ctx, c_arr, d_arr):
    """
    Entry-Wise Bayesian Student-t & Asymmetric Robust Multi-Kernel GP (IRLS-GP v4)!
    Downweights individual corrupted observations (i, d') in R_ctx rather than just whole rows/cols!
    """
    M = ~np.isnan(R_ctx)
    mu, S = fit_student_t_em(R_ctx, em_shrink=0.10, n_iter=12, nu=35.0)
    Sc = clean_cov_power(S, cp=1.35)
    P0, loo_err = exact_loo_and_pred(R_ctx, mu, Sc)

    global_mse = np.nanmean(loo_err ** 2)
    d_cnt = np.sum(~np.isnan(loo_err), axis=0)
    c_cnt = np.sum(~np.isnan(loo_err), axis=1)
    d_mse = (np.nansum(loo_err ** 2, axis=0) + 25.0 * global_mse) / (d_cnt + 25.0)
    c_mse = (np.nansum(loo_err ** 2, axis=1) + 25.0 * global_mse) / (c_cnt + 25.0)
    psi_rel = d_mse / np.mean(d_mse)
    tau_rel = c_mse / np.mean(c_mse)
    mu_mat = np.broadcast_to(mu[None, :], (N, P))
    nmat_base = 0.09 * np.outer(tau_rel ** 0.4, psi_rel ** 0.95)
    sig_entry = np.sqrt(np.maximum(np.outer(tau_rel ** 0.5, d_mse), 0.06))

    # Pass-1 Gaussian baseline -> Pass-2 kernel bank
    t1 = build_terms(R_ctx, Sc, P0, d_mse, c_mse, emp_w=0.15)
    P_g1 = solve_gp(R_ctx, mu_mat, t1, nmat_base, max_iter=140)
    t2 = build_terms(R_ctx, Sc, P_g1, d_mse, c_mse, emp_w=0.35)
    P_g2 = solve_gp(R_ctx, mu_mat, t2, nmat_base, max_iter=140)

    # Exact LOO standardized residual on observed entries for Entry-Wise IRLS!
    z_loo = np.where(M, np.nan_to_num(loo_err, nan=0.0) / sig_entry, 0.0)

    # 1. Symmetric Entry-Wise Student-t IRLS (nu = 4.0, 2 IRLS passes!)
    # Student-t weight w_ij = (nu + 1) / (nu + z^2) => noise variance *= (nu + z^2) / (nu + 1)
    P_st4 = P_g2.copy()
    z_cur = z_loo.copy()
    for it in range(2):
        # Inflate entry noise ONLY for outliers (keep clean entries at baseline or slight sharpening)
        mult = np.clip((4.0 + z_cur ** 2) / 5.0, 0.70, 12.0)
        nmat_st4 = nmat_base * mult
        P_st4 = solve_gp(R_ctx, mu_mat, t2, nmat_st4, max_iter=140)
        # Update z using blend of exact LOO and rescaled GP residual!
        r_gp = np.where(M, (R_ctx - P_st4) * 2.4 / sig_entry, 0.0)
        z_cur = 0.5 * z_loo + 0.5 * r_gp

    # 2. Heavy-Tail Entry-Wise Student-t / Cauchy IRLS (nu = 1.8, strong outlier rejection!)
    P_st2 = P_g2.copy()
    z_cur = z_loo.copy()
    for it in range(2):
        mult = np.clip((1.8 + z_cur ** 2) / 2.8, 0.60, 20.0)
        P_st2 = solve_gp(R_ctx, mu_mat, t2, nmat_base * mult, max_iter=140)
        r_gp = np.where(M, (R_ctx - P_st2) * 2.4 / sig_entry, 0.0)
        z_cur = 0.5 * z_loo + 0.5 * r_gp

    # 3. Asymmetric Tail-Preserving IRLS (stronger rejection of positive spikes z > 0 & low noise on true deep neg hits!)
    # If an observed entry is strongly negative AND agrees with GP (P_g2 < -1.0 and R_ctx < -1.0), sharpen weight (0.5x noise!)
    # If an observed entry has a large positive or isolated spike |z| > 2, strongly downweight it!
    mult_asym = np.clip((3.0 + np.where(z_loo > 0, 1.4, 0.8) * (z_loo ** 2)) / 4.0, 0.65, 16.0)
    confirmed_neg = M & (P_g2 < -1.0) & (R_ctx < -1.0) & (np.abs(z_loo) < 1.8)
    mult_asym = np.where(confirmed_neg, mult_asym * 0.60, mult_asym)
    P_asym = solve_gp(R_ctx, mu_mat, t2, nmat_base * mult_asym, max_iter=140)

    # 4. Also compute Clean-Imputed Kernel Re-Solve (Pass-3 using P_st4 clean matrix!)
    t3 = build_terms(R_ctx, Sc, P_st4, d_mse, c_mse, emp_w=0.40)
    mult3 = np.clip((4.0 + (0.5 * z_loo + 0.5 * np.where(M, (R_ctx - P_st4) * 2.4 / sig_entry, 0.0)) ** 2) / 5.0, 0.70, 12.0)
    P_st4_p3 = solve_gp(R_ctx, mu_mat, t3, nmat_base * mult3, max_iter=140)

    # Diagnostic: average outlier inflation around this cell & drug
    cell_out_frac = np.nanmean(np.where(M, (np.abs(z_loo) > 2.2).astype(float), np.nan), axis=1)
    drug_out_frac = np.nanmean(np.where(M, (np.abs(z_loo) > 2.2).astype(float), np.nan), axis=0)

    return pd.DataFrame({
        "irls_base_g2": P_g2[c_arr, d_arr],
        "irls_st4": P_st4[c_arr, d_arr],
        "irls_st4_p3": P_st4_p3[c_arr, d_arr],
        "irls_st2": P_st2[c_arr, d_arr],
        "irls_asym": P_asym[c_arr, d_arr],
        "d_gp_irls4": P_g2[c_arr, d_arr] - P_st4_p3[c_arr, d_arr],
        "d_gp_irls2": P_g2[c_arr, d_arr] - P_st2[c_arr, d_arr],
        "d_gp_asym":  P_g2[c_arr, d_arr] - P_asym[c_arr, d_arr],
        "d_irls4_asym": P_st4_p3[c_arr, d_arr] - P_asym[c_arr, d_arr],
        "cell_out_frac": cell_out_frac[c_arr],
        "drug_out_frac": drug_out_frac[d_arr],
    })


if __name__ == "__main__":
    print("=== RUNNING ENTRY-WISE ROBUST STUDENT-T & ASYMMETRIC IRLS GP v4 (10F + VALID) ===", flush=True)
    parts = []
    for f in range(10):
        tf0 = time.time()
        R_tr = build_matrix(train[folds_10 != f], N, P)
        m = folds_10 == f
        df_f = run_irls_gp_fold(R_tr, tr_c[m], tr_d[m])
        parts.append((np.where(m)[0], df_f))
        print(f"  Fold {f}: base={rmse(y_tr[m], df_f['irls_base_g2']):.5f} | st4_p3={rmse(y_tr[m], df_f['irls_st4_p3']):.5f} | st2={rmse(y_tr[m], df_f['irls_st2']):.5f} | asym={rmse(y_tr[m], df_f['irls_asym']):.5f} ({time.time()-tf0:.1f}s)", flush=True)

    cols = list(parts[0][1].columns)
    I_tr = pd.DataFrame(index=np.arange(len(train)), columns=cols)
    for idxs, sdf in parts:
        I_tr.iloc[idxs] = sdf.values
    I_va = run_irls_gp_fold(R_full, va_c, va_d)

    for c in cols:
        I_tr[c] = I_tr[c].astype(np.float32)
        I_va[c] = I_va[c].astype(np.float32)

    print("\n=== IRLS GP v4 SUMMARY (PURE PROBABILISTIC KERNEL MODEL) ===", flush=True)
    for mc in ["irls_base_g2", "irls_st4", "irls_st4_p3", "irls_st2", "irls_asym"]:
        print(f"  {mc:16s}: 10F OOF={rmse(y_tr, I_tr[mc].values):.5f} | Valid={rmse(y_va, I_va[mc].values):.5f}", flush=True)

    save_preds("base10f_irls_st4_p3", I_tr["irls_st4_p3"].values, I_va["irls_st4_p3"].values,
               {"oof": rmse(y_tr, I_tr["irls_st4_p3"].values), "valid": rmse(y_va, I_va["irls_st4_p3"].values)})
    save_preds("base10f_irls_st2", I_tr["irls_st2"].values, I_va["irls_st2"].values,
               {"oof": rmse(y_tr, I_tr["irls_st2"].values), "valid": rmse(y_va, I_va["irls_st2"].values)})
    save_preds("base10f_irls_asym", I_tr["irls_asym"].values, I_va["irls_asym"].values,
               {"oof": rmse(y_tr, I_tr["irls_asym"].values), "valid": rmse(y_va, I_va["irls_asym"].values)})

    I_tr.to_pickle(os.path.join(CACHE_DIR, "irls_v4_tr.pkl"))
    I_va.to_pickle(os.path.join(CACHE_DIR, "irls_v4_va.pkl"))
    print(f"Saved irls_v4_tr/va {I_tr.shape} in {time.time()-t0_all:.1f}s!", flush=True)
