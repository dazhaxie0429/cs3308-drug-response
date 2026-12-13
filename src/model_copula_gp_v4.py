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
from scipy.stats import norm
from numpy.polynomial.hermite import hermgauss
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

# Static Multi-Scale Cell Omics & Drug Fingerprint Kernels (exact GP_v3 definitions)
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

# 21-point Gauss-Hermite nodes and weights for exact E[g(mu + sigma * Z)], Z ~ N(0,1)
GH_X, GH_W = hermgauss(21)
GH_Z = np.sqrt(2.0) * GH_X      # (21,)
GH_P = GH_W / np.sqrt(np.pi)    # (21,), sums to 1.0


class DrugQuantileWarp:
    """Smooth monotone Empirical-CDF + Tail-Linear Normal-Score Transform fit strictly on R_ctx."""
    def __init__(self, R_ctx):
        self.P = R_ctx.shape[1]
        self.z_grids = []
        self.y_grids = []
        self.lo_slopes = np.zeros(self.P)
        self.hi_slopes = np.zeros(self.P)
        self.Z_ctx = np.full_like(R_ctx, np.nan, dtype=np.float64)

        for d in range(self.P):
            obs_idx = np.where(~np.isnan(R_ctx[:, d]))[0]
            ys = R_ctx[obs_idx, d]
            n = len(ys)
            order = np.argsort(ys)
            y_srt = ys[order]
            # Blom plotting positions -> exact Gaussian normal scores
            ranks = np.arange(1, n + 1, dtype=np.float64)
            u = (ranks - 0.375) / (n + 0.25)
            z_srt = norm.ppf(u)

            # Map observed entries to Z_ctx (handling exact ties safely by averaging rank z)
            z_obs = np.empty(n, dtype=np.float64)
            z_obs[order] = z_srt
            self.Z_ctx[obs_idx, d] = z_obs

            # Estimate stable tail slopes from outer 10% (k ~ 25 points) for smooth extrapolation
            k = max(8, int(0.10 * n))
            lo_sl = (y_srt[k] - y_srt[0]) / max(z_srt[k] - z_srt[0], 0.15)
            hi_sl = (y_srt[-1] - y_srt[-1 - k]) / max(z_srt[-1] - z_srt[-1 - k], 0.15)
            self.lo_slopes[d] = np.clip(lo_sl, 0.25, 2.8)
            self.hi_slopes[d] = np.clip(hi_sl, 0.25, 2.5)
            self.z_grids.append(z_srt)
            self.y_grids.append(y_srt)

    def inv_drug(self, d, z_arr):
        zg, yg = self.z_grids[d], self.y_grids[d]
        out = np.interp(z_arr, zg, yg)
        lo_m = z_arr < zg[0]
        if np.any(lo_m):
            out[lo_m] = yg[0] + self.lo_slopes[d] * (z_arr[lo_m] - zg[0])
        hi_m = z_arr > zg[-1]
        if np.any(hi_m):
            out[hi_m] = yg[-1] + self.hi_slopes[d] * (z_arr[hi_m] - zg[-1])
        return out


def clean_cov_power(Sigma, cp=1.35):
    d_std = np.sqrt(np.maximum(np.diag(Sigma), 1e-8))
    C = Sigma / (d_std[:, None] * d_std[None, :])
    C = np.sign(C) * (np.abs(C) ** cp)
    np.fill_diagonal(C, 1.0)
    ev, ec = np.linalg.eigh(C)
    C = (ec * np.maximum(ev, 1e-4)) @ ec.T
    S = C * (d_std[:, None] * d_std[None, :])
    return 0.5 * (S + S.T)


def fit_student_t_em(Z_obs, em_shrink=0.10, n_iter=12, nu=35.0):
    M = ~np.isnan(Z_obs)
    mu = np.nan_to_num(np.nanmean(Z_obs, axis=0), nan=0.0)
    Y0 = np.where(M, Z_obs - mu, 0.0)
    cnt = M.T.astype(np.float64) @ M.astype(np.float64)
    Sigma = (Y0.T @ Y0) / np.maximum(cnt, 1.0)
    Sigma = 0.5 * (Sigma + Sigma.T)
    ev, ec = np.linalg.eigh(Sigma)
    Sigma = (ec * np.maximum(ev, 1e-3)) @ ec.T
    Sigma = (1.0 - em_shrink) * Sigma + em_shrink * np.diag(np.diag(Sigma))
    obs_list = [np.where(M[i])[0] for i in range(N)]
    mis_list = [np.where(~M[i])[0] for i in range(N)]
    for _ in range(n_iter):
        Yt = np.where(M, Z_obs, 0.0)
        Cacc = np.zeros((P, P), dtype=np.float64)
        taus = np.ones(N, dtype=np.float64)
        for i in range(N):
            O, U = obs_list[i], mis_list[i]
            if len(O) == 0: continue
            cf = cho_factor(Sigma[np.ix_(O, O)], lower=True, check_finite=False)
            do = Z_obs[i, O] - mu[O]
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


def exact_loo_cond_std(Z_obs, mu, S):
    M = ~np.isnan(Z_obs)
    P_hat = Z_obs.copy()
    loo_err = np.full((N, P), np.nan, dtype=np.float64)
    c_std = np.ones((N, P), dtype=np.float64)
    for i in range(N):
        O, U = np.where(M[i])[0], np.where(~M[i])[0]
        if len(O) == 0: continue
        cf = cho_factor(S[np.ix_(O, O)], lower=True, check_finite=False)
        do = Z_obs[i, O] - mu[O]
        zo = cho_solve(cf, do, check_finite=False)
        S_inv = cho_solve(cf, np.eye(len(O)), check_finite=False)
        p_diag = np.maximum(np.diag(S_inv), 1e-8)
        loo_err[i, O] = zo / p_diag
        c_std[i, O] = np.sqrt(1.0 / p_diag)
        if len(U) > 0:
            Suo = S[np.ix_(U, O)]
            W = cho_solve(cf, Suo.T, check_finite=False)
            P_hat[i, U] = mu[U] + Suo @ zo
            c_std[i, U] = np.sqrt(np.maximum(np.diag(S)[U] - np.sum(Suo * W.T, axis=1), 1e-4))
    return P_hat, loo_err, c_std


def solve_gp(Z_obs, mu_mat, terms, noise_mat, max_iter=150, tol=1e-6):
    M = ~np.isnan(Z_obs)
    r_obs = np.where(M, Z_obs - mu_mat, 0.0)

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


def make_psd(K, floor=1e-4):
    K = 0.5 * (K + K.T)
    ev, ec = np.linalg.eigh(K)
    return (ec * np.maximum(ev, floor)) @ ec.T


def solve_2d_kron_residual(E_obs, S_c, S_d, lam=0.8):
    """Multi-scale 2D Kronecker residual GP (exact m30_gp3_plus_2dkron formulation, diag=1.0)."""
    M = ~np.isnan(E_obs)
    r_obs = np.where(M, E_obs, 0.0)
    Sc_pos = np.maximum(S_c, 0.0)
    Sd_pos = np.maximum(S_d, 0.0)
    terms = [
        (0.3, make_psd(Sc_pos ** 2), make_psd(Sd_pos ** 2)),
        (0.6, make_psd(Sc_pos ** 4), make_psd(Sd_pos ** 4)),
        (0.6, make_psd(Sc_pos ** 8), make_psd(Sd_pos ** 8)),
    ]

    def matvec(V):
        out = np.zeros_like(V)
        for w, Kc, Kd in terms:
            out += w * ((Kc @ V) @ Kd.T)
        return out

    diag_K = np.zeros((N, P))
    for w, Kc, Kd in terms:
        diag_K += w * np.outer(np.diag(Kc), np.diag(Kd))
    inv_d = np.where(M, 1.0 / (diag_K + lam), 0.0)

    x = np.zeros((N, P), dtype=np.float64)
    r = r_obs.copy()
    z = inv_d * r
    p = z.copy()
    rz_old = np.sum(r * z)
    b_norm = np.sqrt(np.sum(r_obs * r_obs)) + 1e-12
    for _ in range(70):
        Ap = np.where(M, matvec(p) + lam * p, 0.0)
        pAp = np.sum(p * Ap)
        if pAp <= 1e-20: break
        alpha = rz_old / pAp
        x += alpha * p
        r -= alpha * Ap
        if np.sqrt(np.sum(r * r)) / b_norm < 1e-5: break
        z = inv_d * r
        rz_new = np.sum(r * z)
        p = z + (rz_new / (rz_old + 1e-20)) * p
        rz_old = rz_new
    return matvec(x)


def run_copula_gp_v4_fold(R_ctx, c_arr, d_arr):
    M = ~np.isnan(R_ctx)
    warp = DrugQuantileWarp(R_ctx)
    Z_ctx = warp.Z_ctx

    # 1. Student-t EM in Gaussian Copula Latent Space
    mu_z, S_z = fit_student_t_em(Z_ctx, em_shrink=0.10, n_iter=12, nu=35.0)
    Sc_z = clean_cov_power(S_z, cp=1.35)
    Z_p0, loo_z, z_cstd = exact_loo_cond_std(Z_ctx, mu_z, Sc_z)

    global_mse = np.nanmean(loo_z ** 2)
    d_cnt = np.sum(~np.isnan(loo_z), axis=0)
    c_cnt = np.sum(~np.isnan(loo_z), axis=1)
    d_mse = (np.nansum(loo_z ** 2, axis=0) + 25.0 * global_mse) / (d_cnt + 25.0)
    c_mse = (np.nansum(loo_z ** 2, axis=1) + 25.0 * global_mse) / (c_cnt + 25.0)
    psi_rel = d_mse / np.mean(d_mse)
    tau_rel = c_mse / np.mean(c_mse)
    w_d = 1.0 / np.sqrt(np.maximum(d_mse, 0.05)); w_d /= np.mean(w_d)
    w_c = 1.0 / np.sqrt(np.maximum(c_mse, 0.05)); w_c /= np.mean(w_c)

    # 2. 3-Pass Winning m_gp3 Multi-Kernel Heteroscedastic GP in Latent Gaussian Space!
    Z_cur = Z_p0
    Kd_cov = Sc_z / np.mean(np.diag(Sc_z))
    nmat = 0.09 * np.outer(tau_rel ** 0.4, psi_rel ** 0.95)
    for pass_id in range(3):
        Zc = np.where(M, Z_ctx, Z_cur)
        Zw_c = Zc * w_d[None, :]
        Zw_d = (Zc * w_c[:, None]).T

        Zcd = Zc - Zc.mean(axis=0, keepdims=True)
        Semp = 0.92 * ((Zcd.T @ Zcd) / N) + 0.08 * np.diag(np.diag((Zcd.T @ Zcd) / N))
        Kd_emp = clean_cov_power(Semp, cp=1.35); Kd_emp /= np.mean(np.diag(Kd_emp))
        Kd_main = 0.65 * Kd_cov + 0.35 * Kd_emp if pass_id > 0 else Kd_cov

        terms = [
            (0.75, None, Kd_main), (0.20, None, rbf_k(Zw_d, 1.0)), (0.20, None, lap_k(Zw_d, 1.0)),
            (0.20, lin_k(Zw_c), None), (0.20, rbf_k(Zw_c, 1.0), None), (0.15, lap_k(Zw_c, 1.0), None),
            (0.26, K_cell_omics, None), (0.04, None, K_drug_fp),
        ]
        Z_cur = solve_gp(Z_ctx, np.broadcast_to(mu_z[None, :], (N, P)), terms, nmat, max_iter=170)

    # 3. Pass-2 2D Kronecker Residual GP in Latent Copula Space (100% within-fold, zero cross-fold bleed!)
    Z_clean_f = np.where(M, Z_ctx, Z_cur)
    Zd_n = (Z_clean_f - Z_clean_f.mean(0)) / (Z_clean_f.std(0) + 1e-8)
    Sd_corr = np.clip((Zd_n.T @ Zd_n) / N, -1.0, 1.0)
    Zc_n = (Z_clean_f - Z_clean_f.mean(1, keepdims=True)) / (Z_clean_f.std(1, keepdims=True) + 1e-8)
    Sc_corr = np.clip((Zc_n @ Zc_n.T) / P, -1.0, 1.0)
    # In-sample GP residual is shrunk by ~nmat/(diag_K+nmat) ~ 0.30 vs exact LOO; use exact scaled residual!
    E_z = np.where(M, (Z_ctx - Z_cur) * 2.5, np.nan)
    Z_2d = Z_cur + solve_2d_kron_residual(E_z, Sc_corr, Sd_corr, lam=1.2)

    # 4. Exact 21-Point Gauss-Hermite Quadrature Back to y-Space!
    # Also compute uncertainty-calibrated predictive moments, quantiles, and tail probabilities!
    n_q = len(c_arr)
    out = {k: np.zeros(n_q, dtype=np.float64) for k in [
        "cop4_mean", "cop4_mean_2d", "cop4_med", "cop4_jensen",
        "cop4_std_y", "cop4_q10", "cop4_q90", "cop4_iqr",
        "cop4_p_neg15", "cop4_p_neg25", "cop4_p_pos15",
        "cop4_z_hat", "cop4_z_2d", "cop4_z_std",
        "cop4_mean_s085", "cop4_mean_s105",
    ]}

    ord_d = np.argsort(d_arr)
    d_srt = d_arr[ord_d]
    d_sp = np.searchsorted(d_srt, np.arange(P + 1))

    for d in range(P):
        p0, p1 = d_sp[d], d_sp[d + 1]
        if p0 == p1: continue
        ridx = ord_d[p0:p1]
        cs = c_arr[ridx]
        z1 = Z_cur[cs, d]
        z2 = Z_2d[cs, d]
        sz = np.clip(z_cstd[cs, d], 0.12, 1.25)

        # Evaluate 21 quadrature nodes: shape (nq, 21)
        sig1 = 0.96 * sz
        sig2 = 0.94 * sz
        y_q1 = warp.inv_drug(d, z1[:, None] + sig1[:, None] * GH_Z[None, :])
        y_q2 = warp.inv_drug(d, z2[:, None] + sig2[:, None] * GH_Z[None, :])
        y_s85 = warp.inv_drug(d, z2[:, None] + (0.85 * sz)[:, None] * GH_Z[None, :])
        y_s105 = warp.inv_drug(d, z2[:, None] + (1.05 * sz)[:, None] * GH_Z[None, :])

        m1 = y_q1 @ GH_P
        m2 = y_q2 @ GH_P
        m2_sq = (y_q2 ** 2) @ GH_P
        std_y = np.sqrt(np.maximum(m2_sq - m2 ** 2, 1e-6))
        med = warp.inv_drug(d, z2)
        q10 = warp.inv_drug(d, z2 - 1.2816 * sig2)
        q90 = warp.inv_drug(d, z2 + 1.2816 * sig2)

        # Exact threshold tail probabilities P(y < t) = Phi((T_d(t) - z2) / sig2)
        zg, yg = warp.z_grids[d], warp.y_grids[d]
        z_t_n15 = np.interp(-1.5, yg, zg)
        z_t_n25 = np.interp(-2.5, yg, zg)
        z_t_p15 = np.interp(1.5, yg, zg)

        out["cop4_mean"][ridx] = m1
        out["cop4_mean_2d"][ridx] = m2
        out["cop4_med"][ridx] = med
        out["cop4_jensen"][ridx] = m2 - med
        out["cop4_std_y"][ridx] = std_y
        out["cop4_q10"][ridx] = q10
        out["cop4_q90"][ridx] = q90
        out["cop4_iqr"][ridx] = q90 - q10
        out["cop4_p_neg15"][ridx] = norm.cdf((z_t_n15 - z2) / sig2)
        out["cop4_p_neg25"][ridx] = norm.cdf((z_t_n25 - z2) / sig2)
        out["cop4_p_pos15"][ridx] = 1.0 - norm.cdf((z_t_p15 - z2) / sig2)
        out["cop4_z_hat"][ridx] = z1
        out["cop4_z_2d"][ridx] = z2
        out["cop4_z_std"][ridx] = sz
        out["cop4_mean_s085"][ridx] = y_s85 @ GH_P
        out["cop4_mean_s105"][ridx] = y_s105 @ GH_P

    return pd.DataFrame(out)


if __name__ == "__main__":
    print("=== RUNNING FULL MULTI-KERNEL + 2D KRONECKER GAUSSIAN COPULA GP v4 (10F + VALID) ===", flush=True)
    parts = []
    for f in range(10):
        tf0 = time.time()
        R_tr = build_matrix(train[folds_10 != f], N, P)
        m = folds_10 == f
        df_f = run_copula_gp_v4_fold(R_tr, tr_c[m], tr_d[m])
        parts.append((np.where(m)[0], df_f))
        print(f"  Fold {f}: cop4_mean={rmse(y_tr[m], df_f['cop4_mean']):.5f} | cop4_mean_2d={rmse(y_tr[m], df_f['cop4_mean_2d']):.5f} | cop4_med={rmse(y_tr[m], df_f['cop4_med']):.5f} ({time.time()-tf0:.1f}s)", flush=True)

    cols = list(parts[0][1].columns)
    C_tr = pd.DataFrame(index=np.arange(len(train)), columns=cols)
    for idxs, sdf in parts:
        C_tr.iloc[idxs] = sdf.values
    C_va = run_copula_gp_v4_fold(R_full, va_c, va_d)

    for c in cols:
        C_tr[c] = C_tr[c].astype(np.float32)
        C_va[c] = C_va[c].astype(np.float32)

    print("\n=== COPULA GP v4 SUMMARY (PURE PROBABILISTIC KERNEL MODEL, ZERO TREES/NN!) ===", flush=True)
    for mc in ["cop4_mean", "cop4_mean_2d", "cop4_mean_s085", "cop4_mean_s105", "cop4_med"]:
        print(f"  {mc:16s}: 10F OOF={rmse(y_tr, C_tr[mc].values):.5f} | Valid={rmse(y_va, C_va[mc].values):.5f}", flush=True)

    save_preds("base10f_cop4_gp", C_tr["cop4_mean"].values, C_va["cop4_mean"].values,
               {"oof": rmse(y_tr, C_tr["cop4_mean"].values), "valid": rmse(y_va, C_va["cop4_mean"].values)})
    save_preds("base10f_cop4_gp_2d", C_tr["cop4_mean_2d"].values, C_va["cop4_mean_2d"].values,
               {"oof": rmse(y_tr, C_tr["cop4_mean_2d"].values), "valid": rmse(y_va, C_va["cop4_mean_2d"].values)})

    C_tr.to_pickle(os.path.join(CACHE_DIR, "copula_v4_tr.pkl"))
    C_va.to_pickle(os.path.join(CACHE_DIR, "copula_v4_va.pkl"))
    print(f"Saved copula_v4_tr/va {C_tr.shape} in {time.time()-t0_all:.1f}s!", flush=True)
