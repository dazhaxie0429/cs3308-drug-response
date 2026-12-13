import time
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.stats import norm, rankdata
from sklearn.linear_model import RidgeCV, ElasticNetCV
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse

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
# 0. Inspect the 2 big mask singular values & drug missingness blocks
# =====================================================================
M_tr = (~np.isnan(R_full)).astype(np.float64)
test_known = data["test"][data["test"]["setting"] == "known_cell"]
M_all = np.zeros((N_CELLS, N_DRUGS), dtype=np.float64)
for df in (train, valid, test_known):
    M_all[df["kc_idx"].values, df["d_idx"].values] = 1.0
print("=== 0. MISSINGNESS BLOCK STRUCTURE ===", flush=True)
d_tot = M_all.sum(axis=0)
c_tot = M_all.sum(axis=1)
print("Drug total coverage (train+val+tk) histogram bins:", np.histogram(d_tot, bins=[0, 150, 300, 420, 470, 500])[0])
print("Cell total coverage (train+val+tk) histogram bins:", np.histogram(c_tot, bins=[0, 100, 150, 190, 210, 235])[0])

# Check density scaling curve on EM-MVN (from 40%, 52%, 65% of measured pairs)
def fit_em_cov_fast(R_obs, em_shrink=0.10, n_iter=15, student_t_df=None):
    """
    EM for MVN or Multivariate Student-t (robust to heavy tails & per-cell scale variance!).
    If student_t_df is set (e.g. nu=6.0), each cell gets posterior scale weight tau_i = (nu + |O_i|) / (nu + d_i^2)!
    """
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
            if student_t_df is not None:
                maha = float(diff_o @ sol_o)
                taus[i] = (student_t_df + len(O)) / (student_t_df + maha)
            if len(U) > 0:
                S_uo = Sigma[np.ix_(U, O)]
                W = cho_solve(cf, S_uo.T, check_finite=False)
                Y_tilde[i, U] = mu[U] + S_uo @ sol_o
                C_accum[np.ix_(U, U)] += (Sigma[np.ix_(U, U)] - S_uo @ W)
        # Weighted M-step
        w_sum = taus.sum()
        mu = (taus[:, None] * Y_tilde).sum(axis=0) / w_sum
        Yc = Y_tilde - mu
        S_new = ((taus[:, None] * Yc).T @ Yc + C_accum) / N
        S_new = 0.5 * (S_new + S_new.T)
        Sigma = (1.0 - em_shrink) * S_new + em_shrink * np.diag(np.diag(S_new))
    return mu, Sigma, Y_tilde


def predict_from_sigma(R_obs, mu, Sigma, corr_power=1.30, eig_alpha=0.0):
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    S = Sigma.copy()
    if eig_alpha > 0.0:
        # Nonlinear eigenvalue floor / shrinkage toward median bulk
        ev, ec = np.linalg.eigh(S)
        # Ledoit-Wolf-like gentle boost to tiny eigenvalues only
        ev_new = np.sqrt(ev**2 + eig_alpha**2)
        S = (ec * ev_new) @ ec.T
    if corr_power != 1.0:
        d_std = np.sqrt(np.maximum(np.diag(S), 1e-8))
        C = S / (d_std[:, None] * d_std[None, :])
        C = np.sign(C) * (np.abs(C) ** corr_power)
        np.fill_diagonal(C, 1.0)
        ev, ec = np.linalg.eigh(C)
        C = (ec * np.maximum(ev, 1e-4)) @ ec.T
        S = C * (d_std[:, None] * d_std[None, :])
    P_hat = R_obs.copy()
    for i in range(N):
        O = np.where(M[i])[0]
        U = np.where(~M[i])[0]
        if len(U) == 0:
            continue
        cf = cho_factor(S[np.ix_(O, O)], lower=True, check_finite=False)
        P_hat[i, U] = mu[U] + S[np.ix_(U, O)] @ cho_solve(cf, R_obs[i, O] - mu[O], check_finite=False)
    return P_hat


print("\n=== 1. STUDENT-t ROBUST EM vs GAUSSIAN EM vs EIGENVALUE CLEANING ===", flush=True)
for nu in [None, 10.0, 20.0, 50.0]:
    for em_sh in [0.06, 0.10]:
        t0 = time.time()
        oof = np.zeros(len(train))
        for f in range(5):
            R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
            mu_k, S_k, _ = fit_em_cov_fast(R_tr, em_shrink=em_sh, n_iter=15, student_t_df=nu)
            P_mat = predict_from_sigma(R_tr, mu_k, S_k, corr_power=1.35)
            m = folds == f
            oof[m] = P_mat[tr_c[m], tr_d[m]]
        mu_f, S_f, _ = fit_em_cov_fast(R_full, em_shrink=em_sh, n_iter=15, student_t_df=nu)
        P_full = predict_from_sigma(R_full, mu_f, S_f, corr_power=1.35)
        val = P_full[va_c, va_d]
        print(f"  EM(nu={str(nu):>4s}, sh={em_sh:.2f}, cp=1.35): OOF={rmse(y_train, oof):.5f}, Valid={rmse(y_valid, val):.5f} ({time.time()-t0:.1f}s)", flush=True)

# Test nonlinear eigenvalue floor (keeps top eigenvalues untouched, lifts noisy tiny eigenvalues!)
print("\n=== 2. NONLINEAR EIGENVALUE FLOOR (em_shrink=0.02 + eig_alpha) ===", flush=True)
fold_s02 = []
for f in range(5):
    R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
    fold_s02.append((R_tr, *fit_em_cov_fast(R_tr, em_shrink=0.02, n_iter=15)))
mu_02, S_02, Yf_02 = fit_em_cov_fast(R_full, em_shrink=0.02, n_iter=15)
for ea in [0.15, 0.25, 0.35, 0.50, 0.70]:
    for cp in [1.0, 1.25]:
        oof = np.zeros(len(train))
        for f in range(5):
            R_tr, mu_k, S_k, _ = fold_s02[f]
            P_mat = predict_from_sigma(R_tr, mu_k, S_k, corr_power=cp, eig_alpha=ea)
            m = folds == f
            oof[m] = P_mat[tr_c[m], tr_d[m]]
        P_full = predict_from_sigma(R_full, mu_02, S_02, corr_power=cp, eig_alpha=ea)
        val = P_full[va_c, va_d]
        print(f"  EigFloor(sh=0.02, ea={ea:.2f}, cp={cp:.2f}): OOF={rmse(y_train, oof):.5f}, Valid={rmse(y_valid, val):.5f}", flush=True)

# =====================================================================
# 3. GAUSSIAN COPULA (QUANTILE-NORMAL) EM-MVN WITH EXACT GAUSS-HERMITE INTEGRAL!
# =====================================================================
print("\n=== 3. GAUSSIAN COPULA EM-MVN (NONLINEAR MARGINALS + GAUSS-HERMITE!) ===", flush=True)
gh_x, gh_w = np.polynomial.hermite.hermgauss(15)
gh_z = np.sqrt(2.0) * gh_x
gh_w = gh_w / np.sqrt(np.pi)

def copula_em_predict(R_obs, em_shrink=0.10, corr_power=1.35, n_iter=15):
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    # Per-drug empirical normal-score transform (rank -> Gaussian)
    Z_obs = np.full_like(R_obs, np.nan)
    sorted_vals = []
    sorted_z = []
    for d in range(P):
        obs = M[:, d]
        vals = R_obs[obs, d]
        n = len(vals)
        ranks = rankdata(vals)
        # Van der Waerden / Blom normal scores
        u = (ranks - 0.375) / (n + 0.25)
        z = norm.ppf(u)
        Z_obs[obs, d] = z
        order = np.argsort(z)
        sorted_z.append(z[order])
        sorted_vals.append(vals[order])

    mu, Sigma, _ = fit_em_cov_fast(Z_obs, em_shrink=em_shrink, n_iter=n_iter)
    # Clean correlation
    d_std = np.sqrt(np.maximum(np.diag(Sigma), 1e-8))
    C = Sigma / (d_std[:, None] * d_std[None, :])
    C = np.sign(C) * (np.abs(C) ** corr_power)
    np.fill_diagonal(C, 1.0)
    ev, ec = np.linalg.eigh(C)
    C = (ec * np.maximum(ev, 1e-4)) @ ec.T
    S = C * (d_std[:, None] * d_std[None, :])

    # Compute conditional mean AND conditional std in Z-space, then integrate g_d^{-1}(mu + std * z)
    P_hat = R_obs.copy()
    Z_mu = np.zeros((N, P))
    Z_sd = np.zeros((N, P))
    for i in range(N):
        O = np.where(M[i])[0]
        U = np.where(~M[i])[0]
        if len(U) == 0:
            continue
        S_oo = S[np.ix_(O, O)]
        S_uo = S[np.ix_(U, O)]
        cf = cho_factor(S_oo, lower=True, check_finite=False)
        Z_mu[i, U] = mu[U] + S_uo @ cho_solve(cf, Z_obs[i, O] - mu[O], check_finite=False)
        W = cho_solve(cf, S_uo.T, check_finite=False)
        c_var = np.maximum(np.diag(S)[U] - np.sum(S_uo * W.T, axis=1), 1e-4)
        Z_sd[i, U] = np.sqrt(c_var)

    # Invert per drug with linear extrapolation in tails + Gauss-Hermite quadrature
    for d in range(P):
        U_cells = np.where(~M[:, d])[0]
        if len(U_cells) == 0:
            continue
        sz = sorted_z[d]
        sv = sorted_vals[d]
        # Linear tail slopes estimated from outer 10%
        k_tail = max(5, len(sz) // 10)
        slope_lo = (sv[k_tail] - sv[0]) / max(sz[k_tail] - sz[0], 1e-3)
        slope_hi = (sv[-1] - sv[-1 - k_tail]) / max(sz[-1] - sz[-1 - k_tail], 1e-3)

        # Grid: (|U_cells|, n_gh)
        zq = Z_mu[U_cells, d][:, None] + Z_sd[U_cells, d][:, None] * gh_z[None, :]
        vq = np.interp(zq, sz, sv)
        # Extrapolate beyond min/max smoothly
        below = zq < sz[0]
        above = zq > sz[-1]
        if below.any():
            vq[below] = sv[0] + slope_lo * (zq[below] - sz[0])
        if above.any():
            vq[above] = sv[-1] + slope_hi * (zq[above] - sz[-1])
        P_hat[U_cells, d] = vq @ gh_w
    return P_hat

t0 = time.time()
oof_cop = np.zeros(len(train))
for f in range(5):
    R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
    P_mat = copula_em_predict(R_tr, em_shrink=0.10, corr_power=1.35, n_iter=15)
    m = folds == f
    oof_cop[m] = P_mat[tr_c[m], tr_d[m]]
P_cop_full = copula_em_predict(R_full, em_shrink=0.10, corr_power=1.35, n_iter=15)
val_cop = P_cop_full[va_c, va_d]
print(f"  Gaussian Copula EM: OOF={rmse(y_train, oof_cop):.5f}, Valid={rmse(y_valid, val_cop):.5f} ({time.time()-t0:.1f}s)", flush=True)

# =====================================================================
# 4. PER-DRUG ADAPTIVE REGULARIZED RIDGE / ELASTICNET ON EM-COMPLETED MATRIX + OMICS!
# =====================================================================
print("\n=== 4. PER-DRUG ADAPTIVE RIDGECV (HETEROSCEDASTIC PER-DRUG ALPHA!) ===", flush=True)
expr_cols = [c for c in kcells.columns if c.startswith("expr_")]
cnv_cols = [c for c in kcells.columns if c.startswith("cnv_")]
mut_cols = [c for c in kcells.columns if c.startswith("mut_")]
def norm_block(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    return Xc / (np.sqrt(np.mean(np.sum(Xc**2, axis=1))) + 1e-8)
X_om = np.hstack([
    norm_block(kcells[expr_cols].values.astype(np.float64)),
    0.45 * norm_block(kcells[cnv_cols].values.astype(np.float64)),
    0.45 * norm_block(kcells[mut_cols].values.astype(np.float64)),
    0.50 * pd.get_dummies(kcells["tissue_id"], dtype=np.float64).values,
])

def per_drug_ridgecv(R_obs, Y_filled, X_extra=None, x_scale=1.0):
    """
    For each drug d: fit RidgeCV (exact LOO-CV alpha per drug!) predicting R_obs[:, d]
    from Y_filled[:, !=d] (and optionally X_extra)!
    Note: strictly leak-free because Y_filled was computed ONLY from R_obs!
    Wait: CAREFUL! For observed cells of drug d, Y_filled[i, j] for j != d used R_obs[i, d]
    during EM imputation if j was missing for cell i!!
    To prevent ANY subtle self-leak when predicting d from Y_filled, let's check BOTH:
    (a) pure zero-centered / raw observed features, and
    (b) exact leave-drug-d-out / raw masked features vs EM-filled!
    """
    N, P = R_obs.shape
    M = ~np.isnan(R_obs)
    alphas = np.logspace(0.5, 3.5, 20)
    P_hat = R_obs.copy()
    # Subtract cell mean computed from OTHER drugs (approximate) or use Y_filled
    for d in range(P):
        obs = M[:, d]
        mis = ~obs
        if not mis.any():
            continue
        other = np.arange(P) != d
        Xd = Y_filled[:, other]
        if X_extra is not None:
            Xd = np.hstack([Xd, X_extra * x_scale])
        rc = RidgeCV(alphas=alphas)
        rc.fit(Xd[obs], R_obs[obs, d])
        P_hat[mis, d] = rc.predict(Xd[mis])
    return P_hat

t0 = time.time()
oof_rc = np.zeros(len(train))
oof_rc_om = np.zeros(len(train))
fold_em10 = []
for f in range(5):
    R_tr = build_matrix(train[folds != f], N_CELLS, N_DRUGS)
    mu_k, S_k, Yf_k = fit_em_cov_fast(R_tr, em_shrink=0.10, n_iter=15)
    P1 = per_drug_ridgecv(R_tr, Yf_k, X_extra=None)
    P2 = per_drug_ridgecv(R_tr, Yf_k, X_extra=X_om, x_scale=1.5)
    m = folds == f
    oof_rc[m] = P1[tr_c[m], tr_d[m]]
    oof_rc_om[m] = P2[tr_c[m], tr_d[m]]
mu_f10, S_f10, Yf_f10 = fit_em_cov_fast(R_full, em_shrink=0.10, n_iter=15)
P1_f = per_drug_ridgecv(R_full, Yf_f10, X_extra=None)
P2_f = per_drug_ridgecv(R_full, Yf_f10, X_extra=X_om, x_scale=1.5)
print(f"  PerDrug-RidgeCV (drugs only):     OOF={rmse(y_train, oof_rc):.5f}, Valid={rmse(y_valid, P1_f[va_c, va_d]):.5f}", flush=True)
print(f"  PerDrug-RidgeCV (drugs + omics):  OOF={rmse(y_train, oof_rc_om):.5f}, Valid={rmse(y_valid, P2_f[va_c, va_d]):.5f} ({time.time()-t0:.1f}s)", flush=True)

# =====================================================================
# 5. DENSITY SCALING CURVE CHECK (inside train.csv only!)
# =====================================================================
print("\n=== 5. OBSERVATION DENSITY SCALING CURVE (EM-MVN) ===", flush=True)
# Compare 3-fold (43.3% density), 5-fold (52.0% density), 10-fold (58.5% density), and Valid (65.0% density)!
for kfold in [3, 5, 10]:
    kf = get_known_cell_folds(train, n_splits=kfold, seed=42)
    oof_k = np.zeros(len(train))
    for f in range(kfold):
        R_tr = build_matrix(train[kf != f], N_CELLS, N_DRUGS)
        mu_k, S_k, _ = fit_em_cov_fast(R_tr, em_shrink=0.10, n_iter=15)
        P_mat = predict_from_sigma(R_tr, mu_k, S_k, corr_power=1.35)
        m = kf == f
        oof_k[m] = P_mat[tr_c[m], tr_d[m]]
    obs_per_cell = len(train) * (1 - 1/kfold) / N_CELLS
    print(f"  {kfold:2d}-fold CV (~{obs_per_cell:5.1f} drugs/cell, {100*0.65*(1-1/kfold):4.1f}% of measured): OOF RMSE = {rmse(y_train, oof_k):.5f}", flush=True)
P_f10 = predict_from_sigma(R_full, mu_f10, S_f10, corr_power=1.35)
print(f"  Valid.csv  (~{len(train)/N_CELLS:5.1f} drugs/cell, 65.0% of measured): Val RMSE = {rmse(y_valid, P_f10[va_c, va_d]):.5f}", flush=True)
