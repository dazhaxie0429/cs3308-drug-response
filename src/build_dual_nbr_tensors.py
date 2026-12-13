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
from src.utils import load_data, get_known_cell_folds, build_matrix


def _norm_block(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    return Xc / (np.sqrt(np.mean(np.sum(Xc ** 2, axis=1))) + 1e-8)


def _rbf_k(X, scale=1.0):
    d2 = cdist(X, X, metric="sqeuclidean")
    return np.exp(-d2 / (np.median(d2) * scale + 1e-8))


def _lap_k(X, scale=1.0):
    d1 = cdist(X, X, metric="cityblock")
    return np.exp(-d1 / (np.median(d1) * scale + 1e-8))


def _lin_k(X):
    K = X @ X.T
    return K / (np.mean(np.diag(K)) + 1e-8)


def _clean_cov_power(Sigma, cp=1.30):
    d_std = np.sqrt(np.maximum(np.diag(Sigma), 1e-8))
    C = Sigma / (d_std[:, None] * d_std[None, :])
    C = np.sign(C) * (np.abs(C) ** cp)
    np.fill_diagonal(C, 1.0)
    ev, ec = np.linalg.eigh(C)
    C = (ec * np.maximum(ev, 1e-4)) @ ec.T
    S = C * (d_std[:, None] * d_std[None, :])
    return 0.5 * (S + S.T), C


def ensure_dual_nbr_tensors(cache_dir, data, base_tr, base_va, K_D=32, K_C=32):
    """Load cached Top-32 Drug + Top-32 Cell Schur neighbor tensors, or generate them (~50s) from data/."""
    os.makedirs(cache_dir, exist_ok=True)
    tensor_cache = os.path.join(cache_dir, "v4_dual_nbr_tensors.npz")
    if os.path.exists(tensor_cache):
        zc = np.load(tensor_cache)
        return zc["Df_tr"], zc["Di_tr"], zc["Cf_tr"], zc["Ct_tr"], zc["Df_va"], zc["Di_va"], zc["Cf_va"], zc["Ct_va"]

    t0_all = time.time()
    train, valid, kcells, drugs = data["train"], data["valid"], data["kcells"], data["drugs"]
    N, P = len(data["known_cell_ids"]), len(data["drug_ids"])
    tr_c, tr_d = train["kc_idx"].values, train["d_idx"].values
    va_c, va_d = valid["kc_idx"].values, valid["d_idx"].values
    folds_10 = get_known_cell_folds(train, n_splits=10, seed=42)
    R_full = build_matrix(train, N, P)

    expr_cols = [c for c in kcells.columns if c.startswith("expr_")]
    cnv_cols = [c for c in kcells.columns if c.startswith("cnv_")]
    mut_cols = [c for c in kcells.columns if c.startswith("mut_")]
    X_expr = _norm_block(kcells[expr_cols].values.astype(np.float64))
    X_cnv = _norm_block(kcells[cnv_cols].values.astype(np.float64))
    X_mut = _norm_block(kcells[mut_cols].values.astype(np.float64))
    tissue_codes = pd.Categorical(kcells["tissue_id"]).codes.astype(np.int64)
    X_tis = pd.get_dummies(kcells["tissue_id"], dtype=np.float64).values

    K_cell_omics = (
        0.25 * _lin_k(X_expr) + 0.30 * _rbf_k(X_expr, 1.0) + 0.15 * _lap_k(X_expr, 1.0)
        + 0.08 * _rbf_k(X_cnv, 1.0) + 0.08 * _rbf_k(X_mut, 1.0) + 0.14 * (X_tis @ X_tis.T)
    )
    K_cell_omics = 0.5 * (K_cell_omics + K_cell_omics.T)

    fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
    FP = drugs[fp_cols].values.astype(np.float64)
    dot_fp = FP @ FP.T
    n_fp = FP.sum(axis=1)
    K_tan = dot_fp / np.maximum(n_fp[:, None] + n_fp[None, :] - dot_fp, 1e-8)

    def build_fold_nbr_tensors(R_ctx, c_arr, d_arr, gp_vec):
        M = ~np.isnan(R_ctx)
        n_q = len(c_arr)

        mu_d = np.nan_to_num(np.nanmean(R_ctx, axis=0), nan=0.0)
        Yd0 = np.where(M, R_ctx - mu_d, 0.0)
        cnt_d = M.T.astype(np.float64) @ M.astype(np.float64)
        Sd = (Yd0.T @ Yd0) / np.maximum(cnt_d, 1.0)
        Sd = 0.5 * (Sd + Sd.T)
        ev, ec = np.linalg.eigh(Sd)
        Sd = (ec * np.maximum(ev, 1e-3)) @ ec.T
        Sd = 0.90 * Sd + 0.10 * np.diag(np.diag(Sd))
        for _ in range(8):
            Yt = np.where(M, R_ctx, 0.0)
            Ca = np.zeros((P, P))
            taus = np.ones(N)
            for i in range(N):
                O, U = np.where(M[i])[0], np.where(~M[i])[0]
                if len(O) == 0:
                    continue
                cf = cho_factor(Sd[np.ix_(O, O)], lower=True, check_finite=False)
                do = R_ctx[i, O] - mu_d[O]
                so = cho_solve(cf, do, check_finite=False)
                taus[i] = (35.0 + len(O)) / (35.0 + float(do @ so))
                if len(U) > 0:
                    Suo = Sd[np.ix_(U, O)]
                    W = cho_solve(cf, Suo.T, check_finite=False)
                    Yt[i, U] = mu_d[U] + Suo @ so
                    Ca[np.ix_(U, U)] += Sd[np.ix_(U, U)] - Suo @ W
            mu_d = (taus[:, None] * Yt).sum(axis=0) / taus.sum()
            Yc = Yt - mu_d
            Sn = 0.5 * (((taus[:, None] * Yc).T @ Yc + Ca) / N + (((taus[:, None] * Yc).T @ Yc + Ca) / N).T)
            Sd = 0.90 * Sn + 0.10 * np.diag(np.diag(Sn))
        Sd_p, Corr_d = _clean_cov_power(Sd, cp=1.35)

        R_eloo = np.zeros((N, P), dtype=np.float64)
        for i in range(N):
            O = np.where(M[i])[0]
            if len(O) < 2:
                continue
            cf = cho_factor(Sd_p[np.ix_(O, O)], lower=True, check_finite=False)
            zo = cho_solve(cf, R_ctx[i, O] - mu_d[O], check_finite=False)
            S_inv = cho_solve(cf, np.eye(len(O)), check_finite=False)
            R_eloo[i, O] = zo / np.maximum(np.diag(S_inv), 1e-8)

        d_psi = np.nan_to_num(np.nanmean(np.where(M, R_eloo ** 2, np.nan), axis=0), nan=0.4)
        d_skew = np.zeros(P, dtype=np.float64)
        for d in range(P):
            ys = R_ctx[M[:, d], d]
            if len(ys) > 5:
                z = (ys - ys.mean()) / (ys.std() + 1e-6)
                d_skew[d] = np.mean(z ** 3)
        c_mean = np.nan_to_num(np.nanmean(R_ctx, axis=1), nan=0.0)

        Z = R_ctx.T
        Mz = M.T
        mu_c = np.nan_to_num(np.nanmean(Z, axis=0), nan=0.0)
        Z0 = np.where(Mz, Z - mu_c, 0.0)
        cnt_c = Mz.T.astype(np.float64) @ Mz.astype(np.float64)
        Sc = (Z0.T @ Z0) / np.maximum(cnt_c, 1.0)
        Sc = 0.5 * (Sc + Sc.T)
        ev, ec = np.linalg.eigh(Sc)
        Sc = (ec * np.maximum(ev, 1e-3)) @ ec.T
        ds = np.sqrt(np.maximum(np.diag(Sc), 1e-6))
        Sc = 0.55 * Sc + 0.20 * np.diag(np.diag(Sc)) + 0.25 * (K_cell_omics * (ds[:, None] * ds[None, :]))
        for _ in range(3):
            Zt = np.where(Mz, Z, 0.0)
            Ca = np.zeros((N, N))
            for d in range(P):
                O, U = np.where(Mz[d])[0], np.where(~Mz[d])[0]
                if len(U) == 0:
                    continue
                cf = cho_factor(Sc[np.ix_(O, O)], lower=True, check_finite=False)
                Suo = Sc[np.ix_(U, O)]
                W = cho_solve(cf, Suo.T, check_finite=False)
                Zt[d, U] = mu_c[U] + W.T @ (Z[d, O] - mu_c[O])
                Ca[np.ix_(U, U)] += Sc[np.ix_(U, U)] - Suo @ W
            mu_c = Zt.mean(axis=0)
            Zc = Zt - mu_c
            Sn = 0.5 * (((Zc.T @ Zc + Ca) / P) + ((Zc.T @ Zc + Ca) / P).T)
            ds = np.sqrt(np.maximum(np.diag(Sn), 1e-6))
            Sc = 0.55 * Sn + 0.20 * np.diag(np.diag(Sn)) + 0.25 * (K_cell_omics * (ds[:, None] * ds[None, :]))
        Sc_p, Corr_c = _clean_cov_power(Sc, cp=1.25)

        D_feat = np.zeros((n_q, K_D, 10), dtype=np.float32)
        D_id = np.zeros((n_q, K_D), dtype=np.int16)
        ord_c = np.argsort(c_arr)
        c_sp = np.searchsorted(c_arr[ord_c], np.arange(N + 1))

        for i in range(N):
            p0, p1 = c_sp[i], c_sp[i + 1]
            if p0 == p1:
                continue
            ridx = ord_c[p0:p1]
            ds_q = d_arr[ridx]
            O = np.where(M[i])[0]
            if len(O) == 0:
                continue
            cf = cho_factor(Sd_p[np.ix_(O, O)], lower=True, check_finite=False)
            S_qo = Sd_p[np.ix_(ds_q, O)]
            Wq = cho_solve(cf, S_qo.T, check_finite=False).T
            C_qo = Corr_d[np.ix_(ds_q, O)]
            T_qo = K_tan[np.ix_(ds_q, O)]
            yo, eo = R_ctx[i, O], R_eloo[i, O]
            score = np.abs(Wq) + 0.15 * np.abs(C_qo)
            k_use = min(K_D, len(O))
            top_loc = np.argsort(-score, axis=1)[:, :k_use]
            top_d = O[top_loc]
            w_sel = np.take_along_axis(Wq, top_loc, axis=1)
            y_sel = yo[top_loc]
            gp_q = gp_vec[ridx][:, None]

            D_id[ridx, :k_use] = top_d
            D_feat[ridx, :k_use, 0] = y_sel
            D_feat[ridx, :k_use, 1] = y_sel - gp_q
            D_feat[ridx, :k_use, 2] = np.clip(eo[top_loc], -4.0, 4.0)
            D_feat[ridx, :k_use, 3] = w_sel
            D_feat[ridx, :k_use, 4] = y_sel * w_sel
            D_feat[ridx, :k_use, 5] = np.take_along_axis(C_qo, top_loc, axis=1)
            D_feat[ridx, :k_use, 6] = np.take_along_axis(T_qo, top_loc, axis=1)
            D_feat[ridx, :k_use, 7] = d_psi[top_d]
            D_feat[ridx, :k_use, 8] = d_skew[top_d]
            D_feat[ridx, :k_use, 9] = (y_sel < -1.5).astype(np.float32)

        C_feat = np.zeros((n_q, K_C, 9), dtype=np.float32)
        C_tid = np.zeros((n_q, K_C), dtype=np.int16)
        ord_d = np.argsort(d_arr)
        d_sp = np.searchsorted(d_arr[ord_d], np.arange(P + 1))

        for d in range(P):
            p0, p1 = d_sp[d], d_sp[d + 1]
            if p0 == p1:
                continue
            ridx = ord_d[p0:p1]
            cs_q = c_arr[ridx]
            O = np.where(Mz[d])[0]
            if len(O) == 0:
                continue
            cf = cho_factor(Sc_p[np.ix_(O, O)], lower=True, check_finite=False)
            S_qo = Sc_p[np.ix_(cs_q, O)]
            Wq = cho_solve(cf, S_qo.T, check_finite=False).T
            C_qo = Corr_c[np.ix_(cs_q, O)]
            Om_qo = K_cell_omics[np.ix_(cs_q, O)]
            yo, eo = Z[d, O], R_eloo[O, d]
            score = np.abs(Wq) + 0.15 * np.abs(C_qo) + 0.08 * Om_qo
            k_use = min(K_C, len(O))
            top_loc = np.argsort(-score, axis=1)[:, :k_use]
            top_c = O[top_loc]
            w_sel = np.take_along_axis(Wq, top_loc, axis=1)
            y_sel = yo[top_loc]
            gp_q = gp_vec[ridx][:, None]
            stis = (tissue_codes[top_c] == tissue_codes[cs_q][:, None]).astype(np.float32)

            C_tid[ridx, :k_use] = tissue_codes[top_c]
            C_feat[ridx, :k_use, 0] = y_sel
            C_feat[ridx, :k_use, 1] = y_sel - gp_q
            C_feat[ridx, :k_use, 2] = np.clip(eo[top_loc], -4.0, 4.0)
            C_feat[ridx, :k_use, 3] = w_sel
            C_feat[ridx, :k_use, 4] = y_sel * w_sel
            C_feat[ridx, :k_use, 5] = np.take_along_axis(C_qo, top_loc, axis=1)
            C_feat[ridx, :k_use, 6] = np.take_along_axis(Om_qo, top_loc, axis=1)
            C_feat[ridx, :k_use, 7] = stis
            C_feat[ridx, :k_use, 8] = c_mean[top_c]

        return D_feat, D_id, C_feat, C_tid

    print("=== AUTO-BUILDING 10-FOLD LEAK-FREE DUAL-NEIGHBOR TENSORS (TOP-32 DRUG + TOP-32 CELL) ===", flush=True)
    Df_tr = np.zeros((len(train), K_D, 10), dtype=np.float32)
    Di_tr = np.zeros((len(train), K_D), dtype=np.int16)
    Cf_tr = np.zeros((len(train), K_C, 9), dtype=np.float32)
    Ct_tr = np.zeros((len(train), K_C), dtype=np.int16)
    for f in range(10):
        tf0 = time.time()
        R_tr = build_matrix(train[folds_10 != f], N, P)
        m = folds_10 == f
        df, di, cf, ct = build_fold_nbr_tensors(R_tr, tr_c[m], tr_d[m], base_tr[m])
        Df_tr[m], Di_tr[m], Cf_tr[m], Ct_tr[m] = df, di, cf, ct
        print(f"  Fold {f} tensors built in {time.time() - tf0:.1f}s", flush=True)
    Df_va, Di_va, Cf_va, Ct_va = build_fold_nbr_tensors(R_full, va_c, va_d, base_va)
    np.savez(
        tensor_cache,
        Df_tr=Df_tr, Di_tr=Di_tr, Cf_tr=Cf_tr, Ct_tr=Ct_tr,
        Df_va=Df_va, Di_va=Di_va, Cf_va=Cf_va, Ct_va=Ct_va,
    )
    print(f"Saved {tensor_cache} in {time.time() - t0_all:.1f}s!", flush=True)
    return Df_tr, Di_tr, Cf_tr, Ct_tr, Df_va, Di_va, Cf_va, Ct_va


if __name__ == "__main__":
    data = load_data()
    X_tr = pd.read_pickle(os.path.join(CACHE_DIR, "X_tr_v5_20f.pkl"))
    X_va = pd.read_pickle(os.path.join(CACHE_DIR, "X_va_v5_20f.pkl"))
    ensure_dual_nbr_tensors(CACHE_DIR, data, X_tr["m_gp3"].values.astype(np.float64), X_va["m_gp3"].values.astype(np.float64))
