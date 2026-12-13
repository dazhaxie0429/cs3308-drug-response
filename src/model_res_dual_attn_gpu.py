import os
import sys
import time
import math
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse, save_preds

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE, flush=True)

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

X_tr_v4 = pd.read_pickle(os.path.join(CACHE_DIR, "X_tr_v4_clean.pkl"))
X_va_v4 = pd.read_pickle(os.path.join(CACHE_DIR, "X_va_v4_clean.pkl"))
C_tr = pd.read_pickle(os.path.join(CACHE_DIR, "copula_v4_tr.pkl"))
C_va = pd.read_pickle(os.path.join(CACHE_DIR, "copula_v4_va.pkl"))
I_tr = pd.read_pickle(os.path.join(CACHE_DIR, "irls_v4_tr.pkl"))
I_va = pd.read_pickle(os.path.join(CACHE_DIR, "irls_v4_va.pkl"))
T_tr = pd.read_pickle(os.path.join(CACHE_DIR, "tail_rank_v5_tr.pkl"))
T_va = pd.read_pickle(os.path.join(CACHE_DIR, "tail_rank_v5_va.pkl"))
base_tr = X_tr_v4["m_gp3"].values.astype(np.float64)
base_va = X_va_v4["m_gp3"].values.astype(np.float64)
C_tr["d_gp_cop4_s85"] = (base_tr - C_tr["cop4_mean_s085"].values).astype(np.float32)
C_va["d_gp_cop4_s85"] = (base_va - C_va["cop4_mean_s085"].values).astype(np.float32)
X_tr_v4 = pd.concat([X_tr_v4, C_tr, I_tr, T_tr], axis=1)
X_va_v4 = pd.concat([X_va_v4, C_va, I_va, T_va], axis=1)
res_tr = y_tr - base_tr

# Static similarities: cell omics + tissue + drug Tanimoto
expr_cols = [c for c in kcells.columns if c.startswith("expr_")]
cnv_cols = [c for c in kcells.columns if c.startswith("cnv_")]
mut_cols = [c for c in kcells.columns if c.startswith("mut_")]

def norm_block(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    return Xc / (np.sqrt(np.mean(np.sum(Xc**2, axis=1))) + 1e-8)

X_expr = norm_block(kcells[expr_cols].values.astype(np.float64))
X_cnv = norm_block(kcells[cnv_cols].values.astype(np.float64))
X_mut = norm_block(kcells[mut_cols].values.astype(np.float64))
tissue_codes = pd.Categorical(kcells["tissue_id"]).codes.astype(np.int64)
N_TIS = int(tissue_codes.max()) + 1
X_tis = pd.get_dummies(kcells["tissue_id"], dtype=np.float64).values

def rbf_k(X, scale=1.0):
    d2 = cdist(X, X, metric="sqeuclidean")
    return np.exp(-d2 / (np.median(d2) * scale + 1e-8))

def lap_k(X, scale=1.0):
    d1 = cdist(X, X, metric="cityblock")
    return np.exp(-d1 / (np.median(d1) * scale + 1e-8))

def lin_k(X):
    K = X @ X.T
    return K / (np.mean(np.diag(K)) + 1e-8)

K_cell_omics = (
    0.25 * lin_k(X_expr) + 0.30 * rbf_k(X_expr, 1.0) + 0.15 * lap_k(X_expr, 1.0)
    + 0.08 * rbf_k(X_cnv, 1.0) + 0.08 * rbf_k(X_mut, 1.0) + 0.14 * (X_tis @ X_tis.T)
)
K_cell_omics = 0.5 * (K_cell_omics + K_cell_omics.T)

fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
FP = drugs[fp_cols].values.astype(np.float64)
dot_fp = FP @ FP.T
n_fp = FP.sum(axis=1)
K_tan = dot_fp / np.maximum(n_fp[:, None] + n_fp[None, :] - dot_fp, 1e-8)

K_D = 32
K_C = 32
TENSOR_CACHE = os.path.join(CACHE_DIR, "v4_dual_nbr_tensors.npz")


def clean_cov_power(Sigma, cp=1.30):
    d_std = np.sqrt(np.maximum(np.diag(Sigma), 1e-8))
    C = Sigma / (d_std[:, None] * d_std[None, :])
    C = np.sign(C) * (np.abs(C) ** cp)
    np.fill_diagonal(C, 1.0)
    ev, ec = np.linalg.eigh(C)
    C = (ec * np.maximum(ev, 1e-4)) @ ec.T
    S = C * (d_std[:, None] * d_std[None, :])
    return 0.5 * (S + S.T), C


def build_fold_nbr_tensors(R_ctx, c_arr, d_arr, gp_vec):
    """Build strictly leak-free Top-32 Drug-Neighbor and Top-32 Cell-Neighbor tensors from R_ctx."""
    M = ~np.isnan(R_ctx)
    n_q = len(c_arr)

    # 1. Drug-side fast Student-t EM covariance + exact LOO residual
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
            if len(O) == 0: continue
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
    Sd_p, Corr_d = clean_cov_power(Sd, cp=1.35)

    # Exact LOO residuals for all observed entries in R_ctx!
    R_eloo = np.zeros((N, P), dtype=np.float64)
    for i in range(N):
        O = np.where(M[i])[0]
        if len(O) < 2: continue
        cf = cho_factor(Sd_p[np.ix_(O, O)], lower=True, check_finite=False)
        zo = cho_solve(cf, R_ctx[i, O] - mu_d[O], check_finite=False)
        S_inv = cho_solve(cf, np.eye(len(O)), check_finite=False)
        R_eloo[i, O] = zo / np.maximum(np.diag(S_inv), 1e-8)

    d_psi = np.nanmean(np.where(M, R_eloo ** 2, np.nan), axis=0)
    d_psi = np.nan_to_num(d_psi, nan=0.4)
    # Drug skewness in R_ctx
    d_skew = np.zeros(P, dtype=np.float64)
    for d in range(P):
        ys = R_ctx[M[:, d], d]
        if len(ys) > 5:
            z = (ys - ys.mean()) / (ys.std() + 1e-6)
            d_skew[d] = np.mean(z ** 3)
    c_mean = np.nan_to_num(np.nanmean(R_ctx, axis=1), nan=0.0)

    # 2. Cell-side covariance (491 x 491) blended with Omics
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
            if len(U) == 0: continue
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
    Sc_p, Corr_c = clean_cov_power(Sc, cp=1.25)

    # 3. Extract Top-K_D Drug Neighbors per row (grouped by cell i!)
    D_feat = np.zeros((n_q, K_D, 10), dtype=np.float32)
    D_id = np.zeros((n_q, K_D), dtype=np.int16)
    ord_c = np.argsort(c_arr)
    c_srt = c_arr[ord_c]
    c_sp = np.searchsorted(c_srt, np.arange(N + 1))

    for i in range(N):
        p0, p1 = c_sp[i], c_sp[i + 1]
        if p0 == p1: continue
        ridx = ord_c[p0:p1]
        ds_q = d_arr[ridx]
        O = np.where(M[i])[0]
        if len(O) == 0: continue
        cf = cho_factor(Sd_p[np.ix_(O, O)], lower=True, check_finite=False)
        S_qo = Sd_p[np.ix_(ds_q, O)]
        Wq = cho_solve(cf, S_qo.T, check_finite=False).T  # (nq, |O|)
        C_qo = Corr_d[np.ix_(ds_q, O)]
        T_qo = K_tan[np.ix_(ds_q, O)]
        yo = R_ctx[i, O]
        eo = R_eloo[i, O]
        score = np.abs(Wq) + 0.15 * np.abs(C_qo)
        k_use = min(K_D, len(O))
        top_loc = np.argsort(-score, axis=1)[:, :k_use]
        top_d = O[top_loc]
        w_sel = np.take_along_axis(Wq, top_loc, axis=1)
        c_sel = np.take_along_axis(C_qo, top_loc, axis=1)
        t_sel = np.take_along_axis(T_qo, top_loc, axis=1)
        y_sel = yo[top_loc]
        e_sel = eo[top_loc]
        gp_q = gp_vec[ridx][:, None]

        D_id[ridx, :k_use] = top_d
        D_feat[ridx, :k_use, 0] = y_sel
        D_feat[ridx, :k_use, 1] = y_sel - gp_q
        D_feat[ridx, :k_use, 2] = np.clip(e_sel, -4.0, 4.0)
        D_feat[ridx, :k_use, 3] = w_sel
        D_feat[ridx, :k_use, 4] = y_sel * w_sel
        D_feat[ridx, :k_use, 5] = c_sel
        D_feat[ridx, :k_use, 6] = t_sel
        D_feat[ridx, :k_use, 7] = d_psi[top_d]
        D_feat[ridx, :k_use, 8] = d_skew[top_d]
        D_feat[ridx, :k_use, 9] = (y_sel < -1.5).astype(np.float32)

    # 4. Extract Top-K_C Cell Neighbors per row (grouped by drug d!)
    C_feat = np.zeros((n_q, K_C, 9), dtype=np.float32)
    C_tid = np.zeros((n_q, K_C), dtype=np.int16)
    ord_d = np.argsort(d_arr)
    d_srt = d_arr[ord_d]
    d_sp = np.searchsorted(d_srt, np.arange(P + 1))

    for d in range(P):
        p0, p1 = d_sp[d], d_sp[d + 1]
        if p0 == p1: continue
        ridx = ord_d[p0:p1]
        cs_q = c_arr[ridx]
        O = np.where(Mz[d])[0]
        if len(O) == 0: continue
        cf = cho_factor(Sc_p[np.ix_(O, O)], lower=True, check_finite=False)
        S_qo = Sc_p[np.ix_(cs_q, O)]
        Wq = cho_solve(cf, S_qo.T, check_finite=False).T
        C_qo = Corr_c[np.ix_(cs_q, O)]
        Om_qo = K_cell_omics[np.ix_(cs_q, O)]
        yo = Z[d, O]
        eo = R_eloo[O, d]
        score = np.abs(Wq) + 0.15 * np.abs(C_qo) + 0.08 * Om_qo
        k_use = min(K_C, len(O))
        top_loc = np.argsort(-score, axis=1)[:, :k_use]
        top_c = O[top_loc]
        w_sel = np.take_along_axis(Wq, top_loc, axis=1)
        c_sel = np.take_along_axis(C_qo, top_loc, axis=1)
        om_sel = np.take_along_axis(Om_qo, top_loc, axis=1)
        y_sel = yo[top_loc]
        e_sel = eo[top_loc]
        gp_q = gp_vec[ridx][:, None]
        stis = (tissue_codes[top_c] == tissue_codes[cs_q][:, None]).astype(np.float32)

        C_tid[ridx, :k_use] = tissue_codes[top_c]
        C_feat[ridx, :k_use, 0] = y_sel
        C_feat[ridx, :k_use, 1] = y_sel - gp_q
        C_feat[ridx, :k_use, 2] = np.clip(e_sel, -4.0, 4.0)
        C_feat[ridx, :k_use, 3] = w_sel
        C_feat[ridx, :k_use, 4] = y_sel * w_sel
        C_feat[ridx, :k_use, 5] = c_sel
        C_feat[ridx, :k_use, 6] = om_sel
        C_feat[ridx, :k_use, 7] = stis
        C_feat[ridx, :k_use, 8] = c_mean[top_c]

    return D_feat, D_id, C_feat, C_tid


if os.path.exists(TENSOR_CACHE):
    print("Loading cached dual-neighbor tensors...", flush=True)
    zc = np.load(TENSOR_CACHE)
    Df_tr, Di_tr, Cf_tr, Ct_tr = zc["Df_tr"], zc["Di_tr"], zc["Cf_tr"], zc["Ct_tr"]
    Df_va, Di_va, Cf_va, Ct_va = zc["Df_va"], zc["Di_va"], zc["Cf_va"], zc["Ct_va"]
else:
    print("=== BUILDING 10-FOLD LEAK-FREE DUAL-NEIGHBOR TENSORS (TOP-32 DRUG + TOP-32 CELL) ===", flush=True)
    Df_tr = np.zeros((len(y_tr), K_D, 10), dtype=np.float32)
    Di_tr = np.zeros((len(y_tr), K_D), dtype=np.int16)
    Cf_tr = np.zeros((len(y_tr), K_C, 9), dtype=np.float32)
    Ct_tr = np.zeros((len(y_tr), K_C), dtype=np.int16)
    for f in range(10):
        tf0 = time.time()
        R_tr = build_matrix(train[folds_10 != f], N, P)
        m = folds_10 == f
        df, di, cf, ct = build_fold_nbr_tensors(R_tr, tr_c[m], tr_d[m], base_tr[m])
        Df_tr[m], Di_tr[m], Cf_tr[m], Ct_tr[m] = df, di, cf, ct
        print(f"  Fold {f} tensors built in {time.time()-tf0:.1f}s", flush=True)
    Df_va, Di_va, Cf_va, Ct_va = build_fold_nbr_tensors(R_full, va_c, va_d, base_va)
    np.savez(TENSOR_CACHE, Df_tr=Df_tr, Di_tr=Di_tr, Cf_tr=Cf_tr, Ct_tr=Ct_tr,
             Df_va=Df_va, Di_va=Di_va, Cf_va=Cf_va, Ct_va=Ct_va)
    print(f"Saved dual-neighbor tensors in {time.time()-t0_all:.1f}s!", flush=True)

# Clean Query Context Features (standardized strictly from train!)
cats = ["drug_id", "tissue_id"]
q_cols = [c for c in X_tr_v4.columns if c not in cats]
Q_tr = np.nan_to_num(X_tr_v4[q_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
Q_va = np.nan_to_num(X_va_v4[q_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
mu_q = Q_tr.mean(0, keepdims=True); sd_q = Q_tr.std(0, keepdims=True) + 1e-6
Q_tr = np.clip((Q_tr - mu_q) / sd_q, -8.0, 8.0)
Q_va = np.clip((Q_va - mu_q) / sd_q, -8.0, 8.0)

# Normalize neighbor tensors strictly from train stats
mu_df = Df_tr.mean(axis=(0, 1), keepdims=True); sd_df = Df_tr.std(axis=(0, 1), keepdims=True) + 1e-6
Df_tr_n = np.clip((Df_tr - mu_df) / sd_df, -8.0, 8.0)
Df_va_n = np.clip((Df_va - mu_df) / sd_df, -8.0, 8.0)

mu_cf = Cf_tr.mean(axis=(0, 1), keepdims=True); sd_cf = Cf_tr.std(axis=(0, 1), keepdims=True) + 1e-6
Cf_tr_n = np.clip((Cf_tr - mu_cf) / sd_cf, -8.0, 8.0)
Cf_va_n = np.clip((Cf_va - mu_cf) / sd_cf, -8.0, 8.0)

# Raw neighbor deltas (y_nbr - m_gp3) for direct learned value-attention residual jump!
D_delta_tr = np.clip(Df_tr[:, :, 1], -6.0, 6.0).astype(np.float32)
D_delta_va = np.clip(Df_va[:, :, 1], -6.0, 6.0).astype(np.float32)
C_delta_tr = np.clip(Cf_tr[:, :, 1], -6.0, 6.0).astype(np.float32)
C_delta_va = np.clip(Cf_va[:, :, 1], -6.0, 6.0).astype(np.float32)

# Spline basis
KNOTS = np.array([-2.5, -1.8, -1.2, -0.5, 0.5, 1.2, 2.0], dtype=np.float32)
def build_spline(v):
    fs = [np.ones_like(v), v]
    for k in KNOTS:
        fs.append(np.minimum(v - k, 0.0) if k < 0 else np.maximum(v - k, 0.0))
    return np.column_stack(fs).astype(np.float32)

SP_tr = build_spline(base_tr.astype(np.float32))
SP_va = build_spline(base_va.astype(np.float32))

# Move to GPU (total < 350MB, instant on RTX 5060!)
Qt_tr = torch.tensor(Q_tr, device=DEVICE); Qt_va = torch.tensor(Q_va, device=DEVICE)
Dft_tr = torch.tensor(Df_tr_n, device=DEVICE); Dft_va = torch.tensor(Df_va_n, device=DEVICE)
Dit_tr = torch.tensor(Di_tr.astype(np.int64), device=DEVICE); Dit_va = torch.tensor(Di_va.astype(np.int64), device=DEVICE)
Cft_tr = torch.tensor(Cf_tr_n, device=DEVICE); Cft_va = torch.tensor(Cf_va_n, device=DEVICE)
Ctt_tr = torch.tensor(Ct_tr.astype(np.int64), device=DEVICE); Ctt_va = torch.tensor(Ct_va.astype(np.int64), device=DEVICE)
Dd_tr = torch.tensor(D_delta_tr, device=DEVICE); Dd_va = torch.tensor(D_delta_va, device=DEVICE)
Cd_tr = torch.tensor(C_delta_tr, device=DEVICE); Cd_va = torch.tensor(C_delta_va, device=DEVICE)
Dq_tr = torch.tensor(X_tr_v4["drug_id"].values.astype(np.int64), device=DEVICE)
Dq_va = torch.tensor(X_va_v4["drug_id"].values.astype(np.int64), device=DEVICE)
Tq_tr = torch.tensor(X_tr_v4["tissue_id"].values.astype(np.int64), device=DEVICE)
Tq_va = torch.tensor(X_va_v4["tissue_id"].values.astype(np.int64), device=DEVICE)
Sp_tr = torch.tensor(SP_tr, device=DEVICE); Sp_va = torch.tensor(SP_va, device=DEVICE)
Yr_tr = torch.tensor(res_tr.astype(np.float32), device=DEVICE)


class PerDrugSplineHead(nn.Module):
    def __init__(self, n_drugs, n_sp):
        super().__init__()
        self.w_glob = nn.Parameter(torch.zeros(n_sp))
        self.w_drug = nn.Embedding(n_drugs, n_sp)
        nn.init.zeros_(self.w_drug.weight)

    def forward(self, d_idx, sp):
        return ((self.w_glob.unsqueeze(0) + self.w_drug(d_idx)) * sp).sum(dim=1)


class ResDualNbrCrossAttn(nn.Module):
    """Residual Dual-Neighbor Cross-Attention Transformer over Top-32 Drug + Top-32 Cell Tokens."""
    def __init__(self, n_q, n_sp, d_dim=64, n_heads=4, dropout=0.30):
        super().__init__()
        self.drug_emb = nn.Embedding(P, 16)
        self.tis_emb = nn.Embedding(N_TIS, 8)
        nn.init.normal_(self.drug_emb.weight, 0, 0.03)
        nn.init.normal_(self.tis_emb.weight, 0, 0.03)

        self.q_proj = nn.Sequential(
            nn.Linear(n_q + 24, d_dim * 2), nn.LayerNorm(d_dim * 2), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(d_dim * 2, d_dim), nn.LayerNorm(d_dim), nn.SiLU()
        )
        self.d_tok = nn.Sequential(nn.Linear(10 + 16, d_dim), nn.LayerNorm(d_dim), nn.SiLU())
        self.c_tok = nn.Sequential(nn.Linear(9 + 8, d_dim), nn.LayerNorm(d_dim), nn.SiLU())

        d_enc = nn.TransformerEncoderLayer(d_model=d_dim, nhead=n_heads, dim_feedforward=d_dim * 2,
                                           dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        c_enc = nn.TransformerEncoderLayer(d_model=d_dim, nhead=n_heads, dim_feedforward=d_dim * 2,
                                           dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.d_self = nn.TransformerEncoder(d_enc, num_layers=1)
        self.c_self = nn.TransformerEncoder(c_enc, num_layers=1)

        self.d_xattn = nn.MultiheadAttention(d_dim, n_heads, dropout=dropout, batch_first=True)
        self.c_xattn = nn.MultiheadAttention(d_dim, n_heads, dropout=dropout, batch_first=True)

        # Direct value-attention residual jump weights over the 32 drug & 32 cell deltas!
        self.d_val_gate = nn.Sequential(nn.Linear(d_dim * 2, 32), nn.SiLU(), nn.Linear(32, 1))
        self.c_val_gate = nn.Sequential(nn.Linear(d_dim * 2, 32), nn.SiLU(), nn.Linear(32, 1))
        self.d_scale = nn.Parameter(torch.tensor(0.0))
        self.c_scale = nn.Parameter(torch.tensor(0.0))

        self.fuse = nn.Sequential(
            nn.Linear(d_dim * 3, 192), nn.LayerNorm(192), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(192, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1)
        )
        nn.init.zeros_(self.fuse[-1].weight); nn.init.zeros_(self.fuse[-1].bias)
        self.spline = PerDrugSplineHead(P, n_sp)

    def forward(self, q, df, di, cf, ct, dd, cd, dq, tq, sp):
        q_in = torch.cat([q, self.drug_emb(dq), self.tis_emb(tq)], dim=1)
        hq = self.q_proj(q_in)  # (B, D)
        hq_seq = hq.unsqueeze(1)

        hd = self.d_self(self.d_tok(torch.cat([df, self.drug_emb(di)], dim=-1)))  # (B, 32, D)
        hc = self.c_self(self.c_tok(torch.cat([cf, self.tis_emb(ct)], dim=-1)))   # (B, 32, D)

        ad, _ = self.d_xattn(hq_seq, hd, hd, need_weights=False)
        ac, _ = self.c_xattn(hq_seq, hc, hc, need_weights=False)

        # Learned nonlinear neighbor reweighting residual jump!
        wd = F.softmax(self.d_val_gate(torch.cat([hd, hq_seq.expand_as(hd)], dim=-1)).squeeze(-1), dim=-1)
        wc = F.softmax(self.c_val_gate(torch.cat([hc, hq_seq.expand_as(hc)], dim=-1)).squeeze(-1), dim=-1)
        jump = self.d_scale * (wd * dd).sum(dim=1) + self.c_scale * (wc * cd).sum(dim=1)

        h_all = torch.cat([hq, ad.squeeze(1), ac.squeeze(1)], dim=1)
        return self.fuse(h_all).squeeze(1) + jump + self.spline(dq, sp)


class ResDualDeepSetsPool(nn.Module):
    """Lightweight Gated Multi-Head Attention-Pooling DeepSets over Top-32 Drug + Top-32 Cell Tokens."""
    def __init__(self, n_q, n_sp, d_dim=96, dropout=0.35):
        super().__init__()
        self.drug_emb = nn.Embedding(P, 16)
        self.tis_emb = nn.Embedding(N_TIS, 8)
        nn.init.normal_(self.drug_emb.weight, 0, 0.03)
        nn.init.normal_(self.tis_emb.weight, 0, 0.03)

        self.q_net = nn.Sequential(
            nn.Linear(n_q + 24, 192), nn.LayerNorm(192), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(192, d_dim), nn.LayerNorm(d_dim), nn.SiLU()
        )
        self.d_phi = nn.Sequential(nn.Linear(10 + 16 + d_dim, d_dim), nn.LayerNorm(d_dim), nn.SiLU(), nn.Dropout(dropout * 0.5))
        self.c_phi = nn.Sequential(nn.Linear(9 + 8 + d_dim, d_dim), nn.LayerNorm(d_dim), nn.SiLU(), nn.Dropout(dropout * 0.5))
        self.d_att = nn.Linear(d_dim, 4)  # 4 independent attention heads (e.g. mean, outlier, neg-tail, pos-tail)
        self.c_att = nn.Linear(d_dim, 4)
        self.d_vhead = nn.Linear(d_dim, 1)
        self.c_vhead = nn.Linear(d_dim, 1)

        self.out = nn.Sequential(
            nn.Linear(d_dim * 3 + 8, 192), nn.LayerNorm(192), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(192, 64), nn.LayerNorm(64), nn.SiLU(),
            nn.Linear(64, 1)
        )
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)
        self.spline = PerDrugSplineHead(P, n_sp)

    def forward(self, q, df, di, cf, ct, dd, cd, dq, tq, sp):
        hq = self.q_net(torch.cat([q, self.drug_emb(dq), self.tis_emb(tq)], dim=1))  # (B, D)
        hq_e = hq.unsqueeze(1).expand(-1, K_D, -1)
        hd = self.d_phi(torch.cat([df, self.drug_emb(di), hq_e], dim=-1))
        hc = self.c_phi(torch.cat([cf, self.tis_emb(ct), hq_e], dim=-1))

        wd = F.softmax(self.d_att(hd), dim=1)  # (B, 32, 4)
        wc = F.softmax(self.c_att(hc), dim=1)  # (B, 32, 4)
        pd_pool = (wd.mean(dim=-1, keepdim=True) * hd).sum(dim=1)
        pc_pool = (wc.mean(dim=-1, keepdim=True) * hc).sum(dim=1)
        # 4-head weighted neighbor deltas!
        d_jumps = (wd * dd.unsqueeze(-1)).sum(dim=1)  # (B, 4)
        c_jumps = (wc * cd.unsqueeze(-1)).sum(dim=1)  # (B, 4)

        h = torch.cat([hq, pd_pool, pc_pool, d_jumps, c_jumps], dim=1)
        return self.out(h).squeeze(1) + self.spline(dq, sp)


def train_attn_model(name, model_fn, epochs=32, batch_size=512, lr=8e-4, wd=4e-2, n_seeds=2):
    t0 = time.time()
    oof = np.zeros(len(y_tr), dtype=np.float64)
    val_10f = np.zeros(len(y_va), dtype=np.float64)
    best_eps = []

    for f in range(10):
        tr_idx = torch.tensor(np.where(folds_10 != f)[0], device=DEVICE)
        va_idx = torch.tensor(np.where(folds_10 == f)[0], device=DEVICE)
        va_m = folds_10 == f
        n_tr = len(tr_idx)
        f_oof = np.zeros(va_m.sum(), dtype=np.float64)
        f_val = np.zeros(len(y_va), dtype=np.float64)

        for s in range(n_seeds):
            torch.manual_seed(77 + f * 23 + s * 131)
            np.random.seed(77 + f * 23 + s * 131)
            model = model_fn().to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
            best_sc, best_ep, best_pva, best_st = 999.0, epochs, None, None
            no_imp = 0

            for ep in range(1, epochs + 1):
                model.train()
                perm = tr_idx[torch.randperm(n_tr, device=DEVICE)]
                for i0 in range(0, n_tr, batch_size):
                    idx = perm[i0:i0 + batch_size]
                    qn = Qt_tr[idx] + torch.randn_like(Qt_tr[idx]) * 0.06
                    dfn = Dft_tr[idx] + torch.randn_like(Dft_tr[idx]) * 0.05
                    cfn = Cft_tr[idx] + torch.randn_like(Cft_tr[idx]) * 0.05
                    pred = model(qn, dfn, Dit_tr[idx], cfn, Ctt_tr[idx], Dd_tr[idx], Cd_tr[idx], Dq_tr[idx], Tq_tr[idx], Sp_tr[idx])
                    loss = F.mse_loss(pred, Yr_tr[idx])
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= 4 and (ep % 2 == 0 or ep == epochs):
                    model.eval()
                    with torch.no_grad():
                        pva_list = []
                        for j0 in range(0, len(va_idx), 1024):
                            j = va_idx[j0:j0+1024]
                            pva_list.append(model(Qt_tr[j], Dft_tr[j], Dit_tr[j], Cft_tr[j], Ctt_tr[j], Dd_tr[j], Cd_tr[j], Dq_tr[j], Tq_tr[j], Sp_tr[j]).cpu().numpy())
                        pva = np.concatenate(pva_list)
                        sc = rmse(y_tr[va_m], base_tr[va_m] + pva)
                        if sc < best_sc - 1e-5:
                            best_sc, best_ep, best_pva = sc, ep, pva
                            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                            no_imp = 0
                        else:
                            no_imp += 1
                            if no_imp >= 4:
                                break

            best_eps.append(best_ep)
            f_oof += (base_tr[va_m] + best_pva) / n_seeds
            model.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
            model.eval()
            with torch.no_grad():
                pv = []
                for j0 in range(0, len(y_va), 1024):
                    pv.append(model(Qt_va[j0:j0+1024], Dft_va[j0:j0+1024], Dit_va[j0:j0+1024], Cft_va[j0:j0+1024], Ctt_va[j0:j0+1024], Dd_va[j0:j0+1024], Cd_va[j0:j0+1024], Dq_va[j0:j0+1024], Tq_va[j0:j0+1024], Sp_va[j0:j0+1024]).cpu().numpy())
                f_val += (base_va + np.concatenate(pv)) / n_seeds

        oof[va_m] = f_oof
        val_10f += f_val / 10.0

    print(f"  {name:24s} (ep~{int(np.median(best_eps)):2d}): 10F OOF={rmse(y_tr, oof):.5f} | Valid={rmse(y_va, val_10f):.5f} ({time.time()-t0:.1f}s)", flush=True)
    save_preds(name, oof, val_10f, {"oof": rmse(y_tr, oof), "valid": rmse(y_va, val_10f)})
    return oof, val_10f


print("\n=== TRAINING V4 RESIDUAL DUAL-NEIGHBOR SET-ATTENTION MODELS (RTX 5060) ===", flush=True)
n_q, n_sp = Q_tr.shape[1], SP_tr.shape[1]
train_attn_model("v5_gpu_res_dual_attn",  lambda: ResDualNbrCrossAttn(n_q, n_sp, d_dim=64, n_heads=4, dropout=0.36), epochs=22, batch_size=512, lr=5e-4, wd=6e-2, n_seeds=2)
train_attn_model("v5_gpu_res_deepsets",   lambda: ResDualDeepSetsPool(n_q, n_sp, d_dim=96, dropout=0.40), epochs=24, batch_size=512, lr=6e-4, wd=6e-2, n_seeds=2)
