import os
import sys
import time
import math
import warnings
warnings.filterwarnings("ignore")

PROJECT_DIR = r"C:\Users\17507\.gemini\antigravity\scratch\cs3308-drug-response"
sys.path.insert(0, PROJECT_DIR)

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse, save_preds

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE, flush=True)

data = load_data()
train = data["train"]
valid = data["valid"]
kcells = data["kcells"]
drugs = data["drugs"]

N_CELLS = len(data["known_cell_ids"])
N_DRUGS = len(data["drug_ids"])
y_train = train["target"].values.astype(np.float32)
y_valid = valid["target"].values.astype(np.float32)
tr_c, tr_d = train["kc_idx"].values, train["d_idx"].values
va_c, va_d = valid["kc_idx"].values, valid["d_idx"].values
folds = get_known_cell_folds(train, n_splits=5, seed=42)
R_full = build_matrix(train, N_CELLS, N_DRUGS)

# Static omics & fingerprint similarities
expr_cols = [c for c in kcells.columns if c.startswith("expr_")]
cnv_cols = [c for c in kcells.columns if c.startswith("cnv_")]
mut_cols = [c for c in kcells.columns if c.startswith("mut_")]

def norm_block(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    return Xc / (np.sqrt(np.mean(np.sum(Xc**2, axis=1))) + 1e-8)

X_expr = norm_block(kcells[expr_cols].values.astype(np.float64))
X_cnv = norm_block(kcells[cnv_cols].values.astype(np.float64))
X_mut = norm_block(kcells[mut_cols].values.astype(np.float64))
tissue_codes = pd.Categorical(kcells["tissue_id"]).codes.astype(np.int32)
X_tis_oh = pd.get_dummies(kcells["tissue_id"], dtype=np.float64).values
X_om_ridge = np.hstack([X_expr, 0.45 * X_cnv, 0.45 * X_mut, 0.50 * X_tis_oh])

def rbf_sim(X, scale=1.0):
    d2 = cdist(X, X, metric="sqeuclidean")
    S = np.exp(-d2 / (np.median(d2) * scale + 1e-8))
    np.fill_diagonal(S, -1.0)
    return S

SIM_EXPR = rbf_sim(X_expr, 1.0)
SIM_MUTCNV = rbf_sim(np.hstack([X_cnv, X_mut]), 1.0)
SAME_TIS = (tissue_codes[:, None] == tissue_codes[None, :]).astype(np.float64)
np.fill_diagonal(SAME_TIS, 0.0)

fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
FP = drugs[fp_cols].values.astype(np.float64)
dot_fp = FP @ FP.T
n_fp = FP.sum(axis=1)
SIM_TAN = dot_fp / np.maximum(n_fp[:, None] + n_fp[None, :] - dot_fp, 1e-8)
np.fill_diagonal(SIM_TAN, -1.0)
FP_DENS = FP.mean(axis=1)

K_DRUG = 32
K_CELL = 32


def shrunk_corr(Mat, m_shrink=20.0):
    Mm = ~np.isnan(Mat)
    mu = np.nan_to_num(np.nanmean(Mat, axis=0), nan=0.0)
    Yc = np.where(Mm, Mat - mu, 0.0)
    cnt = Mm.T.astype(np.float64) @ Mm.astype(np.float64)
    cov = Yc.T @ Yc
    var_i = (Yc ** 2).T @ Mm.astype(np.float64)
    corr = cov / np.sqrt(np.maximum(var_i * var_i.T, 1e-8))
    corr = corr * (cnt / (cnt + m_shrink))
    np.fill_diagonal(corr, -2.0)
    return np.nan_to_num(corr, nan=0.0), cnt


def extract_neighbor_tensors(R_ctx, c_arr, d_arr):
    """
    Extracts strictly out-of-context Top-K drug neighbor tokens (n, K_DRUG, 10),
    Top-K cell neighbor tokens (n, K_CELL, 10), and global context (n, 14)
    for pairs (c_arr, d_arr) using ONLY R_ctx (pairs must NOT be in R_ctx!).
    """
    N, P = R_ctx.shape
    M = ~np.isnan(R_ctx)
    Y0 = np.where(M, R_ctx, 0.0)
    n_rows = len(c_arr)

    c_cnt = np.maximum(M.sum(axis=1).astype(np.float64), 1.0)
    c_mean = Y0.sum(axis=1) / c_cnt
    c_std = np.sqrt(np.maximum((Y0 ** 2).sum(axis=1) / c_cnt - c_mean ** 2, 1e-5))
    c_fneg = ((R_ctx < -1.5) & M).sum(axis=1) / c_cnt
    c_fpos = ((R_ctx > 1.5) & M).sum(axis=1) / c_cnt

    d_cnt = np.maximum(M.sum(axis=0).astype(np.float64), 1.0)
    d_skew = pd.DataFrame(R_ctx).skew(axis=0).fillna(0.0).values
    d_kurt = pd.DataFrame(R_ctx).kurt(axis=0).fillna(0.0).values

    R_res = R_ctx - c_mean[:, None]
    CORR_RAW, CNT_D = shrunk_corr(R_ctx, m_shrink=18.0)
    CORR_RES, _ = shrunk_corr(R_res, m_shrink=18.0)
    CORR_CELL, _ = shrunk_corr(R_res.T, m_shrink=22.0)
    CORR_CRAW, _ = shrunk_corr(R_ctx.T, m_shrink=22.0)

    # Combined ranking scores for selecting top-K diverse neighbors!
    D_SCORE = 0.55 * CORR_RAW + 0.45 * CORR_RES + 0.08 * np.maximum(SIM_TAN, 0.0)
    np.fill_diagonal(D_SCORE, -9.0)
    C_SCORE = 0.45 * CORR_CELL + 0.25 * CORR_CRAW + 0.25 * SIM_EXPR + 0.05 * SIM_MUTCNV + 0.06 * SAME_TIS
    np.fill_diagonal(C_SCORE, -9.0)

    ord_d = np.argsort(D_SCORE, axis=1)[:, ::-1]
    ord_c = np.argsort(C_SCORE, axis=1)[:, ::-1]

    # Fast Omics LOO Ridge prior
    Xb = np.hstack([X_om_ridge, np.ones((N, 1))])
    reg = np.eye(Xb.shape[1]) * 8.0
    reg[-1, -1] = 1e-6
    P_om = np.zeros((N, P), dtype=np.float64)
    for d in range(P):
        obs = M[:, d]
        Xo = Xb[obs]
        yo = R_ctx[obs, d]
        A_inv = np.linalg.inv(Xo.T @ Xo + reg)
        P_om[:, d] = Xb @ (A_inv @ (Xo.T @ yo))

    # Per-drug noise proxy (1 - max_corr^2)
    max_dr = np.maximum(CORR_RAW.max(axis=1), 0.0)
    d_noise = np.sqrt(np.maximum(1.0 - max_dr ** 2, 0.05))

    # Allocate output tensors
    D_tok = np.zeros((n_rows, K_DRUG, 10), dtype=np.float32)
    C_tok = np.zeros((n_rows, K_CELL, 10), dtype=np.float32)
    G_vec = np.zeros((n_rows, 14), dtype=np.float32)

    # Global features
    G_vec[:, 0] = c_mean[c_arr]
    G_vec[:, 1] = c_std[c_arr]
    G_vec[:, 2] = c_cnt[c_arr] / float(P)
    G_vec[:, 3] = d_cnt[d_arr] / float(N)
    G_vec[:, 4] = d_skew[d_arr]
    G_vec[:, 5] = np.clip(d_kurt[d_arr], -3.0, 10.0) / 3.0
    G_vec[:, 6] = P_om[c_arr, d_arr]
    G_vec[:, 7] = FP_DENS[d_arr]
    G_vec[:, 8] = c_fneg[c_arr]
    G_vec[:, 9] = c_fpos[c_arr]
    G_vec[:, 10] = max_dr[d_arr]

    order_by_d = np.argsort(d_arr)
    d_sorted = d_arr[order_by_d]
    split_pts = np.searchsorted(d_sorted, np.arange(P + 1))

    rank_pos_d = np.linspace(0.0, 1.0, K_DRUG, dtype=np.float32)
    rank_pos_c = np.linspace(0.0, 1.0, K_CELL, dtype=np.float32)

    for d in range(P):
        i0, i1 = split_pts[d], split_pts[d + 1]
        if i0 == i1:
            continue
        ridx = order_by_d[i0:i1]
        cs = c_arr[ridx]
        nd = len(cs)

        # Same tissue mean for drug d
        obs_c_d = M[:, d]
        y_col = np.where(obs_c_d, Y0[:, d], 0.0)
        yres_col = np.where(obs_c_d, R_res[:, d], 0.0)
        tis_m = (SAME_TIS[cs] > 0.5) & obs_c_d[None, :]
        t_cnt = tis_m.sum(axis=1)
        G_vec[ridx, 11] = np.where(t_cnt > 0, (tis_m * y_col[None, :]).sum(axis=1) / np.maximum(t_cnt, 1.0), 0.0)
        G_vec[ridx, 12] = np.minimum(t_cnt / 20.0, 1.0)

        # --- Top-K_DRUG observed sibling drugs for each cell in cs ---
        od = ord_d[d]  # (P,)
        mc_sub = M[cs].copy()
        mc_sub[:, d] = False
        m_ord = mc_sub[:, od]  # (nd, P)
        G_vec[ridx, 13] = m_ord[:, 0].astype(np.float32)  # is global top-1 sibling observed?

        # Pick indices of first K_DRUG True values per row cleanly!
        # Vectorized trick: score = m_ord * (P - arange(P)) -> argpartition/argsort top K_DRUG!
        pos_w = np.arange(P, 0, -1, dtype=np.int32)[None, :]
        key_d = m_ord.astype(np.int32) * pos_w
        top_pos = np.argpartition(key_d, -K_DRUG, axis=1)[:, -K_DRUG:]
        # Sort the K_DRUG selected positions ascending
        top_pos = np.sort(top_pos, axis=1)  # (nd, K_DRUG)
        sel_drugs = od[top_pos]  # (nd, K_DRUG)
        valid_mask = np.take_along_axis(m_ord, top_pos, axis=1).astype(np.float32)  # (nd, K_DRUG)

        yv = Y0[cs[:, None], sel_drugs] * valid_mask
        cm_b = c_mean[cs][:, None]
        yr = (yv - cm_b) * valid_mask
        yneg = np.log1p(np.exp(np.clip(-yv - 1.0, -20, 20))) * valid_mask
        ypos = np.log1p(np.exp(np.clip(yv - 1.0, -20, 20))) * valid_mask

        D_tok[ridx, :, 0] = yv
        D_tok[ridx, :, 1] = yr
        D_tok[ridx, :, 2] = yneg
        D_tok[ridx, :, 3] = ypos
        D_tok[ridx, :, 4] = CORR_RAW[d, sel_drugs] * valid_mask
        D_tok[ridx, :, 5] = CORR_RES[d, sel_drugs] * valid_mask
        D_tok[ridx, :, 6] = np.maximum(SIM_TAN[d, sel_drugs], 0.0) * valid_mask
        D_tok[ridx, :, 7] = (CNT_D[d, sel_drugs] / float(N)) * valid_mask
        D_tok[ridx, :, 8] = d_noise[sel_drugs] * valid_mask
        D_tok[ridx, :, 9] = valid_mask * (1.0 - rank_pos_d[None, :])

        # --- Top-K_CELL observed similar cells for drug d ---
        oc = ord_c[cs]  # (nd, N)
        mc_col = obs_c_d[oc] & (oc != cs[:, None])  # (nd, N)
        pos_wc = np.arange(N, 0, -1, dtype=np.int32)[None, :]
        key_c = mc_col.astype(np.int32) * pos_wc
        top_pos_c = np.argpartition(key_c, -K_CELL, axis=1)[:, -K_CELL:]
        top_pos_c = np.sort(top_pos_c, axis=1)
        sel_cells = np.take_along_axis(oc, top_pos_c, axis=1)  # (nd, K_CELL)
        vm_c = np.take_along_axis(mc_col, top_pos_c, axis=1).astype(np.float32)

        cv = y_col[sel_cells] * vm_c
        cr = yres_col[sel_cells] * vm_c
        cneg = np.log1p(np.exp(np.clip(-cv - 1.0, -20, 20))) * vm_c
        cpos = np.log1p(np.exp(np.clip(cv - 1.0, -20, 20))) * vm_c

        C_tok[ridx, :, 0] = cv
        C_tok[ridx, :, 1] = cr
        C_tok[ridx, :, 2] = cneg
        C_tok[ridx, :, 3] = cpos
        C_tok[ridx, :, 4] = CORR_CELL[cs[:, None], sel_cells] * vm_c
        C_tok[ridx, :, 5] = CORR_CRAW[cs[:, None], sel_cells] * vm_c
        C_tok[ridx, :, 6] = SIM_EXPR[cs[:, None], sel_cells] * vm_c
        C_tok[ridx, :, 7] = SIM_MUTCNV[cs[:, None], sel_cells] * vm_c
        C_tok[ridx, :, 8] = SAME_TIS[cs[:, None], sel_cells] * vm_c
        C_tok[ridx, :, 9] = vm_c * (1.0 - rank_pos_c[None, :])

    return D_tok, C_tok, G_vec


def build_nested_train_tensors(df_tr, n_inner=5, seed=101):
    """
    100% ZERO-LEAKAGE nested inner-CV extraction for training rows!
    Every training row's neighbor tensors are computed strictly from the OTHER 4 inner folds!
    """
    inner_f = get_known_cell_folds(df_tr, n_splits=n_inner, seed=seed)
    n = len(df_tr)
    D_all = np.zeros((n, K_DRUG, 10), dtype=np.float32)
    C_all = np.zeros((n, K_CELL, 10), dtype=np.float32)
    G_all = np.zeros((n, 14), dtype=np.float32)
    c_all = df_tr["kc_idx"].values
    d_all = df_tr["d_idx"].values
    for k in range(n_inner):
        R_in = build_matrix(df_tr[inner_f != k], N_CELLS, N_DRUGS)
        m = inner_f == k
        Dk, Ck, Gk = extract_neighbor_tensors(R_in, c_all[m], d_all[m])
        D_all[m], C_all[m], G_all[m] = Dk, Ck, Gk
    return D_all, C_all, G_all


# =====================================================================
# COMPACT ZERO-OVERFIT DUAL-NEIGHBOR SET TRANSFORMER (~60K SHARED PARAMS!)
# =====================================================================
class SetAttnEncoder(nn.Module):
    def __init__(self, in_dim=10, d_model=64, n_heads=4, dropout=0.20):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        # 2-layer Pre-LN Transformer Encoder over the K=32 neighbor set (sees neighbor agreement & redundancy!)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        # Multi-head attention pooling + direct weighted scalar readout!
        self.pool_logits = nn.Linear(d_model, 4)
        self.val_weights = nn.Linear(d_model, 2)  # predicts direct attention weights for [y, y_res]!

    def forward(self, x):
        # x: (B, K, 10)
        h = self.in_proj(x)
        h = self.encoder(h)  # (B, K, D)
        # Softmax pooling over K neighbors
        w_pool = F.softmax(self.pool_logits(h), dim=1)  # (B, K, 4)
        # Weighted vector pool: (B, 4, D) -> mean or concat -> use weighted sum per head
        # Simple & compact: (B, D) per pool head averaged with learned gate, or 2 heads concat
        p0 = torch.einsum("bk,bkd->bd", w_pool[:, :, 0], h)
        p1 = torch.einsum("bk,bkd->bd", w_pool[:, :, 1], h)
        # Direct scalar value pooling (preserves exact scale & sign of neighbor responses!)
        vw = F.softmax(self.val_weights(h), dim=1)  # (B, K, 2)
        s_y = (vw[:, :, 0] * x[:, :, 0]).sum(dim=1, keepdim=True)
        s_r = (vw[:, :, 1] * x[:, :, 1]).sum(dim=1, keepdim=True)
        # Signed unconstrained linear residual over top neighbors
        s_lin = (self.val_weights(h)[:, :, 0] * x[:, :, 1]).mean(dim=1, keepdim=True)
        return torch.cat([p0, p1, s_y, s_r, s_lin], dim=1)  # (B, 2*D + 3)


class DualNeighborTransformer(nn.Module):
    def __init__(self, d_model=64, n_heads=4, dropout=0.25):
        super().__init__()
        self.drug_enc = SetAttnEncoder(10, d_model=d_model, n_heads=n_heads, dropout=dropout)
        self.cell_enc = SetAttnEncoder(10, d_model=d_model, n_heads=n_heads, dropout=dropout)
        g_dim = 14
        tot_dim = (2 * d_model + 3) * 2 + g_dim
        self.head = nn.Sequential(
            nn.Linear(tot_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
        )

    def forward(self, d_tok, c_tok, g_vec):
        hd = self.drug_enc(d_tok)
        hc = self.cell_enc(c_tok)
        out = self.head(torch.cat([hd, hc, g_vec], dim=1)).squeeze(1)
        # Residual skip from cell mean
        return g_vec[:, 0] + out


def train_dual_transformer(D_tr, C_tr, G_tr, y_tr, D_va=None, C_va=None, G_va=None, y_va=None,
                           epochs=45, batch_size=512, lr=1.5e-3, wd=2e-2, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = DualNeighborTransformer(d_model=64, n_heads=4, dropout=0.25).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

    Dt_tr = torch.tensor(D_tr, device=DEVICE)
    Ct_tr = torch.tensor(C_tr, device=DEVICE)
    Gt_tr = torch.tensor(G_tr, device=DEVICE)
    yt_tr = torch.tensor(y_tr, device=DEVICE)

    if y_va is not None:
        Dt_va = torch.tensor(D_va, device=DEVICE)
        Ct_va = torch.tensor(C_va, device=DEVICE)
        Gt_va = torch.tensor(G_va, device=DEVICE)

    n_tr = len(y_tr)
    best_rmse = 999.0
    best_ep = epochs
    best_state = None
    ema_state = None

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=DEVICE)
        for i0 in range(0, n_tr, batch_size):
            idx = perm[i0:i0 + batch_size]
            db, cb, gb, yb = Dt_tr[idx], Ct_tr[idx], Gt_tr[idx], yt_tr[idx]
            # Mild random neighbor token dropout (10%) for robustness!
            if np.random.rand() < 0.7:
                dm = (torch.rand((len(idx), K_DRUG, 1), device=DEVICE) > 0.10).float()
                cm = (torch.rand((len(idx), K_CELL, 1), device=DEVICE) > 0.10).float()
                db = db * dm
                cb = cb * cm
            pred = model(db, cb, gb)
            loss = F.mse_loss(pred, yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep >= epochs // 2:
            if ema_state is None:
                ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                for k, v in model.state_dict().items():
                    ema_state[k].mul_(0.85).add_(v.detach(), alpha=0.15)

        if y_va is not None and (ep % 3 == 0 or ep == epochs):
            model.eval()
            with torch.no_grad():
                ps = []
                for j0 in range(0, len(y_va), 2048):
                    ps.append(model(Dt_va[j0:j0+2048], Ct_va[j0:j0+2048], Gt_va[j0:j0+2048]).cpu().numpy())
                sc = rmse(y_va, np.concatenate(ps))
                if sc < best_rmse:
                    best_rmse = sc
                    best_ep = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    elif ema_state is not None:
        model.load_state_dict(ema_state)
    model.eval()
    return model, best_ep, best_rmse


@torch.no_grad()
def predict_dual(model, D_arr, C_arr, G_arr):
    Dt = torch.tensor(D_arr, device=DEVICE)
    Ct = torch.tensor(C_arr, device=DEVICE)
    Gt = torch.tensor(G_arr, device=DEVICE)
    ps = []
    for j0 in range(0, len(D_arr), 2048):
        ps.append(model(Dt[j0:j0+2048], Ct[j0:j0+2048], Gt[j0:j0+2048]).cpu().numpy())
    return np.concatenate(ps).astype(np.float64)


print("=== BUILDING 100% ZERO-LEAKAGE NESTED TOP-K NEIGHBOR TENSORS ===", flush=True)
t0 = time.time()
D_val, C_val, G_val = extract_neighbor_tensors(R_full, va_c, va_d)
print(f"Valid tensors built in {time.time()-t0:.1f}s: D={D_val.shape}, C={C_val.shape}, G={G_val.shape}", flush=True)

oof_tf = np.zeros(len(train), dtype=np.float64)
val_tf_5f = np.zeros(len(valid), dtype=np.float64)
best_eps = []

for f in range(5):
    tf0 = time.time()
    tr_m = folds != f
    va_m = folds == f
    R_tr = build_matrix(train[tr_m], N_CELLS, N_DRUGS)
    D_tr, C_tr, G_tr = build_nested_train_tensors(train[tr_m], n_inner=5, seed=100 + f)
    D_va, C_va, G_va = extract_neighbor_tensors(R_tr, tr_c[va_m], tr_d[va_m])
    model, bep, bsc = train_dual_transformer(
        D_tr, C_tr, G_tr, y_train[tr_m], D_va, C_va, G_va, y_train[va_m],
        epochs=45, batch_size=512, lr=1.5e-3, wd=2.5e-2, seed=42 + f
    )
    best_eps.append(bep)
    oof_tf[va_m] = predict_dual(model, D_va, C_va, G_va)
    val_tf_5f += predict_dual(model, D_val, C_val, G_val) / 5.0
    print(f"  DualNbrTransformer Fold {f}: best_ep={bep:2d}, RMSE={bsc:.5f} ({time.time()-tf0:.1f}s)", flush=True)

# Full-train retrain on nested 5-fold full train tensors (3 seeds!)
print("Building nested tensors for full train (64,928 rows)...", flush=True)
D_ftr, C_ftr, G_ftr = build_nested_train_tensors(train, n_inner=5, seed=999)
med_ep = int(np.median(best_eps))
val_tf_full = np.zeros(len(valid), dtype=np.float64)
for s in range(3):
    mf, _, _ = train_dual_transformer(
        D_ftr, C_ftr, G_ftr, y_train, epochs=med_ep, batch_size=512, lr=1.5e-3, wd=2.5e-2, seed=300 + s
    )
    val_tf_full += predict_dual(mf, D_val, C_val, G_val) / 3.0

val_tf_mix = 0.5 * val_tf_5f + 0.5 * val_tf_full
print(f"DualNbrTransformer: 5F OOF={rmse(y_train, oof_tf):.5f} | Val(5F)={rmse(y_valid, val_tf_5f):.5f} | Val(Full-3s, ep={med_ep})={rmse(y_valid, val_tf_full):.5f} | Val(Mix)={rmse(y_valid, val_tf_mix):.5f}", flush=True)
save_preds("m18_dual_nbr_transformer", oof_tf, val_tf_mix, {"oof": rmse(y_train, oof_tf), "valid": rmse(y_valid, val_tf_mix), "valid_5f": rmse(y_valid, val_tf_5f), "valid_full": rmse(y_valid, val_tf_full)})
