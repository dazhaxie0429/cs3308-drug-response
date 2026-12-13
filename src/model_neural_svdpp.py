import os
import time
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse, save_preds

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE, flush=True)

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

# Prepare Cell Omics & Drug FP tensors
expr_cols = [c for c in kcells.columns if c.startswith("expr_")]
cnv_cols = [c for c in kcells.columns if c.startswith("cnv_")]
mut_cols = [c for c in kcells.columns if c.startswith("mut_")]

def norm_block(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    return Xc / (np.sqrt(np.mean(np.sum(Xc**2, axis=1))) + 1e-8)

X_cell_np = np.hstack([
    norm_block(kcells[expr_cols].values.astype(np.float32)),
    0.5 * norm_block(kcells[cnv_cols].values.astype(np.float32)),
    0.5 * norm_block(kcells[mut_cols].values.astype(np.float32)),
    0.5 * pd.get_dummies(kcells["tissue_id"], dtype=np.float32).values,
]).astype(np.float32)
X_cell_t = torch.tensor(X_cell_np, device=DEVICE, dtype=torch.float32)

fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
FP_np = drugs[fp_cols].values.astype(np.float32)
FP_np = (FP_np - FP_np.mean(0)) / (FP_np.std(0) + 1e-6)
FP_t = torch.tensor(FP_np, device=DEVICE, dtype=torch.float32)


def compute_init_corr(R_obs):
    M = ~np.isnan(R_obs)
    mu = np.nan_to_num(np.nanmean(R_obs, axis=0), nan=0.0)
    Y0 = np.where(M, R_obs - mu, 0.0)
    cnt = M.T.astype(np.float64) @ M.astype(np.float64)
    cov = (Y0.T @ Y0) / np.maximum(cnt, 1.0)
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-6))
    corr = cov / (sd[:, None] * sd[None, :])
    np.fill_diagonal(corr, 0.0)
    return np.nan_to_num(corr, nan=0.0).astype(np.float32)


# =====================================================================
# MODEL A: KOREN INTEGRATED NEURAL SVD++ + ASYMMETRIC NEIGHBORHOOD + OMICS
# =====================================================================
class KorenNeuralSVDpp(nn.Module):
    def __init__(self, n_cells, n_drugs, n_omics, n_fp, init_corr, k_lat=48, dropout=0.30):
        super().__init__()
        self.n_cells = n_cells
        self.n_drugs = n_drugs

        # Biases
        self.mu = nn.Parameter(torch.zeros(1))
        self.bc = nn.Embedding(n_cells, 1)
        self.bd = nn.Embedding(n_drugs, 1)
        nn.init.zeros_(self.bc.weight)
        nn.init.zeros_(self.bd.weight)

        # Latent factors (cell explicit + drug explicit + SVD++ implicit signed & asymmetric sensitivity factors)
        self.P = nn.Embedding(n_cells, k_lat)
        self.Q = nn.Embedding(n_drugs, k_lat)
        self.A_imp = nn.Parameter(torch.randn(n_drugs, k_lat) * 0.02)   # mask presence
        self.G_val = nn.Parameter(torch.randn(n_drugs, k_lat) * 0.03)   # linear signed response
        self.G_neg = nn.Parameter(torch.randn(n_drugs, k_lat) * 0.02)   # asymmetric extreme sensitivity hinge!
        self.G_pos = nn.Parameter(torch.randn(n_drugs, k_lat) * 0.02)   # asymmetric resistance hinge!
        nn.init.normal_(self.P.weight, 0, 0.03)
        nn.init.normal_(self.Q.weight, 0, 0.03)

        # Omics & Fingerprint encoders into latent space + direct omics residual
        self.cell_om_enc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(n_omics, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(96, k_lat),
        )
        self.drug_fp_enc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(n_fp, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, k_lat),
        )

        # Full-rank direct drug-drug neighborhood weights (linear + asymmetric negative tail!)
        # Initialized gently from empirical drug correlation!
        W_init = torch.tensor(init_corr, dtype=torch.float32) * 0.03
        self.W_lin = nn.Parameter(W_init.clone())
        self.W_neg = nn.Parameter(torch.zeros(n_drugs, n_drugs))
        # Normalized attention-like neighborhood weights (log-scale affinity!)
        self.attn_bias = nn.Parameter(torch.tensor(init_corr * 4.0, dtype=torch.float32))
        self.attn_temp = nn.Parameter(torch.ones(n_drugs) * 1.0)
        self.attn_scale = nn.Parameter(torch.ones(n_drugs) * 0.5)
        self.cell_mean_scale = nn.Parameter(torch.ones(n_drugs) * 0.5)

        # Compact pairwise nonlinear interaction head
        self.pair_mlp = nn.Sequential(
            nn.Linear(k_lat + 6, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.pair_mlp[-1].weight)
        nn.init.zeros_(self.pair_mlp[-1].bias)

    def forward(self, c_idx, d_idx, Y_ctx, M_ctx, X_cell, FP):
        """
        c_idx, d_idx: (B,)
        Y_ctx: (N_cells, N_drugs) observed targets (0 where missing)
        M_ctx: (N_cells, N_drugs) binary observed mask
        CRITICAL: Strictly mask out target drug d_idx from cell c_idx's context!
        """
        B = c_idx.shape[0]
        # Gather cell context vectors for batch
        yc = Y_ctx[c_idx].clone()  # (B, D)
        mc = M_ctx[c_idx].clone()  # (B, D)
        # Strictly zero out target drug d_idx!
        b_arange = torch.arange(B, device=c_idx.device)
        mc[b_arange, d_idx] = 0.0
        yc = yc * mc

        # Context cell stats (strictly excluding target drug d!)
        cnt = mc.sum(dim=1, keepdim=True).clamp(min=1.0)
        c_mean = yc.sum(dim=1, keepdim=True) / cnt  # (B, 1)
        y_res = (yc - c_mean) * mc
        c_std = torch.sqrt((y_res ** 2).sum(dim=1, keepdim=True) / cnt + 1e-4)
        inv_sqrt_cnt = torch.rsqrt(cnt)

        # Asymmetric tail features of observed responses
        y_neg = F.softplus(-yc - 1.0) * mc  # fires strongly when y < -1.5!
        y_pos = F.softplus(yc - 1.0) * mc   # fires strongly when y > +1.5!

        # 1. Latent factors (explicit + omics + implicit SVD++)
        u_om = self.cell_om_enc(X_cell[c_idx])  # (B, K)
        u_imp = (mc @ self.A_imp + y_res @ self.G_val + y_neg @ self.G_neg + y_pos @ self.G_pos) * inv_sqrt_cnt
        u_tot = self.P(c_idx) + u_om + u_imp

        v_fp = self.drug_fp_enc(FP[d_idx])
        v_tot = self.Q(d_idx) + v_fp
        prod = u_tot * v_tot
        mf_pred = prod.sum(dim=1)  # (B,)

        # 2. Full-rank direct drug-drug neighborhood (strictly excluding d since mc[b, d]=0!)
        w_lin_d = self.W_lin[d_idx]  # (B, D)
        w_neg_d = self.W_neg[d_idx]  # (B, D)
        nbr_lin = (w_lin_d * y_res).sum(dim=1) * (inv_sqrt_cnt.squeeze(1) * 10.0)
        nbr_neg = (w_neg_d * y_neg).sum(dim=1) * (inv_sqrt_cnt.squeeze(1) * 10.0)

        # 3. Softmax-normalized neighborhood attention (naturally handles missing sibling fallback!)
        logits = self.attn_bias[d_idx] * F.softplus(self.attn_temp[d_idx]).unsqueeze(1)
        logits = logits.masked_fill(mc < 0.5, -1e9)
        attn_w = F.softmax(logits, dim=1)  # (B, D)
        nbr_attn_y = (attn_w * yc).sum(dim=1)
        nbr_attn_res = (attn_w * y_res).sum(dim=1)
        # Entropy / max weight tells MLP how strong the closest observed sibling is!
        max_w = attn_w.max(dim=1).values

        # 4. Pairwise nonlinear MLP correction
        mlp_in = torch.cat([
            prod,
            c_mean,
            c_std,
            nbr_attn_y.unsqueeze(1),
            nbr_attn_res.unsqueeze(1),
            nbr_lin.unsqueeze(1),
            max_w.unsqueeze(1),
        ], dim=1)
        nl_corr = self.pair_mlp(mlp_in).squeeze(1)

        out = (
            self.mu
            + self.bc(c_idx).squeeze(1)
            + self.bd(d_idx).squeeze(1)
            + self.cell_mean_scale[d_idx] * c_mean.squeeze(1)
            + self.attn_scale[d_idx] * nbr_attn_res
            + mf_pred
            + nbr_lin
            + nbr_neg
            + nl_corr
        )
        return out


# =====================================================================
# MODEL B: CELL-CONDITIONED MULTI-HEAD DRUG SET CROSS-ATTENTION TRANSFORMER
# =====================================================================
class DrugSetCrossAttn(nn.Module):
    """
    Weight-shared Multi-Head Cross-Attention over cell c's observed drugs O_c \ {d}!
    Attention weights depend dynamically on:
      - target drug embedding + fingerprint + cell omics (Query)
      - observed drug embedding + fingerprint + observed response value & tails (Key)
      - learned static drug-drug affinity prior (Attention Bias)
    Captures subtype-specific & extreme-value nonlinear drug relationships!
    """
    def __init__(self, n_cells, n_drugs, n_omics, n_fp, init_corr, d_model=96, n_heads=4, dropout=0.25):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.drug_emb = nn.Embedding(n_drugs, d_model)
        self.cell_emb = nn.Embedding(n_cells, d_model // 2)
        nn.init.normal_(self.drug_emb.weight, 0, 0.05)
        nn.init.normal_(self.cell_emb.weight, 0, 0.03)

        self.fp_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_fp, d_model), nn.LayerNorm(d_model))
        self.om_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(n_omics, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
        )

        # Query combines target drug repr + cell context (omics + cell_emb)
        self.q_proj = nn.Linear(d_model + d_model, d_model)
        # Key combines observed drug repr + value encoding [y, y_res, y_neg, y_pos]
        self.k_proj = nn.Linear(d_model + 4, d_model)
        # Value combines observed drug repr + value encoding
        self.v_proj = nn.Linear(d_model + 4, d_model)
        # Direct scalar value channels per head!
        self.scalar_bias = nn.Parameter(torch.tensor(init_corr, dtype=torch.float32).unsqueeze(0).repeat(n_heads, 1, 1) * torch.tensor([2.0, 4.0, 7.0, 12.0]).view(n_heads, 1, 1))
        self.out_proj = nn.Sequential(
            nn.Linear(d_model + n_heads * 2 + 4, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.bd = nn.Embedding(n_drugs, 1)
        self.bc = nn.Embedding(n_cells, 1)
        self.cmean_w = nn.Parameter(torch.ones(n_drugs) * 0.8)
        nn.init.zeros_(self.bd.weight)
        nn.init.zeros_(self.bc.weight)

    def forward(self, c_idx, d_idx, Y_ctx, M_ctx, X_cell, FP):
        B = c_idx.shape[0]
        D = Y_ctx.shape[1]
        H = self.n_heads
        dh = self.d_head

        yc = Y_ctx[c_idx].clone()
        mc = M_ctx[c_idx].clone()
        b_ar = torch.arange(B, device=c_idx.device)
        mc[b_ar, d_idx] = 0.0
        yc = yc * mc

        cnt = mc.sum(dim=1, keepdim=True).clamp(min=1.0)
        c_mean = yc.sum(dim=1, keepdim=True) / cnt
        y_res = (yc - c_mean) * mc
        c_std = torch.sqrt((y_res ** 2).sum(dim=1, keepdim=True) / cnt + 1e-4)
        y_neg = F.softplus(-yc - 1.0) * mc
        y_pos = F.softplus(yc - 1.0) * mc

        # All drug representations (D, d_model)
        all_d_ids = torch.arange(D, device=c_idx.device)
        d_repr = self.drug_emb(all_d_ids) + self.fp_proj(FP)  # (D, d_model)

        # Cell context (B, d_model)
        c_ctx = torch.cat([self.cell_emb(c_idx), self.om_proj(X_cell[c_idx])], dim=1)  # (B, d_model)

        # Query (B, H, 1, dh)
        q_in = torch.cat([d_repr[d_idx], c_ctx], dim=1)
        Q = self.q_proj(q_in).view(B, H, 1, dh)

        # Observed drug value features (B, D, 4)
        val_feats = torch.stack([yc, y_res, y_neg, y_pos], dim=-1)  # (B, D, 4)
        kv_in = torch.cat([d_repr.unsqueeze(0).expand(B, D, -1), val_feats], dim=-1)  # (B, D, d_model+4)
        K = self.k_proj(kv_in).view(B, D, H, dh).transpose(1, 2)  # (B, H, D, dh)
        V = self.v_proj(kv_in).view(B, D, H, dh).transpose(1, 2)  # (B, H, D, dh)

        # Attention logits: (B, H, D) = scaled dot product + per-head learned drug-drug affinity prior!
        attn_logits = torch.matmul(Q, K.transpose(-2, -1)).squeeze(2) / math.sqrt(dh)  # (B, H, D)
        # Gather bias[h, d_idx, :] -> (B, H, D)
        bias_b = self.scalar_bias[:, d_idx, :].permute(1, 0, 2)  # (B, H, D)
        attn_logits = attn_logits + bias_b
        attn_logits = attn_logits.masked_fill(mc.unsqueeze(1) < 0.5, -1e9)
        attn_w = F.softmax(attn_logits, dim=-1)  # (B, H, D)

        # Vector context (B, d_model)
        ctx_vec = torch.matmul(attn_w.unsqueeze(2), V).squeeze(2).reshape(B, self.d_model)
        # Direct scalar weighted averages per head (exact multi-scale Kriging-like channels!)
        head_y = torch.einsum("bhd,bd->bh", attn_w, yc)        # (B, H)
        head_res = torch.einsum("bhd,bd->bh", attn_w, y_res)   # (B, H)
        head_max = attn_w.max(dim=-1).values.mean(dim=1, keepdim=True)  # (B, 1)
        obs_frac = cnt / float(D)

        feat_out = torch.cat([ctx_vec, head_y, head_res, c_mean, c_std, head_max, obs_frac], dim=1)
        pred = self.bd(d_idx).squeeze(1) + self.bc(c_idx).squeeze(1) + self.cmean_w[d_idx] * c_mean.squeeze(1) + self.out_proj(feat_out).squeeze(1)
        return pred


def train_pairwise_model(model_cls, R_tr, tr_c_f, tr_d_f, tr_y_f,
                         va_c_f=None, va_d_f=None, va_y_f=None,
                         epochs=55, batch_size=1024, lr=2e-3, wd=1.5e-2, ctx_drop=0.12, seed=42, **kwargs):
    torch.manual_seed(seed)
    np.random.seed(seed)
    M_np = (~np.isnan(R_tr)).astype(np.float32)
    Y_np = np.nan_to_num(R_tr, nan=0.0).astype(np.float32)
    init_corr = compute_init_corr(R_tr)

    Y_ctx = torch.tensor(Y_np, device=DEVICE, dtype=torch.float32)
    M_ctx = torch.tensor(M_np, device=DEVICE, dtype=torch.float32)
    tc_t = torch.tensor(tr_c_f, device=DEVICE, dtype=torch.long)
    td_t = torch.tensor(tr_d_f, device=DEVICE, dtype=torch.long)
    ty_t = torch.tensor(tr_y_f, device=DEVICE, dtype=torch.float32)

    if va_y_f is not None:
        vc_t = torch.tensor(va_c_f, device=DEVICE, dtype=torch.long)
        vd_t = torch.tensor(va_d_f, device=DEVICE, dtype=torch.long)

    model = model_cls(N_CELLS, N_DRUGS, X_cell_np.shape[1], FP_np.shape[1], init_corr, **kwargs).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.03)

    n_tr = len(tr_y_f)
    best_rmse = 999.0
    best_ep = epochs
    best_state = None
    # SWA / EMA trailing average for smoother generalization
    ema_state = None
    ema_decay = 0.85

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=DEVICE)
        for i0 in range(0, n_tr, batch_size):
            idx = perm[i0:i0 + batch_size]
            # Dynamic random context drug dropout (shared mask per step for speed!)
            if ctx_drop > 0:
                p_d = float(np.random.uniform(0.0, ctx_drop))
                drop_m = (torch.rand_like(M_ctx) > p_d).float()
                M_step = M_ctx * drop_m
            else:
                M_step = M_ctx
            pred = model(tc_t[idx], td_t[idx], Y_ctx, M_step, X_cell_t, FP_t)
            loss = F.mse_loss(pred, ty_t[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        # Update EMA weights in second half of training
        if ep >= max(10, epochs // 3):
            if ema_state is None:
                ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                for k, v in model.state_dict().items():
                    ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)

        if va_y_f is not None and (ep % 5 == 0 or ep == epochs):
            model.eval()
            with torch.no_grad():
                preds = []
                for j0 in range(0, len(va_y_f), 2048):
                    preds.append(model(vc_t[j0:j0+2048], vd_t[j0:j0+2048], Y_ctx, M_ctx, X_cell_t, FP_t).cpu().numpy())
                p_va = np.concatenate(preds)
                sc = rmse(va_y_f, p_va)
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
def predict_pairs(model, c_arr, d_arr, R_ctx):
    M_ctx = torch.tensor((~np.isnan(R_ctx)).astype(np.float32), device=DEVICE)
    Y_ctx = torch.tensor(np.nan_to_num(R_ctx, nan=0.0).astype(np.float32), device=DEVICE)
    c_t = torch.tensor(c_arr, device=DEVICE, dtype=torch.long)
    d_t = torch.tensor(d_arr, device=DEVICE, dtype=torch.long)
    out = []
    for j0 in range(0, len(c_arr), 2048):
        out.append(model(c_t[j0:j0+2048], d_t[j0:j0+2048], Y_ctx, M_ctx, X_cell_t, FP_t).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


# =====================================================================
# RUN MODEL A: KOREN NEURAL SVD++ (5F CV + 3-Seed Full Retrain!)
# =====================================================================
print("=== GPU MODEL A: KOREN INTEGRATED NEURAL SVD++ ===", flush=True)
t0 = time.time()
oof_svdpp = np.zeros(len(train), dtype=np.float64)
val_svdpp_5f = np.zeros(len(valid), dtype=np.float64)
eps_a = []
for f in range(5):
    tr_m = folds != f
    va_m = folds == f
    R_tr = build_matrix(train[tr_m], N_CELLS, N_DRUGS)
    model, bep, bsc = train_pairwise_model(
        KorenNeuralSVDpp, R_tr, tr_c[tr_m], tr_d[tr_m], y_train[tr_m],
        tr_c[va_m], tr_d[va_m], y_train[va_m],
        epochs=60, batch_size=1024, lr=2.5e-3, wd=2e-2, ctx_drop=0.15, seed=42 + f,
        k_lat=48, dropout=0.30,
    )
    eps_a.append(bep)
    oof_svdpp[va_m] = predict_pairs(model, tr_c[va_m], tr_d[va_m], R_tr)
    val_svdpp_5f += predict_pairs(model, va_c, va_d, R_full) / 5.0
    print(f"  SVD++ Fold {f}: best_ep={bep:2d}, RMSE={bsc:.5f}", flush=True)

med_ep_a = int(np.median(eps_a))
val_svdpp_full = np.zeros(len(valid), dtype=np.float64)
for s in range(3):
    m_f, _, _ = train_pairwise_model(
        KorenNeuralSVDpp, R_full, tr_c, tr_d, y_train,
        epochs=med_ep_a, batch_size=1024, lr=2.5e-3, wd=2e-2, ctx_drop=0.15, seed=100 + s,
        k_lat=48, dropout=0.30,
    )
    val_svdpp_full += predict_pairs(m_f, va_c, va_d, R_full) / 3.0

val_svdpp_mix = 0.5 * val_svdpp_5f + 0.5 * val_svdpp_full
print(f"Koren-SVD++: 5F OOF={rmse(y_train, oof_svdpp):.5f} | Val(5F-ctx)={rmse(y_valid, val_svdpp_5f):.5f} | Val(Full-3s, ep={med_ep_a})={rmse(y_valid, val_svdpp_full):.5f} | Val(Mix)={rmse(y_valid, val_svdpp_mix):.5f} ({time.time()-t0:.1f}s)", flush=True)
save_preds("m12_koren_svdpp", oof_svdpp, val_svdpp_mix, {"oof": rmse(y_train, oof_svdpp), "valid": rmse(y_valid, val_svdpp_mix), "valid_5f": rmse(y_valid, val_svdpp_5f), "valid_full": rmse(y_valid, val_svdpp_full)})


# =====================================================================
# RUN MODEL B: CELL-CONDITIONED DRUG SET CROSS-ATTENTION TRANSFORMER
# =====================================================================
print("\n=== GPU MODEL B: DRUG SET CROSS-ATTENTION TRANSFORMER ===", flush=True)
t0 = time.time()
oof_attn = np.zeros(len(train), dtype=np.float64)
val_attn_5f = np.zeros(len(valid), dtype=np.float64)
eps_b = []
for f in range(5):
    tr_m = folds != f
    va_m = folds == f
    R_tr = build_matrix(train[tr_m], N_CELLS, N_DRUGS)
    model, bep, bsc = train_pairwise_model(
        DrugSetCrossAttn, R_tr, tr_c[tr_m], tr_d[tr_m], y_train[tr_m],
        tr_c[va_m], tr_d[va_m], y_train[va_m],
        epochs=55, batch_size=512, lr=1.8e-3, wd=2.5e-2, ctx_drop=0.15, seed=77 + f,
        d_model=96, n_heads=4, dropout=0.30,
    )
    eps_b.append(bep)
    oof_attn[va_m] = predict_pairs(model, tr_c[va_m], tr_d[va_m], R_tr)
    val_attn_5f += predict_pairs(model, va_c, va_d, R_full) / 5.0
    print(f"  CrossAttn Fold {f}: best_ep={bep:2d}, RMSE={bsc:.5f}", flush=True)

med_ep_b = int(np.median(eps_b))
val_attn_full = np.zeros(len(valid), dtype=np.float64)
for s in range(3):
    m_f, _, _ = train_pairwise_model(
        DrugSetCrossAttn, R_full, tr_c, tr_d, y_train,
        epochs=med_ep_b, batch_size=512, lr=1.8e-3, wd=2.5e-2, ctx_drop=0.15, seed=200 + s,
        d_model=96, n_heads=4, dropout=0.30,
    )
    val_attn_full += predict_pairs(m_f, va_c, va_d, R_full) / 3.0

val_attn_mix = 0.5 * val_attn_5f + 0.5 * val_attn_full
print(f"DrugCrossAttn: 5F OOF={rmse(y_train, oof_attn):.5f} | Val(5F-ctx)={rmse(y_valid, val_attn_5f):.5f} | Val(Full-3s, ep={med_ep_b})={rmse(y_valid, val_attn_full):.5f} | Val(Mix)={rmse(y_valid, val_attn_mix):.5f} ({time.time()-t0:.1f}s)", flush=True)
save_preds("m13_drug_cross_attn", oof_attn, val_attn_mix, {"oof": rmse(y_train, oof_attn), "valid": rmse(y_valid, val_attn_mix), "valid_5f": rmse(y_valid, val_attn_5f), "valid_full": rmse(y_valid, val_attn_full)})
