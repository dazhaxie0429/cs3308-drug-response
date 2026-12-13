import time
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.utils import load_data, get_known_cell_folds, build_matrix, rmse

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE, flush=True)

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

# Cell omics features (normalized per modality)
expr_cols = [c for c in kcells.columns if c.startswith("expr_")]
cnv_cols = [c for c in kcells.columns if c.startswith("cnv_")]
mut_cols = [c for c in kcells.columns if c.startswith("mut_")]

def norm_block(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    return Xc / (np.sqrt(np.mean(np.sum(Xc**2, axis=1))) + 1e-8)

X_expr = norm_block(kcells[expr_cols].values.astype(np.float32))
X_cnv = norm_block(kcells[cnv_cols].values.astype(np.float32))
X_mut = norm_block(kcells[mut_cols].values.astype(np.float32))
X_tis = pd.get_dummies(kcells["tissue_id"], dtype=np.float32).values
X_cell_all = np.hstack([X_expr, 0.5 * X_cnv, 0.5 * X_mut, 0.5 * X_tis]).astype(np.float32)
X_cell_t = torch.tensor(X_cell_all, device=DEVICE, dtype=torch.float32)

# Drug fingerprints
fp_cols = [c for c in drugs.columns if c.startswith("fp_")]
FP = drugs[fp_cols].values.astype(np.float32)
FP_c = (FP - FP.mean(axis=0, keepdims=True)) / (FP.std(axis=0, keepdims=True) + 1e-6)
FP_t = torch.tensor(FP_c, device=DEVICE, dtype=torch.float32)


# =====================================================================
# MODEL 1: GPU Masked Denoising Autoencoder (Cell-DAE with SwiGLU/ResNet + Omics)
# =====================================================================
class CellDAE(nn.Module):
    def __init__(self, n_drugs, n_omics, hidden=512, bottleneck=192, dropout=0.25):
        super().__init__()
        in_dim = n_drugs * 2 + n_omics + 3  # values, mask, omics, [cell_mean, cell_std, obs_frac]
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.bottleneck = nn.Sequential(
            nn.Linear(hidden, bottleneck),
            nn.LayerNorm(bottleneck),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
        )
        self.head = nn.Linear(bottleneck + hidden, n_drugs)
        # Direct linear skip (like EASE/residual linear map from observed drugs -> all drugs!)
        self.linear_skip = nn.Linear(n_drugs, n_drugs)
        nn.init.zeros_(self.linear_skip.weight)
        nn.init.zeros_(self.linear_skip.bias)

    def forward(self, y_obs, mask, x_omics):
        # Zero out unobserved entries strictly
        y_in = y_obs * mask
        cnt = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        c_mean = y_in.sum(dim=1, keepdim=True) / cnt
        c_var = (((y_in - c_mean) * mask) ** 2).sum(dim=1, keepdim=True) / cnt
        c_std = torch.sqrt(c_var + 1e-4)
        obs_frac = cnt / y_obs.shape[1]

        # Center input responses by observed cell mean for clean scale
        y_centered = (y_obs - c_mean) * mask
        # Scale by 1 / obs_frac^0.5 so hidden activations stay invariant to mask rate!
        scale = torch.rsqrt(obs_frac.clamp(min=0.1))
        y_scaled = y_centered * scale

        h_in = torch.cat([y_scaled, mask, x_omics, c_mean, c_std, obs_frac], dim=1)
        h = self.in_proj(h_in)
        h = F.silu(h + self.block1(h))
        b = self.bottleneck(h)
        out_nl = self.head(torch.cat([b, h], dim=1))
        # Direct linear skip with zeroed diagonal so it doesn't just copy input!
        W_skip = self.linear_skip.weight.clone()
        W_skip.fill_diagonal_(0.0)
        out_lin = F.linear(y_scaled, W_skip, self.linear_skip.bias)
        return c_mean + out_nl + out_lin


def train_cell_dae(R_tr, R_val_c=None, R_val_d=None, R_val_y=None,
                   hidden=512, bottleneck=192, dropout=0.30, wd=1e-2, lr=1.5e-3,
                   epochs=1200, mask_lo=0.15, mask_hi=0.40, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    M_tr = torch.tensor(~np.isnan(R_tr), device=DEVICE, dtype=torch.float32)
    Y_tr = torch.tensor(np.nan_to_num(R_tr, nan=0.0), device=DEVICE, dtype=torch.float32)

    model = CellDAE(N_DRUGS, X_cell_all.shape[1], hidden=hidden, bottleneck=bottleneck, dropout=dropout).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

    best_rmse = 999.0
    best_ep = epochs
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        # Dynamic random masking per cell!
        # Sample per-cell mask rate in [mask_lo, mask_hi]
        p_drop = torch.empty((N_CELLS, 1), device=DEVICE).uniform_(mask_lo, mask_hi)
        keep_rand = (torch.rand_like(M_tr) > p_drop).float()
        ctx_mask = M_tr * keep_rand
        qry_mask = M_tr * (1.0 - keep_rand)
        # Ensure at least 1 context drug
        no_ctx = (ctx_mask.sum(dim=1) < 1)
        if no_ctx.any():
            ctx_mask[no_ctx] = M_tr[no_ctx]

        pred = model(Y_tr, ctx_mask, X_cell_t)
        # Loss strictly on held-out query entries (matching test-time objective!)
        diff = (pred - Y_tr) * qry_mask
        loss = (diff ** 2).sum() / qry_mask.sum().clamp(min=1.0)
        # Small auxiliary loss on unmasked entries? NO - that leaks diagonal! Pure masked loss is exact!

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if R_val_y is not None and (ep % 40 == 0 or ep == epochs):
            model.eval()
            with torch.no_grad():
                P_eval = model(Y_tr, M_tr, X_cell_t).cpu().numpy()
                sc = rmse(R_val_y, P_eval[R_val_c, R_val_d])
                if sc < best_rmse:
                    best_rmse = sc
                    best_ep = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    model.eval()
    return model, best_ep, best_rmse


print("=== MODEL 1: GPU CELL-DAE (MASKED DENOISING AUTOENCODER + OMICS) ===", flush=True)
t0 = time.time()
oof_dae = np.zeros(len(train))
val_dae_5f = np.zeros(len(valid))
best_eps = []
M_full_t = torch.tensor(~np.isnan(R_full), device=DEVICE, dtype=torch.float32)
Y_full_t = torch.tensor(np.nan_to_num(R_full, nan=0.0), device=DEVICE, dtype=torch.float32)

for f in range(5):
    tr_m = folds != f
    va_m = folds == f
    R_tr = build_matrix(train[tr_m], N_CELLS, N_DRUGS)
    model, bep, bsc = train_cell_dae(
        R_tr, tr_c[va_m], tr_d[va_m], y_train[va_m],
        hidden=512, bottleneck=192, dropout=0.30, wd=2e-2, lr=1.5e-3, epochs=1200, seed=42 + f
    )
    best_eps.append(bep)
    with torch.no_grad():
        M_f = torch.tensor(~np.isnan(R_tr), device=DEVICE, dtype=torch.float32)
        Y_f = torch.tensor(np.nan_to_num(R_tr, nan=0.0), device=DEVICE, dtype=torch.float32)
        oof_dae[va_m] = model(Y_f, M_f, X_cell_t).cpu().numpy()[tr_c[va_m], tr_d[va_m]]
        # At valid time, feed 100% of train.csv context into fold model!
        val_dae_5f += model(Y_full_t, M_full_t, X_cell_t).cpu().numpy()[va_c, va_d] / 5.0
    print(f"  Fold {f}: best_ep={bep:4d}, fold_RMSE={bsc:.5f}", flush=True)

med_ep = int(np.median(best_eps))
# Retrain 3 seeds on 100% of train.csv for med_ep (zero peeking at valid.csv!)
val_dae_full = np.zeros(len(valid))
for s in range(3):
    model_f, _, _ = train_cell_dae(R_full, hidden=512, bottleneck=192, dropout=0.30, wd=2e-2, lr=1.5e-3, epochs=med_ep, seed=100 + s)
    with torch.no_grad():
        val_dae_full += model_f(Y_full_t, M_full_t, X_cell_t).cpu().numpy()[va_c, va_d] / 3.0

print(f"Cell-DAE: 5F OOF = {rmse(y_train, oof_dae):.5f} | Valid (5F-ctx) = {rmse(y_valid, val_dae_5f):.5f} | Valid (Full-3seed, ep={med_ep}) = {rmse(y_valid, val_dae_full):.5f} ({time.time()-t0:.1f}s)", flush=True)


# =====================================================================
# MODEL 2: GPU DIFFERENTIABLE CONDITIONAL GAUSSIAN KRIGING + OMICS PRIOR!
# =====================================================================
class DiffKriging(nn.Module):
    """
    End-to-end Differentiable Conditional Gaussian Kriging:
      y_c ~ N(mu_d + f_omics(x_c), Sigma)
      Sigma = (1 - eps) * (L L^T) + diag(softplus(log_psi))
    Optimized directly for held-out conditional MSE under random drug masking!
    """
    def __init__(self, init_mu, init_L, init_psi, n_omics, omics_hidden=128):
        super().__init__()
        P = len(init_mu)
        self.mu = nn.Parameter(torch.tensor(init_mu, dtype=torch.float32))
        self.L = nn.Parameter(torch.tensor(init_L, dtype=torch.float32))  # (P, P)
        # Parameterize psi via softplus inverse
        inv_sp = np.log(np.expm1(np.clip(init_psi, 1e-3, None)))
        self.log_psi = nn.Parameter(torch.tensor(inv_sp, dtype=torch.float32))
        self.omics_net = nn.Sequential(
            nn.Linear(n_omics, omics_hidden),
            nn.LayerNorm(omics_hidden),
            nn.SiLU(),
            nn.Dropout(0.35),
            nn.Linear(omics_hidden, P),
        )
        # Init last layer near zero so training starts cleanly from EM-MVN!
        nn.init.zeros_(self.omics_net[-1].weight)
        nn.init.zeros_(self.omics_net[-1].bias)

    def get_sigma(self):
        # Symmetric PSD covariance
        S_core = self.L @ self.L.T
        psi = F.softplus(self.log_psi) + 1e-3
        return S_core + torch.diag(psi)

    def predict_batch(self, Y_full, ctx_mask, x_omics):
        """
        Exact conditional Gaussian expectation for all N cells using batched masked Schur complement!
        Trick for 100% vectorized GPU solve WITHOUT variable-length loops:
          Replace unobserved rows/cols in S_oo by identity block!
          Let M_i = diag(ctx_mask_i), I_u = diag(1 - ctx_mask_i).
          A_i = M_i S M_i + I_u
          Then A_i^{-1} (M_i r_i) equals [S_{OO}^{-1} r_O on O, 0 on U] EXACTLY!!
          And then y_hat_i = mu_i + S @ (A_i^{-1} (M_i r_i)) gives EXACT conditional mean on ALL U!!
        """
        S = self.get_sigma()  # (P, P)
        mu_c = self.mu.unsqueeze(0) + self.omics_net(x_omics)  # (N, P)
        r = (Y_full - mu_c) * ctx_mask  # (N, P)

        # Vectorized batched solve over all N cells at once!
        # A[i] = S * (m_i m_i^T) + diag(1 - m_i)
        m = ctx_mask  # (N, P)
        mm = m.unsqueeze(2) * m.unsqueeze(1)  # (N, P, P)
        A = S.unsqueeze(0) * mm
        # Add (1 - m_i) on diagonal
        diag_idx = torch.arange(S.shape[0], device=S.device)
        A[:, diag_idx, diag_idx] += (1.0 - m)
        # Solve A @ alpha = r -> alpha is 0 on unobserved entries and S_oo^{-1} r_o on observed entries!
        alpha = torch.linalg.solve(A, r.unsqueeze(-1)).squeeze(-1)  # (N, P)
        # Prediction for ALL entries (exact for unobserved entries!)
        pred = mu_c + alpha @ S.T
        return pred


def init_cov_from_obs(R_obs, em_shrink=0.10):
    M = ~np.isnan(R_obs)
    mu = np.nan_to_num(np.nanmean(R_obs, axis=0), nan=0.0)
    Y0 = np.where(M, R_obs - mu, 0.0)
    C_cnt = M.T.astype(np.float64) @ M.astype(np.float64)
    S = (Y0.T @ Y0) / np.maximum(C_cnt, 1.0)
    S = 0.5 * (S + S.T)
    ev, ec = np.linalg.eigh(S)
    ev = np.maximum(ev, 1e-3)
    S = (ec * ev) @ ec.T
    # Split into core + diagonal psi
    diag_s = np.diag(S)
    S_core = (1.0 - em_shrink) * S
    ev2, ec2 = np.linalg.eigh(S_core)
    ev2 = np.maximum(ev2, 1e-4)
    L_init = ec2 * np.sqrt(ev2)[None, :]
    psi_init = em_shrink * diag_s
    return mu, L_init, psi_init


def train_diff_kriging(R_tr, R_val_c=None, R_val_d=None, R_val_y=None,
                       epochs=250, lr=1.5e-2, l1_off=1e-4, wd_om=2e-2, mask_lo=0.15, mask_hi=0.35, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    M_tr = torch.tensor(~np.isnan(R_tr), device=DEVICE, dtype=torch.float32)
    Y_tr = torch.tensor(np.nan_to_num(R_tr, nan=0.0), device=DEVICE, dtype=torch.float32)

    mu0, L0, psi0 = init_cov_from_obs(R_tr, em_shrink=0.12)
    model = DiffKriging(mu0, L0, psi0, X_cell_all.shape[1], omics_hidden=96).to(DEVICE)

    opt = torch.optim.AdamW([
        {"params": [model.L, model.log_psi, model.mu], "lr": lr, "weight_decay": 1e-4},
        {"params": model.omics_net.parameters(), "lr": 2e-3, "weight_decay": wd_om},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    best_rmse = 999.0
    best_ep = epochs
    best_state = None
    off_mask = 1.0 - torch.eye(N_DRUGS, device=DEVICE)

    for ep in range(1, epochs + 1):
        model.train()
        # Mini-batch of cells (128 cells per step -> 4 steps per epoch for fast convergence!)
        perm = torch.randperm(N_CELLS, device=DEVICE)
        for b0 in range(0, N_CELLS, 128):
            idx = perm[b0:b0 + 128]
            Mb = M_tr[idx]
            Yb = Y_tr[idx]
            Xb = X_cell_t[idx]

            p_drop = torch.empty((len(idx), 1), device=DEVICE).uniform_(mask_lo, mask_hi)
            keep = (torch.rand_like(Mb) > p_drop).float()
            ctx_m = Mb * keep
            qry_m = Mb * (1.0 - keep)

            pred = model.predict_batch(Yb, ctx_m, Xb)
            mse_loss = (((pred - Yb) * qry_m) ** 2).sum() / qry_m.sum().clamp(min=1.0)
            # Optional gentle L1 sparsity on off-diagonal covariance entries to suppress weak noisy pairs!
            S = model.L @ model.L.T
            l1_pen = (S.abs() * off_mask).mean()
            loss = mse_loss + l1_off * l1_pen

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if R_val_y is not None and (ep % 15 == 0 or ep == epochs):
            model.eval()
            with torch.no_grad():
                P_eval = model.predict_batch(Y_tr, M_tr, X_cell_t).cpu().numpy()
                sc = rmse(R_val_y, P_eval[R_val_c, R_val_d])
                if sc < best_rmse:
                    best_rmse = sc
                    best_ep = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    model.eval()
    return model, best_ep, best_rmse


print("\n=== MODEL 2: GPU DIFFERENTIABLE CONDITIONAL GAUSSIAN KRIGING + OMICS ===", flush=True)
t0 = time.time()
oof_dk = np.zeros(len(train))
val_dk_5f = np.zeros(len(valid))
dk_eps = []
for f in range(5):
    tr_m = folds != f
    va_m = folds == f
    R_tr = build_matrix(train[tr_m], N_CELLS, N_DRUGS)
    model, bep, bsc = train_diff_kriging(
        R_tr, tr_c[va_m], tr_d[va_m], y_train[va_m],
        epochs=180, lr=1.2e-2, l1_off=2e-3, wd_om=3e-2, seed=42 + f
    )
    dk_eps.append(bep)
    with torch.no_grad():
        M_f = torch.tensor(~np.isnan(R_tr), device=DEVICE, dtype=torch.float32)
        Y_f = torch.tensor(np.nan_to_num(R_tr, nan=0.0), device=DEVICE, dtype=torch.float32)
        oof_dk[va_m] = model.predict_batch(Y_f, M_f, X_cell_t).cpu().numpy()[tr_c[va_m], tr_d[va_m]]
        val_dk_5f += model.predict_batch(Y_full_t, M_full_t, X_cell_t).cpu().numpy()[va_c, va_d] / 5.0
    print(f"  Fold {f}: best_ep={bep:4d}, fold_RMSE={bsc:.5f}", flush=True)

med_ep_dk = int(np.median(dk_eps))
val_dk_full = np.zeros(len(valid))
for s in range(3):
    model_f, _, _ = train_diff_kriging(R_full, epochs=med_ep_dk, lr=1.2e-2, l1_off=2e-3, wd_om=3e-2, seed=200 + s)
    with torch.no_grad():
        val_dk_full += model_f.predict_batch(Y_full_t, M_full_t, X_cell_t).cpu().numpy()[va_c, va_d] / 3.0

print(f"Diff-Kriging: 5F OOF = {rmse(y_train, oof_dk):.5f} | Valid (5F-ctx) = {rmse(y_valid, val_dk_5f):.5f} | Valid (Full-3seed, ep={med_ep_dk}) = {rmse(y_valid, val_dk_full):.5f} ({time.time()-t0:.1f}s)", flush=True)

# Check blend of Cell-DAE + Diff-Kriging!
for w in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]:
    boof = w * oof_dae + (1 - w) * oof_dk
    bval = w * val_dae_full + (1 - w) * val_dk_full
    bval5 = w * val_dae_5f + (1 - w) * val_dk_5f
    print(f"  Blend w_DAE={w:.1f}: OOF={rmse(y_train, boof):.5f} | Valid(Full)={rmse(y_valid, bval):.5f} | Valid(5F-ctx)={rmse(y_valid, bval5):.5f}", flush=True)
