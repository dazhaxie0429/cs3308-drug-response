import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

PROJECT_DIR = r"C:\Users\17507\.gemini\antigravity\scratch\cs3308-drug-response"
sys.path.insert(0, os.path.join(PROJECT_DIR, "py_pkgs"))
sys.path.insert(0, PROJECT_DIR)
CACHE_DIR = os.path.join(PROJECT_DIR, "data_cache")

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.utils import load_data, get_known_cell_folds, rmse, save_preds

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE, flush=True)

data = load_data()
y_tr = data["train"]["target"].values.astype(np.float64)
y_va = data["valid"]["target"].values.astype(np.float64)
folds_10 = get_known_cell_folds(data["train"], n_splits=10, seed=42)
folds_20 = np.load(os.path.join(CACHE_DIR, "folds_20.npy"))
P = len(data["drug_ids"])
N_TIS = int(pd.Categorical(data["kcells"]["tissue_id"]).codes.max()) + 1

# Load V5 20F query features + precomputed Top-32 Drug & Top-32 Cell neighbor tensors!
X_tr = pd.read_pickle(os.path.join(CACHE_DIR, "X_tr_v5_20f.pkl"))
X_va = pd.read_pickle(os.path.join(CACHE_DIR, "X_va_v5_20f.pkl"))
base_tr = X_tr["m_gp3"].values.astype(np.float64)
base_va = X_va["m_gp3"].values.astype(np.float64)
res_tr = y_tr - base_tr

zc = np.load(os.path.join(CACHE_DIR, "v4_dual_nbr_tensors.npz"))
Df_tr, Di_tr, Cf_tr, Ct_tr = zc["Df_tr"], zc["Di_tr"], zc["Cf_tr"], zc["Ct_tr"]
Df_va, Di_va, Cf_va, Ct_va = zc["Df_va"], zc["Di_va"], zc["Cf_va"], zc["Ct_va"]
K_D, K_C = Df_tr.shape[1], Cf_tr.shape[1]

# RankGauss query normalization strictly on X_tr
cats = ["drug_id", "tissue_id"]
q_cols = [c for c in X_tr.columns if c not in cats]
qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=65000, random_state=42)
Q_tr = np.clip(qt.fit_transform(np.nan_to_num(X_tr[q_cols].values.astype(np.float32), nan=0.0)), -5.0, 5.0).astype(np.float32)
Q_va = np.clip(qt.transform(np.nan_to_num(X_va[q_cols].values.astype(np.float32), nan=0.0)), -5.0, 5.0).astype(np.float32)

# Normalize neighbor tensors strictly from train stats
mu_df = Df_tr.mean(axis=(0, 1), keepdims=True); sd_df = Df_tr.std(axis=(0, 1), keepdims=True) + 1e-6
Df_tr_n = np.clip((Df_tr - mu_df) / sd_df, -8.0, 8.0)
Df_va_n = np.clip((Df_va - mu_df) / sd_df, -8.0, 8.0)
mu_cf = Cf_tr.mean(axis=(0, 1), keepdims=True); sd_cf = Cf_tr.std(axis=(0, 1), keepdims=True) + 1e-6
Cf_tr_n = np.clip((Cf_tr - mu_cf) / sd_cf, -8.0, 8.0)
Cf_va_n = np.clip((Cf_va - mu_cf) / sd_cf, -8.0, 8.0)

D_delta_tr = np.clip(Df_tr[:, :, 1], -6.0, 6.0).astype(np.float32)
D_delta_va = np.clip(Df_va[:, :, 1], -6.0, 6.0).astype(np.float32)
C_delta_tr = np.clip(Cf_tr[:, :, 1], -6.0, 6.0).astype(np.float32)
C_delta_va = np.clip(Cf_va[:, :, 1], -6.0, 6.0).astype(np.float32)

KNOTS = np.array([-2.8, -2.2, -1.6, -1.0, -0.4, 0.4, 1.0, 1.8], dtype=np.float32)
def build_spline(v):
    fs = [np.ones_like(v), v]
    for k in KNOTS:
        fs.append(np.minimum(v - k, 0.0) if k < 0 else np.maximum(v - k, 0.0))
    return np.column_stack(fs).astype(np.float32)

SP_tr = build_spline(base_tr.astype(np.float32))
SP_va = build_spline(base_va.astype(np.float32))

Qt_tr = torch.tensor(Q_tr, device=DEVICE); Qt_va = torch.tensor(Q_va, device=DEVICE)
Dft_tr = torch.tensor(Df_tr_n, device=DEVICE); Dft_va = torch.tensor(Df_va_n, device=DEVICE)
Dit_tr = torch.tensor(Di_tr.astype(np.int64), device=DEVICE); Dit_va = torch.tensor(Di_va.astype(np.int64), device=DEVICE)
Cft_tr = torch.tensor(Cf_tr_n, device=DEVICE); Cft_va = torch.tensor(Cf_va_n, device=DEVICE)
Ctt_tr = torch.tensor(Ct_tr.astype(np.int64), device=DEVICE); Ctt_va = torch.tensor(Ct_va.astype(np.int64), device=DEVICE)
Dd_tr = torch.tensor(D_delta_tr, device=DEVICE); Dd_va = torch.tensor(D_delta_va, device=DEVICE)
Cd_tr = torch.tensor(C_delta_tr, device=DEVICE); Cd_va = torch.tensor(C_delta_va, device=DEVICE)
Dq_tr = torch.tensor(X_tr["drug_id"].values.astype(np.int64), device=DEVICE)
Dq_va = torch.tensor(X_va["drug_id"].values.astype(np.int64), device=DEVICE)
Tq_tr = torch.tensor(X_tr["tissue_id"].values.astype(np.int64), device=DEVICE)
Tq_va = torch.tensor(X_va["tissue_id"].values.astype(np.int64), device=DEVICE)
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


class FastDualNbrAttnPool(nn.Module):
    """Fast Multi-Head Attention Pooling over Top-32 Drug + Top-32 Cell Schur Neighbors + RankGauss Query + Spline."""
    def __init__(self, n_q, n_sp, d_dim=96, dropout=0.38):
        super().__init__()
        self.drug_emb = nn.Embedding(P, 20)
        self.tis_emb = nn.Embedding(N_TIS, 10)
        nn.init.normal_(self.drug_emb.weight, 0, 0.03)
        nn.init.normal_(self.tis_emb.weight, 0, 0.03)
        self.in_scale = nn.Parameter(torch.ones(n_q))

        self.q_net = nn.Sequential(
            nn.Linear(n_q + 30, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(256, d_dim), nn.LayerNorm(d_dim), nn.SiLU()
        )
        # Lightweight token encoders (independent of query, then dot-product/bilinear cross-attention -> 10x faster!)
        self.d_enc = nn.Sequential(nn.Linear(10 + 20, d_dim), nn.LayerNorm(d_dim), nn.SiLU(), nn.Dropout(dropout * 0.5))
        self.c_enc = nn.Sequential(nn.Linear(9 + 10, d_dim), nn.LayerNorm(d_dim), nn.SiLU(), nn.Dropout(dropout * 0.5))
        self.d_qproj = nn.Linear(d_dim, d_dim * 4, bias=False)  # 4 attention heads
        self.c_qproj = nn.Linear(d_dim, d_dim * 4, bias=False)

        self.out = nn.Sequential(
            nn.Linear(d_dim * 3 + 8, 224), nn.LayerNorm(224), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(224, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(dropout * 0.5),
            nn.Linear(96, 1)
        )
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)
        self.spline = PerDrugSplineHead(P, n_sp)

    def forward(self, q, df, di, cf, ct, dd, cd, dq, tq, sp):
        B = q.shape[0]
        hq = self.q_net(torch.cat([q * self.in_scale.unsqueeze(0), self.drug_emb(dq), self.tis_emb(tq)], dim=1))  # (B, D)
        hd = self.d_enc(torch.cat([df, self.drug_emb(di)], dim=-1))  # (B, 32, D)
        hc = self.c_enc(torch.cat([cf, self.tis_emb(ct)], dim=-1))   # (B, 32, D)

        # Fast 4-head cross-attention logits via einsum (blazingly fast on RTX 5060!)
        qd = self.d_qproj(hq).view(B, 4, -1)  # (B, 4, D)
        qc = self.c_qproj(hq).view(B, 4, -1)
        ad_log = torch.einsum("bhd,bkd->bkh", qd, hd) / (hd.shape[-1] ** 0.5)
        ac_log = torch.einsum("bhd,bkd->bkh", qc, hc) / (hc.shape[-1] ** 0.5)
        wd = F.softmax(ad_log, dim=1)  # (B, 32, 4)
        wc = F.softmax(ac_log, dim=1)  # (B, 32, 4)

        pd_pool = (wd.mean(dim=-1, keepdim=True) * hd).sum(dim=1)
        pc_pool = (wc.mean(dim=-1, keepdim=True) * hc).sum(dim=1)
        d_jumps = (wd * dd.unsqueeze(-1)).sum(dim=1)  # (B, 4)
        c_jumps = (wc * cd.unsqueeze(-1)).sum(dim=1)  # (B, 4)

        h = torch.cat([hq, pd_pool, pc_pool, d_jumps, c_jumps], dim=1)
        return self.out(h).squeeze(1) + self.spline(dq, sp)


def run_fast_dual_attn(name, use_20f=True, epochs=18, batch_size=1024, lr=4e-4, wd=7e-2):
    t0 = time.time()
    f_arr = folds_20 if use_20f else folds_10
    K = 20 if use_20f else 10
    oof = np.zeros(len(y_tr), dtype=np.float64)
    val_kf = np.zeros(len(y_va), dtype=np.float64)
    best_eps = []

    for f in range(K):
        tr_idx = torch.tensor(np.where(f_arr != f)[0], device=DEVICE)
        va_idx = torch.tensor(np.where(f_arr == f)[0], device=DEVICE)
        va_m = f_arr == f
        n_tr = len(tr_idx)

        torch.manual_seed(303 + f * 29)
        np.random.seed(303 + f * 29)
        model = FastDualNbrAttnPool(Q_tr.shape[1], SP_tr.shape[1], d_dim=96, dropout=0.40).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)
        best_sc, best_ep, best_pva, best_st = 999.0, epochs, None, None
        ema_st = None
        no_imp = 0

        for ep in range(1, epochs + 1):
            model.train()
            perm = tr_idx[torch.randperm(n_tr, device=DEVICE)]
            for i0 in range(0, n_tr, batch_size):
                idx = perm[i0:i0 + batch_size]
                qn = Qt_tr[idx] + torch.randn_like(Qt_tr[idx]) * 0.07
                dfn = Dft_tr[idx] + torch.randn_like(Dft_tr[idx]) * 0.05
                cfn = Cft_tr[idx] + torch.randn_like(Cft_tr[idx]) * 0.05
                pred = model(qn, dfn, Dit_tr[idx], cfn, Ctt_tr[idx], Dd_tr[idx], Cd_tr[idx], Dq_tr[idx], Tq_tr[idx], Sp_tr[idx])
                loss = F.mse_loss(pred, Yr_tr[idx])
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
            sched.step()

            if ep >= 4:
                with torch.no_grad():
                    if ema_st is None: ema_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    else:
                        for k, v in model.state_dict().items(): ema_st[k].mul_(0.65).add_(v.detach(), alpha=0.35)

            if ep >= 5:
                cur_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
                if ema_st is not None: model.load_state_dict(ema_st)
                model.eval()
                with torch.no_grad():
                    pva = model(Qt_tr[va_idx], Dft_tr[va_idx], Dit_tr[va_idx], Cft_tr[va_idx], Ctt_tr[va_idx],
                                Dd_tr[va_idx], Cd_tr[va_idx], Dq_tr[va_idx], Tq_tr[va_idx], Sp_tr[va_idx]).cpu().numpy()
                    sc = rmse(y_tr[va_m], base_tr[va_m] + pva)
                    if sc < best_sc - 1e-5:
                        best_sc, best_ep, best_pva = sc, ep, pva
                        best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        no_imp = 0
                    else:
                        no_imp += 1
                model.load_state_dict(cur_st)
                if no_imp >= 4: break

        best_eps.append(best_ep)
        oof[va_m] = base_tr[va_m] + best_pva
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
        model.eval()
        with torch.no_grad():
            pv = []
            for j0 in range(0, len(y_va), 2048):
                pv.append(model(Qt_va[j0:j0+2048], Dft_va[j0:j0+2048], Dit_va[j0:j0+2048], Cft_va[j0:j0+2048], Ctt_va[j0:j0+2048],
                                Dd_va[j0:j0+2048], Cd_va[j0:j0+2048], Dq_va[j0:j0+2048], Tq_va[j0:j0+2048], Sp_va[j0:j0+2048]).cpu().numpy())
            val_kf += (base_va + np.concatenate(pv)) / float(K)

    print(f"  {name:26s} ({K:2d}F, ep~{int(np.median(best_eps)):2d}): OOF={rmse(y_tr, oof):.5f} | Valid={rmse(y_va, val_kf):.5f} ({time.time()-t0:.1f}s)", flush=True)
    save_preds(name, oof, val_kf, {"oof": rmse(y_tr, oof), "valid": rmse(y_va, val_kf)})


print("=== TRAINING FAST 20F DUAL-NEIGHBOR ATTENTION-POOL NEURAL NET (RTX 5060) ===", flush=True)
run_fast_dual_attn("v5_gpu_dual_nbr_attn_20f", use_20f=True, epochs=18, batch_size=1024, lr=4e-4, wd=7e-2)
