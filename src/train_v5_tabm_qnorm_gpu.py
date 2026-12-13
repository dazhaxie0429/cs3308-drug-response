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
from sklearn.preprocessing import QuantileTransformer
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.utils import load_data, get_known_cell_folds, rmse, save_preds

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE, flush=True)

data = load_data()
y_train = data["train"]["target"].values.astype(np.float64)
y_valid = data["valid"]["target"].values.astype(np.float64)
folds_10 = get_known_cell_folds(data["train"], n_splits=10, seed=42)
folds_20 = np.load(os.path.join(CACHE_DIR, "folds_20.npy"))

X_tr = pd.read_pickle(os.path.join(CACHE_DIR, "X_tr_v5_20f.pkl"))
X_va = pd.read_pickle(os.path.join(CACHE_DIR, "X_va_v5_20f.pkl"))
print(f"Loaded V5 20F Tables: X_tr={X_tr.shape}, X_va={X_va.shape}", flush=True)

cats = ["drug_id", "tissue_id"]
num_cols = [c for c in X_tr.columns if c not in cats]

# STRICTLY FIT QuantileTransformer (Rank-Gauss) ON X_tr ONLY (zero valid.csv leakage!)
t0_qt = time.time()
Xtr_raw = np.nan_to_num(X_tr[num_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
Xva_raw = np.nan_to_num(X_va[num_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=65000, random_state=42)
Xtr_qn = np.clip(qt.fit_transform(Xtr_raw), -5.0, 5.0).astype(np.float32)
Xva_qn = np.clip(qt.transform(Xva_raw), -5.0, 5.0).astype(np.float32)

# Also keep standardized raw values for key linear/metric columns (dual view: RankGauss + Linear Z!)
key_lin = [
    "m_gp3", "m_gp_wide", "m_gp_sharp", "m_gp_drug", "m_gp_cell", "m_gp3_2dkron",
    "irls_st4_p3", "irls_st2", "irls_asym", "cop4_mean_s085", "cop4_mean_2d", "cop4_med", "cop4_jensen",
    "m_stem", "m_stem_raw", "m_stem_nu8_cp165", "ckrig_pred", "ckrig_winsor_pred", "m_soft_impute", "m_om_krr",
    "m_dual_tf", "m_svr", "d_gp_cop4_s85", "d_gp_cop4_med", "d_gp_irls4", "d_gp_2dkron",
    "d_gp_drug", "d_gp_cell", "d_gp_dtf", "d_gp_svr", "d_gp_cem", "d_gp_stem",
    "d_stem_winsor", "d_krig_wmed", "d_ckrig_wmed", "d_ckrig_winsor",
    "top1_minus_gp", "krig_top1_minus_gp", "ckrig_top1_minus_gp",
    "k5min_minus_gp", "k5max_minus_gp", "gp_neg10", "gp_neg15", "gp_neg20", "gp_pos15",
    "gp_sq_signed", "bio_top5", "bio_top15", "rare_bio_sig1", "rare_bio_sum3",
    "tail_d_hit", "deep_d_hit", "tail_c_hit", "tail_dc_hit_prod", "cop4_p_neg15", "cop4_p_neg25",
    "nw2d_eloo_p4", "nw2d_eloo_p6", "nw2d_off_eloo_p4", "nw2d_omics_eloo_p4",
    "em_cond_std", "ckrig_cond_std", "tot_cond_std",
]
key_lin = [c for c in key_lin if c in num_cols]
key_idx = [num_cols.index(c) for c in key_lin]

G_tr_raw = np.clip(Xtr_raw[:, key_idx], -10.0, 10.0).astype(np.float32)
G_va_raw = np.clip(Xva_raw[:, key_idx], -10.0, 10.0).astype(np.float32)
mu_k = G_tr_raw.mean(0, keepdims=True); sd_k = G_tr_raw.std(0, keepdims=True) + 1e-6
K_tr_z = np.clip((G_tr_raw - mu_k) / sd_k, -8.0, 8.0)
K_va_z = np.clip((G_va_raw - mu_k) / sd_k, -8.0, 8.0)

# Dual-view neural input: ALL 269 Quantile-Normal features + 63 Linear-Z metric features!
Xtr_in = np.hstack([Xtr_qn, K_tr_z]).astype(np.float32)
Xva_in = np.hstack([Xva_qn, K_va_z]).astype(np.float32)
print(f"Prepared RankGauss + Linear-Z dual neural input: {Xtr_in.shape} ({time.time()-t0_qt:.1f}s)", flush=True)

X_tr_cat = np.column_stack([X_tr["drug_id"].values, X_tr["tissue_id"].values]).astype(np.int64)
X_va_cat = np.column_stack([X_va["drug_id"].values, X_va["tissue_id"].values]).astype(np.int64)
cat_cards = [int(max(X_tr_cat[:, j].max(), X_va_cat[:, j].max()) + 1) for j in range(2)]

KNOTS = np.array([-2.8, -2.2, -1.6, -1.0, -0.4, 0.4, 1.0, 1.8], dtype=np.float32)
def build_spline(v):
    fs = [np.ones_like(v), v]
    for k in KNOTS:
        fs.append(np.minimum(v - k, 0.0) if k < 0 else np.maximum(v - k, 0.0))
    return np.column_stack(fs).astype(np.float32)

Xn_tr_t = torch.tensor(Xtr_in, device=DEVICE); Xn_va_t = torch.tensor(Xva_in, device=DEVICE)
Xc_tr_t = torch.tensor(X_tr_cat, device=DEVICE); Xc_va_t = torch.tensor(X_va_cat, device=DEVICE)
Gr_tr_t = torch.tensor(G_tr_raw, device=DEVICE); Gr_va_t = torch.tensor(G_va_raw, device=DEVICE)


class PerDrugSplineHead(nn.Module):
    def __init__(self, n_drugs, n_sp):
        super().__init__()
        self.w_glob = nn.Parameter(torch.zeros(n_sp))
        self.w_drug = nn.Embedding(n_drugs, n_sp)
        nn.init.zeros_(self.w_drug.weight)

    def forward(self, d_idx, sp):
        return ((self.w_glob.unsqueeze(0) + self.w_drug(d_idx)) * sp).sum(dim=1)


class BatchEnsembleLinear(nn.Module):
    def __init__(self, in_f, out_f, k=24):
        super().__init__()
        self.linear = nn.Linear(in_f, out_f)
        self.r = nn.Parameter(torch.ones(k, in_f))
        self.s = nn.Parameter(torch.ones(k, out_f))
        nn.init.normal_(self.r, mean=1.0, std=0.14)
        nn.init.normal_(self.s, mean=1.0, std=0.14)

    def forward(self, x):
        return self.linear(x * self.r.unsqueeze(0)) * self.s.unsqueeze(0)


class TabMQNormV2(nn.Module):
    """ICLR 2025 TabM v2: Input Feature Scale + 24-Head Rank-1 BatchEnsemble + Drug x Tissue + Per-Drug Spline."""
    def __init__(self, n_in, cat_cards, n_gate, n_sp, k=24, hidden=288, dropout=0.38):
        super().__init__()
        self.k = k
        self.in_scale = nn.Parameter(torch.ones(n_in))
        self.d_emb = nn.Embedding(cat_cards[0], 24)
        self.t_emb = nn.Embedding(cat_cards[1], 12)
        nn.init.normal_(self.d_emb.weight, 0, 0.03)
        nn.init.normal_(self.t_emb.weight, 0, 0.03)
        self.dt_d = nn.Linear(24, 24); self.dt_t = nn.Linear(12, 24)
        in_d = n_in + 60
        self.l1 = BatchEnsembleLinear(in_d, hidden, k=k); self.n1 = nn.LayerNorm(hidden)
        self.l2 = BatchEnsembleLinear(hidden, hidden, k=k); self.n2 = nn.LayerNorm(hidden)
        self.l3 = BatchEnsembleLinear(hidden, hidden // 2, k=k); self.n3 = nn.LayerNorm(hidden // 2)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden // 2, 1)
        self.gate = nn.Linear(hidden // 2, n_gate)
        self.spline = PerDrugSplineHead(cat_cards[0], n_sp)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.gate.weight); nn.init.zeros_(self.gate.bias)

    def forward(self, xn, xc, gr, sp, return_all_heads=False):
        xs = xn * self.in_scale.unsqueeze(0)
        de, te = self.d_emb(xc[:, 0]), self.t_emb(xc[:, 1])
        dxt = F.silu(self.dt_d(de)) * F.silu(self.dt_t(te))
        x0 = torch.cat([xs, de, te, dxt], dim=1).unsqueeze(1).expand(-1, self.k, -1)
        h = self.drop(F.silu(self.n1(self.l1(x0))))
        h = h + self.drop(F.silu(self.n2(self.l2(h))))
        h = self.drop(F.silu(self.n3(self.l3(h))))
        ph = self.head(h).squeeze(-1) + 0.08 * (self.gate(h) * gr.unsqueeze(1)).sum(dim=-1) + self.spline(xc[:, 0], sp).unsqueeze(1)
        return ph if return_all_heads else ph.mean(dim=1)


class RealMLPQNorm(nn.Module):
    """NeurIPS 2024 RealMLP-inspired: Learned Input Scale + Mish + Parametric Skip + Per-Drug Spline."""
    def __init__(self, n_in, cat_cards, n_gate, n_sp, hidden=384, dropout=0.42):
        super().__init__()
        self.in_scale = nn.Parameter(torch.ones(n_in))
        self.d_emb = nn.Embedding(cat_cards[0], 28); self.t_emb = nn.Embedding(cat_cards[1], 14)
        nn.init.normal_(self.d_emb.weight, 0, 0.03); nn.init.normal_(self.t_emb.weight, 0, 0.03)
        self.dt_d = nn.Linear(28, 28); self.dt_t = nn.Linear(14, 28)
        in_d = n_in + 70
        self.fc1 = nn.Linear(in_d, hidden); self.n1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden); self.n2 = nn.LayerNorm(hidden)
        self.fc3 = nn.Linear(hidden, hidden // 2); self.n3 = nn.LayerNorm(hidden // 2)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden // 2, 1)
        self.gate = nn.Linear(hidden // 2, n_gate)
        self.spline = PerDrugSplineHead(cat_cards[0], n_sp)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.gate.weight); nn.init.zeros_(self.gate.bias)

    def forward(self, xn, xc, gr, sp, return_all_heads=False):
        xs = xn * self.in_scale.unsqueeze(0)
        de, te = self.d_emb(xc[:, 0]), self.t_emb(xc[:, 1])
        dxt = F.mish(self.dt_d(de)) * F.mish(self.dt_t(te))
        x0 = torch.cat([xs, de, te, dxt], dim=1)
        h = self.drop(F.mish(self.n1(self.fc1(x0))))
        h = h + self.drop(F.mish(self.n2(self.fc2(h))))
        h = self.drop(F.mish(self.n3(self.fc3(h))))
        return self.head(h).squeeze(1) + 0.08 * (self.gate(h) * gr).sum(dim=1) + self.spline(xc[:, 0], sp)


def train_qnorm_net(name, model_fn, base_tr, base_va, is_tabm=True, use_20f=True,
                    epochs=18, batch_size=512, lr=3.5e-4, wd=8e-2, noise_std=0.08, n_seeds=1, huber_w=0.0):
    if os.path.exists(os.path.join(PROJECT_DIR, "predictions", f"{name}.npz")):
        print(f"  [SKIP] {name} already saved!", flush=True)
        return
    t0 = time.time()
    res_t = torch.tensor((y_train - base_tr).astype(np.float32), device=DEVICE)
    Sp_tr_t = torch.tensor(build_spline(base_tr.astype(np.float32)), device=DEVICE)
    Sp_va_t = torch.tensor(build_spline(base_va.astype(np.float32)), device=DEVICE)
    f_arr = folds_20 if use_20f else folds_10
    K = 20 if use_20f else 10

    oof = np.zeros(len(y_train), dtype=np.float64)
    val_kf = np.zeros(len(y_valid), dtype=np.float64)
    best_eps = []

    for f in range(K):
        tr_idx = torch.tensor(np.where(f_arr != f)[0], device=DEVICE)
        va_idx = torch.tensor(np.where(f_arr == f)[0], device=DEVICE)
        va_m = f_arr == f
        n_tr = len(tr_idx)
        f_oof = np.zeros(va_m.sum(), dtype=np.float64)
        f_val = np.zeros(len(y_valid), dtype=np.float64)

        for s in range(n_seeds):
            torch.manual_seed(2026 + f * 31 + s * 107)
            np.random.seed(2026 + f * 31 + s * 107)
            model = model_fn().to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)
            best_sc, best_ep, best_pva, best_st = 999.0, epochs, None, None
            no_imp = 0

            # Track EMA of weights for smoother neural generalization!
            ema_st = None
            for ep in range(1, epochs + 1):
                model.train()
                perm = tr_idx[torch.randperm(n_tr, device=DEVICE)]
                for i0 in range(0, n_tr, batch_size):
                    idx = perm[i0:i0 + batch_size]
                    xn = Xn_tr_t[idx] + torch.randn_like(Xn_tr_t[idx]) * noise_std
                    yb = res_t[idx]
                    if is_tabm:
                        ph = model(xn, Xc_tr_t[idx], Gr_tr_t[idx], Sp_tr_t[idx], return_all_heads=True)
                        loss = F.mse_loss(ph, yb.unsqueeze(1).expand_as(ph))
                        if huber_w > 0:
                            loss = (1.0 - huber_w) * loss + huber_w * F.smooth_l1_loss(ph, yb.unsqueeze(1).expand_as(ph), beta=1.2)
                    else:
                        pred = model(xn, Xc_tr_t[idx], Gr_tr_t[idx], Sp_tr_t[idx])
                        loss = F.mse_loss(pred, yb)
                        if huber_w > 0:
                            loss = (1.0 - huber_w) * loss + huber_w * F.smooth_l1_loss(pred, yb, beta=1.2)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                    opt.step()
                sched.step()

                # Update EMA after epoch 4
                if ep >= 4:
                    with torch.no_grad():
                        if ema_st is None:
                            ema_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
                        else:
                            for k, v in model.state_dict().items():
                                ema_st[k].mul_(0.65).add_(v.detach(), alpha=0.35)

                if ep >= 5:
                    # Evaluate BOTH raw & EMA (pick cleaner EMA once active)
                    cur_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    if ema_st is not None:
                        model.load_state_dict(ema_st)
                    model.eval()
                    with torch.no_grad():
                        pva = model(Xn_tr_t[va_idx], Xc_tr_t[va_idx], Gr_tr_t[va_idx], Sp_tr_t[va_idx]).cpu().numpy()
                        sc = rmse(y_train[va_m], base_tr[va_m] + pva)
                        if sc < best_sc - 1e-5:
                            best_sc, best_ep, best_pva = sc, ep, pva
                            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                            no_imp = 0
                        else:
                            no_imp += 1
                    model.load_state_dict(cur_st)
                    if no_imp >= 4:
                        break

            best_eps.append(best_ep)
            f_oof += (base_tr[va_m] + best_pva) / n_seeds
            model.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
            model.eval()
            with torch.no_grad():
                pv = []
                for j0 in range(0, len(y_valid), 4096):
                    pv.append(model(Xn_va_t[j0:j0+4096], Xc_va_t[j0:j0+4096], Gr_va_t[j0:j0+4096], Sp_va_t[j0:j0+4096]).cpu().numpy())
                f_val += (base_va + np.concatenate(pv)) / n_seeds

        oof[va_m] = f_oof
        val_kf += f_val / float(K)

    print(f"  {name:26s} ({K:2d}F, ep~{int(np.median(best_eps)):2d}): OOF={rmse(y_train, oof):.5f} | Valid={rmse(y_valid, val_kf):.5f} ({time.time()-t0:.1f}s)", flush=True)
    save_preds(name, oof, val_kf, {"oof": rmse(y_train, oof), "valid": rmse(y_valid, val_kf)})


n_in, n_gate, n_sp = Xtr_in.shape[1], G_tr_raw.shape[1], len(KNOTS) + 2
gp_tr, gp_va = X_tr["m_gp3"].values.astype(np.float64), X_va["m_gp3"].values.astype(np.float64)
ir_tr, ir_va = X_tr["irls_st4_p3"].values.astype(np.float64), X_va["irls_st4_p3"].values.astype(np.float64)
bl_tr = 0.50 * ir_tr + 0.25 * X_tr["m_gp3_2dkron"].values.astype(np.float64) + 0.25 * X_tr["cop4_mean_s085"].values.astype(np.float64)
bl_va = 0.50 * ir_va + 0.25 * X_va["m_gp3_2dkron"].values.astype(np.float64) + 0.25 * X_va["cop4_mean_s085"].values.astype(np.float64)

print("\n=== TRAINING QUANTILE-NORMAL 20-FOLD TABM v2 & REALMLP CHAMPIONS (RTX 5060) ===", flush=True)
train_qnorm_net("v5_gpu_tabm_qnorm_20f",  lambda: TabMQNormV2(n_in, cat_cards, n_gate, n_sp, k=24, hidden=288, dropout=0.38), gp_tr, gp_va, is_tabm=True,  use_20f=True, epochs=18, lr=3.5e-4, wd=8e-2, n_seeds=1)
train_qnorm_net("v5_gpu_tabm_irls_20f",   lambda: TabMQNormV2(n_in, cat_cards, n_gate, n_sp, k=24, hidden=256, dropout=0.40), ir_tr, ir_va, is_tabm=True,  use_20f=True, epochs=18, lr=3.5e-4, wd=8e-2, n_seeds=1, huber_w=0.25)
train_qnorm_net("v5_gpu_tabm_blend_20f",  lambda: TabMQNormV2(n_in, cat_cards, n_gate, n_sp, k=24, hidden=288, dropout=0.38), bl_tr, bl_va, is_tabm=True,  use_20f=True, epochs=18, lr=3.5e-4, wd=8e-2, n_seeds=1)
train_qnorm_net("v5_gpu_realmlp_qnorm",   lambda: RealMLPQNorm(n_in, cat_cards, n_gate, n_sp, hidden=384, dropout=0.42),     gp_tr, gp_va, is_tabm=False, use_20f=True, epochs=18, lr=3.5e-4, wd=9e-2, n_seeds=1)
