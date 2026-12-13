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
import xgboost as xgb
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
print(f"Loaded V5 20-Fold Master Tables: X_tr={X_tr.shape}, X_va={X_va.shape}", flush=True)

bases = {
    "gp3":    (X_tr["m_gp3"].values.astype(np.float64), X_va["m_gp3"].values.astype(np.float64)),
    "irls4":  (X_tr["irls_st4_p3"].values.astype(np.float64), X_va["irls_st4_p3"].values.astype(np.float64)),
    "blend":  (
        0.50 * X_tr["irls_st4_p3"].values.astype(np.float64) + 0.25 * X_tr["m_gp3_2dkron"].values.astype(np.float64) + 0.25 * X_tr["cop4_mean_s085"].values.astype(np.float64),
        0.50 * X_va["irls_st4_p3"].values.astype(np.float64) + 0.25 * X_va["m_gp3_2dkron"].values.astype(np.float64) + 0.25 * X_va["cop4_mean_s085"].values.astype(np.float64),
    ),
}

cols = list(X_tr.columns)
cats = ["drug_id", "tissue_id"]


# =====================================================================
# PART 1: V5 GPU DEEP LEARNING CHAMPIONS FIRST (FAST EARLY-STOPPED!)
# =====================================================================
print("\n=== PART 1: V5 GPU DEEP LEARNING CHAMPIONS (TABM + DCNv2 + SWIGLU + FT-TRANS) ===", flush=True)
base_tr, base_va = bases["gp3"]
res_tr = y_train - base_tr

num_cols = [c for c in cols if c not in cats]
gate_cols = [
    "m_gp3", "m_gp_wide", "m_gp_sharp", "m_gp_drug", "m_gp_cell", "m_gp3_2dkron",
    "irls_st4_p3", "irls_st2", "irls_asym", "cop4_mean_s085", "cop4_mean_2d", "cop4_med", "cop4_jensen",
    "m_stem", "m_stem_raw", "m_stem_nu8_cp165", "ckrig_pred", "ckrig_winsor_pred", "m_soft_impute", "m_om_krr",
    "m_dual_tf", "m_svr", "d_gp_cop4_s85", "d_gp_irls4", "d_gp_2dkron",
    "d_stem_winsor", "d_krig_wmed", "d_ckrig_wmed", "d_ckrig_winsor",
    "top1_minus_gp", "krig_top1_minus_gp", "ckrig_top1_minus_gp",
    "k5min_minus_gp", "k5max_minus_gp", "gp_neg10", "gp_neg15", "gp_neg20", "gp_pos15",
    "gp_sq_signed", "bio_top5", "bio_top15", "rare_bio_sig1", "rare_bio_sum3",
    "tail_d_hit", "deep_d_hit", "tail_c_hit", "tail_dc_hit_prod", "cop4_p_neg15", "cop4_p_neg25",
    "nw2d_eloo_p4", "nw2d_eloo_p6", "nw2d_off_eloo_p4", "nw2d_omics_eloo_p4",
]
gate_cols = [c for c in gate_cols if c in num_cols]
gate_idx = [num_cols.index(c) for c in gate_cols]

X_tr_num = np.nan_to_num(X_tr[num_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
X_va_num = np.nan_to_num(X_va[num_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
G_tr_raw = np.clip(X_tr_num[:, gate_idx], -10.0, 10.0).astype(np.float32)
G_va_raw = np.clip(X_va_num[:, gate_idx], -10.0, 10.0).astype(np.float32)

# Quantile-safe robust standardization strictly from X_tr!
mu_n = X_tr_num.mean(0, keepdims=True)
sd_n = X_tr_num.std(0, keepdims=True) + 1e-6
X_tr_num = np.clip((X_tr_num - mu_n) / sd_n, -8.0, 8.0)
X_va_num = np.clip((X_va_num - mu_n) / sd_n, -8.0, 8.0)

KNOTS = np.array([-2.5, -1.8, -1.2, -0.5, 0.5, 1.2, 2.0], dtype=np.float32)
def build_spline(v):
    fs = [np.ones_like(v), v]
    for k in KNOTS:
        fs.append(np.minimum(v - k, 0.0) if k < 0 else np.maximum(v - k, 0.0))
    return np.column_stack(fs).astype(np.float32)

SP_tr = build_spline(base_tr.astype(np.float32))
SP_va = build_spline(base_va.astype(np.float32))

X_tr_cat = np.column_stack([X_tr["drug_id"].values, X_tr["tissue_id"].values]).astype(np.int64)
X_va_cat = np.column_stack([X_va["drug_id"].values, X_va["tissue_id"].values]).astype(np.int64)
cat_cards = [int(max(X_tr_cat[:, j].max(), X_va_cat[:, j].max()) + 1) for j in range(2)]

Xn_tr_t = torch.tensor(X_tr_num, device=DEVICE); Xn_va_t = torch.tensor(X_va_num, device=DEVICE)
Xc_tr_t = torch.tensor(X_tr_cat, device=DEVICE); Xc_va_t = torch.tensor(X_va_cat, device=DEVICE)
Gr_tr_t = torch.tensor(G_tr_raw, device=DEVICE); Gr_va_t = torch.tensor(G_va_raw, device=DEVICE)
Sp_tr_t = torch.tensor(SP_tr, device=DEVICE);    Sp_va_t = torch.tensor(SP_va, device=DEVICE)
Yr_tr_t = torch.tensor(res_tr.astype(np.float32), device=DEVICE)


class PerDrugSplineHead(nn.Module):
    def __init__(self, n_drugs, n_sp):
        super().__init__()
        self.w_glob = nn.Parameter(torch.zeros(n_sp))
        self.w_drug = nn.Embedding(n_drugs, n_sp)
        nn.init.zeros_(self.w_drug.weight)

    def forward(self, d_idx, sp):
        return ((self.w_glob.unsqueeze(0) + self.w_drug(d_idx)) * sp).sum(dim=1)


class BatchEnsembleLinear(nn.Module):
    """TabM Rank-1 BatchEnsemble Linear Layer (K parallel sub-networks sharing W!)."""
    def __init__(self, in_f, out_f, k=16):
        super().__init__()
        self.linear = nn.Linear(in_f, out_f)
        self.r = nn.Parameter(torch.ones(k, in_f))
        self.s = nn.Parameter(torch.ones(k, out_f))
        nn.init.normal_(self.r, mean=1.0, std=0.12)
        nn.init.normal_(self.s, mean=1.0, std=0.12)

    def forward(self, x):
        # x: (B, K, in_f)
        h = self.linear(x * self.r.unsqueeze(0))
        return h * self.s.unsqueeze(0)


class V5TabMSplineNet(nn.Module):
    """ICLR 2025 TabM (16-Head BatchEnsemble MLP + Drug x Tissue + Per-Drug Tail Spline + Gate)."""
    def __init__(self, n_num, cat_cards, n_gate, n_sp, k=16, hidden=256, dropout=0.35):
        super().__init__()
        self.k = k
        self.d_emb = nn.Embedding(cat_cards[0], 24)
        self.t_emb = nn.Embedding(cat_cards[1], 12)
        nn.init.normal_(self.d_emb.weight, 0, 0.03)
        nn.init.normal_(self.t_emb.weight, 0, 0.03)
        self.dt_d = nn.Linear(24, 24); self.dt_t = nn.Linear(12, 24)
        in_d = n_num + 60
        self.l1 = BatchEnsembleLinear(in_d, hidden, k=k)
        self.n1 = nn.LayerNorm(hidden)
        self.l2 = BatchEnsembleLinear(hidden, hidden, k=k)
        self.n2 = nn.LayerNorm(hidden)
        self.l3 = BatchEnsembleLinear(hidden, hidden // 2, k=k)
        self.n3 = nn.LayerNorm(hidden // 2)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden // 2, 1)
        self.gate = nn.Linear(hidden // 2, n_gate)
        self.spline = PerDrugSplineHead(cat_cards[0], n_sp)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.gate.weight); nn.init.zeros_(self.gate.bias)

    def forward(self, xn, xc, gr, sp, return_all_heads=False):
        de, te = self.d_emb(xc[:, 0]), self.t_emb(xc[:, 1])
        dxt = F.silu(self.dt_d(de)) * F.silu(self.dt_t(te))
        x0 = torch.cat([xn, de, te, dxt], dim=1).unsqueeze(1).expand(-1, self.k, -1)  # (B, K, in_d)
        h = self.drop(F.silu(self.n1(self.l1(x0))))
        h = h + self.drop(F.silu(self.n2(self.l2(h))))
        h = self.drop(F.silu(self.n3(self.l3(h))))
        # Per-head predictions (B, K)
        p_heads = self.head(h).squeeze(-1) + 0.1 * (self.gate(h) * gr.unsqueeze(1)).sum(dim=-1) + self.spline(xc[:, 0], sp).unsqueeze(1)
        if return_all_heads:
            return p_heads
        return p_heads.mean(dim=1)


class CrossV2(nn.Module):
    def __init__(self, dim, rank=48, drop=0.25):
        super().__init__()
        self.u = nn.Linear(dim, rank, bias=False)
        self.v = nn.Linear(rank, dim, bias=True)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(drop)
        nn.init.normal_(self.u.weight, 0, 0.02); nn.init.normal_(self.v.weight, 0, 0.02); nn.init.zeros_(self.v.bias)

    def forward(self, x0, xl):
        return self.norm(xl + self.drop(x0 * self.v(F.silu(self.u(xl)))))


class V5DCNv2Spline(nn.Module):
    def __init__(self, n_num, cat_cards, n_gate, n_sp, d_proj=256, dropout=0.38):
        super().__init__()
        self.d_emb = nn.Embedding(cat_cards[0], 24); self.t_emb = nn.Embedding(cat_cards[1], 12)
        nn.init.normal_(self.d_emb.weight, 0, 0.03); nn.init.normal_(self.t_emb.weight, 0, 0.03)
        self.in_proj = nn.Sequential(nn.Linear(n_num + 36, d_proj), nn.LayerNorm(d_proj), nn.SiLU(), nn.Dropout(dropout * 0.5))
        self.cross = nn.ModuleList([CrossV2(d_proj, rank=48, drop=dropout * 0.6) for _ in range(3)])
        self.deep = nn.Sequential(
            nn.Linear(d_proj, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(dropout),
        )
        self.head = nn.Linear(d_proj + 128, 1); self.gate = nn.Linear(d_proj + 128, n_gate)
        self.spline = PerDrugSplineHead(cat_cards[0], n_sp)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.gate.weight); nn.init.zeros_(self.gate.bias)

    def forward(self, xn, xc, gr, sp, return_all_heads=False):
        x0 = self.in_proj(torch.cat([xn, self.d_emb(xc[:, 0]), self.t_emb(xc[:, 1])], dim=1))
        xc_h = x0
        for cl in self.cross: xc_h = cl(x0, xc_h)
        h = torch.cat([xc_h, self.deep(x0)], dim=1)
        return self.head(h).squeeze(1) + 0.1 * (self.gate(h) * gr).sum(dim=1) + self.spline(xc[:, 0], sp)


class SwiGLUBlock(nn.Module):
    def __init__(self, dim, mult=1.5, dropout=0.38):
        super().__init__()
        h = int(dim * mult)
        self.norm = nn.LayerNorm(dim); self.w12 = nn.Linear(dim, 2 * h); self.drop = nn.Dropout(dropout); self.w3 = nn.Linear(h, dim)

    def forward(self, x):
        u, v = self.w12(self.norm(x)).chunk(2, dim=-1)
        return x + self.drop(self.w3(self.drop(F.silu(u) * v)))


class V5SwiGLUSpline(nn.Module):
    def __init__(self, n_num, cat_cards, n_gate, n_sp, d_model=256, dropout=0.38):
        super().__init__()
        self.d_emb = nn.Embedding(cat_cards[0], 24); self.t_emb = nn.Embedding(cat_cards[1], 12)
        nn.init.normal_(self.d_emb.weight, 0, 0.03); nn.init.normal_(self.t_emb.weight, 0, 0.03)
        self.dt_d = nn.Linear(24, 24); self.dt_t = nn.Linear(12, 24)
        self.in_p = nn.Sequential(nn.Linear(n_num + 60, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Dropout(dropout * 0.6))
        self.blocks = nn.ModuleList([SwiGLUBlock(d_model, mult=1.5, dropout=dropout) for _ in range(3)])
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.gate = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, n_gate))
        self.spline = PerDrugSplineHead(cat_cards[0], n_sp)
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.gate[-1].weight); nn.init.zeros_(self.gate[-1].bias)

    def forward(self, xn, xc, gr, sp, return_all_heads=False):
        de, te = self.d_emb(xc[:, 0]), self.t_emb(xc[:, 1])
        dxt = F.silu(self.dt_d(de)) * F.silu(self.dt_t(te))
        h = self.in_p(torch.cat([xn, de, te, dxt], dim=1))
        for b in self.blocks: h = b(h)
        return self.head(h).squeeze(1) + 0.1 * (self.gate(h) * gr).sum(dim=1) + self.spline(xc[:, 0], sp)


class V5FTTransformer(nn.Module):
    def __init__(self, n_num, cat_cards, n_gate, n_sp, n_tokens=16, d_model=96, n_heads=4, dropout=0.32):
        super().__init__()
        self.splits = np.array_split(np.arange(n_num), n_tokens - 2)
        self.num_projs = nn.ModuleList([nn.Sequential(nn.Linear(len(idx), d_model), nn.LayerNorm(d_model), nn.SiLU()) for idx in self.splits])
        self.d_emb = nn.Embedding(cat_cards[0], d_model); self.t_emb = nn.Embedding(cat_cards[1], d_model)
        nn.init.normal_(self.d_emb.weight, 0, 0.03); nn.init.normal_(self.t_emb.weight, 0, 0.03)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
                                         dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=3)
        self.head = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Linear(d_model * 2, 1))
        self.gate = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Linear(d_model * 2, n_gate))
        self.spline = PerDrugSplineHead(cat_cards[0], n_sp)
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.gate[-1].weight); nn.init.zeros_(self.gate[-1].bias)

    def forward(self, xn, xc, gr, sp, return_all_heads=False):
        B = xn.shape[0]
        toks = [self.cls.expand(B, -1, -1)]
        for proj, idx in zip(self.num_projs, self.splits):
            toks.append(proj(xn[:, idx]).unsqueeze(1))
        toks.append(self.d_emb(xc[:, 0]).unsqueeze(1))
        toks.append(self.t_emb(xc[:, 1]).unsqueeze(1))
        H = self.encoder(torch.cat(toks, dim=1))
        hp = torch.cat([H[:, 0], H[:, 1:].mean(dim=1)], dim=1)
        return self.head(hp).squeeze(1) + 0.1 * (self.gate(hp) * gr).sum(dim=1) + self.spline(xc[:, 0], sp)


def is_saved(name):
    return os.path.exists(os.path.join(PROJECT_DIR, "predictions", f"{name}.npz"))


def train_gpu_nn_v5(name, model_fn, is_tabm=False, epochs=24, batch_size=1024, lr=6e-4, wd=6e-2, noise_std=0.07, n_seeds=2):
    if is_saved(name):
        print(f"  [SKIP] {name:24s} already saved!", flush=True)
        return None, None
    t0 = time.time()
    oof = np.zeros(len(y_train), dtype=np.float64)
    val_10f = np.zeros(len(y_valid), dtype=np.float64)
    best_eps = []

    for f in range(10):
        tr_idx = torch.tensor(np.where(folds_10 != f)[0], device=DEVICE)
        va_idx = torch.tensor(np.where(folds_10 == f)[0], device=DEVICE)
        va_m = folds_10 == f
        n_tr = len(tr_idx)
        f_oof = np.zeros(va_m.sum(), dtype=np.float64)
        f_val = np.zeros(len(y_valid), dtype=np.float64)

        for s in range(n_seeds):
            torch.manual_seed(42 + f * 19 + s * 103)
            np.random.seed(42 + f * 19 + s * 103)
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
                    xn = Xn_tr_t[idx] + torch.randn_like(Xn_tr_t[idx]) * noise_std
                    yb = Yr_tr_t[idx]
                    if is_tabm:
                        ph = model(xn, Xc_tr_t[idx], Gr_tr_t[idx], Sp_tr_t[idx], return_all_heads=True)
                        loss = F.mse_loss(ph, yb.unsqueeze(1).expand_as(ph))
                    else:
                        pred = model(xn, Xc_tr_t[idx], Gr_tr_t[idx], Sp_tr_t[idx])
                        loss = F.mse_loss(pred, yb)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= 4 and (ep % 2 == 0 or ep == epochs):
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
        val_10f += f_val / 10.0

    print(f"  {name:24s} (ep~{int(np.median(best_eps)):2d}): OOF={rmse(y_train, oof):.5f} | Valid(10Fx{n_seeds}s)={rmse(y_valid, val_10f):.5f} ({time.time()-t0:.1f}s)", flush=True)
    save_preds(name, oof, val_10f, {"oof": rmse(y_train, oof), "valid": rmse(y_valid, val_10f)})
    return oof, val_10f


n_num, n_gate, n_sp = X_tr_num.shape[1], G_tr_raw.shape[1], SP_tr.shape[1]
train_gpu_nn_v5("v5_gpu_tabm_spline",   lambda: V5TabMSplineNet(n_num, cat_cards, n_gate, n_sp, k=16, hidden=256, dropout=0.35), is_tabm=True,  epochs=24, lr=7e-4, wd=6e-2, n_seeds=2)
train_gpu_nn_v5("v5_gpu_dcnv2_spline",  lambda: V5DCNv2Spline(n_num, cat_cards, n_gate, n_sp, d_proj=256, dropout=0.40),       is_tabm=False, epochs=24, lr=6e-4, wd=6e-2, n_seeds=2)
train_gpu_nn_v5("v5_gpu_swiglu_spline", lambda: V5SwiGLUSpline(n_num, cat_cards, n_gate, n_sp, d_model=256, dropout=0.40),     is_tabm=False, epochs=24, lr=6e-4, wd=6e-2, n_seeds=2)
train_gpu_nn_v5("v5_gpu_ft_trans",      lambda: V5FTTransformer(n_num, cat_cards, n_gate, n_sp, n_tokens=16, d_model=96, n_heads=4, dropout=0.34), is_tabm=False, epochs=24, lr=7e-4, wd=5e-2, n_seeds=2)


# =====================================================================
# PART 2: V5 GPU XGBOOST CHAMPIONS (20-FOLD & MULTI-BASE!)
# =====================================================================
print("\n=== PART 2: V5 GPU XGBOOST CHAMPIONS (RTX 5060) ===", flush=True)
Xtr_x = X_tr.copy(); Xva_x = X_va.copy()
for c in cats:
    Xtr_x[c] = Xtr_x[c].astype("category")
    Xva_x[c] = Xva_x[c].astype("category")


def run_xgb_v5(name, base_key="gp3", max_depth=5, min_child=60, colsample=0.36, l2=26.0, l1=5.0,
               lr=0.015, obj="reg:squarederror", use_20f=False):
    if is_saved(name):
        print(f"  [SKIP] {name:24s} already saved!", flush=True)
        return None, None
    t0 = time.time()
    b_tr, b_va = bases[base_key]
    target = y_train - b_tr
    f_arr = folds_20 if use_20f else folds_10
    K = 20 if use_20f else 10

    oof = np.zeros(len(y_train), dtype=np.float64)
    val_kf = np.zeros(len(y_valid), dtype=np.float64)
    best_its = []
    for f in range(K):
        tr_m, va_m = f_arr != f, f_arr == f
        m = xgb.XGBRegressor(
            objective=obj, n_estimators=4500, learning_rate=lr, max_depth=max_depth,
            min_child_weight=min_child, subsample=0.78, colsample_bytree=colsample, colsample_bylevel=0.7,
            reg_alpha=l1, reg_lambda=l2, tree_method="hist", device="cuda",
            enable_categorical=True, max_cat_to_onehot=4, max_cat_threshold=32,
            early_stopping_rounds=100, random_state=42 + f, eval_metric="rmse"
        )
        m.fit(Xtr_x[tr_m], target[tr_m], eval_set=[(Xtr_x[va_m], target[va_m])], verbose=False)
        best_its.append(m.best_iteration)
        oof[va_m] = b_tr[va_m] + m.predict(Xtr_x[va_m])
        val_kf += (b_va + m.predict(Xva_x)) / float(K)

    med_it = max(50, int(np.median(best_its) * 1.05))
    val_full = np.zeros(len(y_valid), dtype=np.float64)
    for s in range(2):
        mf = xgb.XGBRegressor(
            objective=obj, n_estimators=med_it, learning_rate=lr, max_depth=max_depth,
            min_child_weight=min_child, subsample=0.78, colsample_bytree=colsample, colsample_bylevel=0.7,
            reg_alpha=l1, reg_lambda=l2, tree_method="hist", device="cuda",
            enable_categorical=True, max_cat_to_onehot=4, max_cat_threshold=32,
            random_state=800 + s
        )
        mf.fit(Xtr_x, target, verbose=False)
        val_full += (b_va + mf.predict(Xva_x)) / 2.0

    val_mix = 0.75 * val_kf + 0.25 * val_full
    print(f"  {name:24s} ({K:2d}F, it~{med_it:4d}): OOF={rmse(y_train, oof):.5f} | Val(KF)={rmse(y_valid, val_kf):.5f} | Val(Full)={rmse(y_valid, val_full):.5f} | Val(Mix)={rmse(y_valid, val_mix):.5f} ({time.time()-t0:.1f}s)", flush=True)
    save_preds(name, oof, val_mix, {"oof": rmse(y_train, oof), "valid": rmse(y_valid, val_mix), "val_kf": rmse(y_valid, val_kf), "val_full": rmse(y_valid, val_full)})
    return oof, val_mix


run_xgb_v5("v5_xgb_d5_20f",     base_key="gp3",   max_depth=5, min_child=60, colsample=0.36, l2=26.0, l1=5.0, lr=0.015, use_20f=True)
run_xgb_v5("v5_xgb_d6_irls",    base_key="irls4", max_depth=6, min_child=80, colsample=0.32, l2=36.0, l1=7.0, lr=0.014, use_20f=False)
run_xgb_v5("v5_xgb_d5_blendb",  base_key="blend", max_depth=5, min_child=60, colsample=0.36, l2=26.0, l1=5.0, lr=0.015, use_20f=False)
run_xgb_v5("v5_xgb_d4_20f",     base_key="gp3",   max_depth=4, min_child=50, colsample=0.42, l2=20.0, l1=4.0, lr=0.018, use_20f=True)
run_xgb_v5("v5_xgb_huber",      base_key="gp3",   max_depth=5, min_child=60, colsample=0.36, l2=26.0, l1=5.0, lr=0.018, obj="reg:pseudohubererror", use_20f=False)
