import os
import sys
import time
import math
import warnings
warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
CACHE_DIR = os.path.join(PROJECT_DIR, "data_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.utils import load_data, get_known_cell_folds, rmse, save_preds

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE, flush=True)

data = load_data()
y_train = data["train"]["target"].values.astype(np.float32)
y_valid = data["valid"]["target"].values.astype(np.float32)
folds_10 = get_known_cell_folds(data["train"], n_splits=10, seed=42)

X_tr_df = pd.read_pickle(os.path.join(CACHE_DIR, "X_tr_v3.pkl"))
X_va_df = pd.read_pickle(os.path.join(CACHE_DIR, "X_va_v3.pkl"))

base_tr = X_tr_df["m_gp3"].values.astype(np.float32)
base_va = X_va_df["m_gp3"].values.astype(np.float32)
res_tr = (y_train - base_tr).astype(np.float32)

# Clean NO-cell_id categoricals!
cat_cols = ["drug_id", "tissue_id", "d_clus_28", "d_clus_60", "d_clus_100",
            "c_clus_28", "c_clus_60", "c_clus_100", "d_fp_clus_45", "c_om_clus_45"]
all_cat_drop = set(cat_cols + ["cell_id", "d_clus_12", "c_clus_12", "d_fp_clus_20", "c_om_clus_20",
                               "drug_x_tis", "dclus28_x_cell", "drug_x_cclus28"])
num_cols = [c for c in X_tr_df.columns if c not in all_cat_drop]

gate_cols = [
    "m_gp3", "m_gp_wide", "m_gp_sharp", "m_gp_drug", "m_gp_cell",
    "m_stem", "m_stem_raw", "m_dual_cem", "m_cop_gp", "m_om_krr", "m_dual_tf", "m_svr",
    "d_gp_cop", "d_stem_winsor", "d_krig_wmed", "top1_minus_gp", "krig_top1_minus_gp",
    "k5min_minus_gp", "k5max_minus_gp", "gp_neg10", "gp_neg15", "gp_neg20", "gp_pos15",
    "gp_sq_signed", "bio_top5", "bio_top15", "rare_bio_sig1", "rare_bio_sum3",
    "res_pow6_wm", "res_pow9_wm", "neg_k5_wm",
    "dcl28_minus_gp", "ccl28_minus_gp", "dcl100_minus_gp", "ccl100_minus_gp",
    "bicl28_minus_gp", "bicl60_minus_gp", "bicl100_minus_gp",
    "nw2d_eloo_p4", "nw2d_eloo_p6", "nw2d_off_eloo_p4", "nw2d_omics_eloo_p4",
    "nw2d_p6_minus_gp", "nw2d_p10_minus_gp", "nw2d_om_minus_gp",
]
gate_cols = [c for c in gate_cols if c in num_cols]
gate_idx = [num_cols.index(c) for c in gate_cols]

X_tr_num = np.nan_to_num(X_tr_df[num_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
X_va_num = np.nan_to_num(X_va_df[num_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
G_tr_raw = np.clip(X_tr_num[:, gate_idx], -10.0, 10.0).astype(np.float32)
G_va_raw = np.clip(X_va_num[:, gate_idx], -10.0, 10.0).astype(np.float32)

# Piecewise spline basis on m_gp3 for per-drug nonlinear tail calibration!
KNOTS = np.array([-2.5, -1.8, -1.2, -0.5, 0.5, 1.2, 2.0], dtype=np.float32)
def build_spline_basis(gp_v):
    # Negative hinges for knots < 0, positive hinges for knots > 0, plus linear gp_v and 1
    feats = [np.ones_like(gp_v), gp_v]
    for k in KNOTS:
        if k < 0:
            feats.append(np.minimum(gp_v - k, 0.0))
        else:
            feats.append(np.maximum(gp_v - k, 0.0))
    return np.column_stack(feats).astype(np.float32)

SP_tr = build_spline_basis(base_tr)
SP_va = build_spline_basis(base_va)

mu_n = X_tr_num.mean(axis=0, keepdims=True)
sd_n = X_tr_num.std(axis=0, keepdims=True) + 1e-6
X_tr_num = np.clip((X_tr_num - mu_n) / sd_n, -8.0, 8.0)
X_va_num = np.clip((X_va_num - mu_n) / sd_n, -8.0, 8.0)

X_tr_cat = np.zeros((len(y_train), len(cat_cols)), dtype=np.int64)
X_va_cat = np.zeros((len(y_valid), len(cat_cols)), dtype=np.int64)
cat_cards = []
for j, c in enumerate(cat_cols):
    tr_v = X_tr_df[c].values.astype(np.int64)
    va_v = X_va_df[c].values.astype(np.int64)
    mn = min(tr_v.min(), va_v.min())
    X_tr_cat[:, j] = tr_v - mn
    X_va_cat[:, j] = va_v - mn
    cat_cards.append(int(max(tr_v.max() - mn, va_v.max() - mn) + 1))

print(f"V3 GPU data: num={X_tr_num.shape}, cat={X_tr_cat.shape}, gate={G_tr_raw.shape}, spline={SP_tr.shape}", flush=True)

# Preload on GPU
Xn_tr_t = torch.tensor(X_tr_num, device=DEVICE)
Xc_tr_t = torch.tensor(X_tr_cat, device=DEVICE)
Gr_tr_t = torch.tensor(G_tr_raw, device=DEVICE)
Sp_tr_t = torch.tensor(SP_tr, device=DEVICE)
yr_tr_t = torch.tensor(res_tr, device=DEVICE)

Xn_va_t = torch.tensor(X_va_num, device=DEVICE)
Xc_va_t = torch.tensor(X_va_cat, device=DEVICE)
Gr_va_t = torch.tensor(G_va_raw, device=DEVICE)
Sp_va_t = torch.tensor(SP_va, device=DEVICE)


class PerDrugSplineHead(nn.Module):
    """Per-drug Empirical-Bayes piecewise tail spline + global spline."""
    def __init__(self, n_drugs, n_sp):
        super().__init__()
        self.w_glob = nn.Parameter(torch.zeros(n_sp))
        self.w_drug = nn.Embedding(n_drugs, n_sp)
        nn.init.zeros_(self.w_drug.weight)

    def forward(self, d_idx, sp_basis):
        w = self.w_glob.unsqueeze(0) + self.w_drug(d_idx)
        return (w * sp_basis).sum(dim=1)


class SwiGLUBlock(nn.Module):
    def __init__(self, dim, mult=1.5, dropout=0.35):
        super().__init__()
        h = int(dim * mult)
        self.norm = nn.LayerNorm(dim)
        self.w12 = nn.Linear(dim, 2 * h)
        self.drop = nn.Dropout(dropout)
        self.w3 = nn.Linear(h, dim)

    def forward(self, x):
        u, v = self.w12(self.norm(x)).chunk(2, dim=-1)
        return x + self.drop(self.w3(self.drop(F.silu(u) * v)))


# =====================================================================
# MODEL 1: V3 BILINEAR CO-CLUSTER PLR-SWIGLU RESNET + PER-DRUG SPLINE!
# =====================================================================
class V3BiclusterPLRNet(nn.Module):
    def __init__(self, n_num, cat_cards, n_gate, n_sp, d_model=256, dropout=0.35):
        super().__init__()
        # cats: [drug_id, tissue_id, d28, d60, d100, c28, c60, c100, dfp45, com45]
        emb_dims = [20, 10, 8, 12, 12, 8, 12, 12, 10, 10]
        self.embs = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(cat_cards, emb_dims)])
        for e in self.embs:
            nn.init.normal_(e.weight, 0, 0.03)
        self.emb_drop = nn.Dropout(dropout)

        # Explicit 2D Bilinear Co-Cluster Cross: Drug-side repr (x) Cell-side repr!
        d_tot = 20 + 8 + 12 + 12 + 10   # 62
        c_tot = 10 + 8 + 12 + 12 + 10   # 52
        self.d_bi = nn.Linear(d_tot, 48)
        self.c_bi = nn.Linear(c_tot, 48)

        # Fast compact PLR Periodic Embedding (n_freq=4 on all num)
        self.freq = nn.Parameter(torch.randn(n_num, 4) * 0.25)
        self.num_proj = nn.Sequential(
            nn.Linear(n_num * 9, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.fuse = nn.Sequential(
            nn.Linear(d_model + d_tot + c_tot + 48, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([SwiGLUBlock(d_model, mult=1.5, dropout=dropout) for _ in range(3)])
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.gate = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, n_gate))
        self.spline = PerDrugSplineHead(cat_cards[0], n_sp)
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.gate[-1].weight); nn.init.zeros_(self.gate[-1].bias)

    def forward(self, x_num, x_cat, g_raw, sp_b):
        es = [emb(x_cat[:, j]) for j, emb in enumerate(self.embs)]
        d_vec = self.emb_drop(torch.cat([es[0], es[2], es[3], es[4], es[8]], dim=1))
        c_vec = self.emb_drop(torch.cat([es[1], es[5], es[6], es[7], es[9]], dim=1))
        bi_2d = F.silu(self.d_bi(d_vec)) * F.silu(self.c_bi(c_vec))  # explicit 2D bicluster cross!

        ang = 2.0 * math.pi * x_num.unsqueeze(-1) * self.freq.unsqueeze(0)
        x_per = torch.cat([x_num.unsqueeze(-1), torch.sin(ang), torch.cos(ang)], dim=-1).flatten(1)
        h_num = self.num_proj(x_per)

        h = self.fuse(torch.cat([h_num, d_vec, c_vec, bi_2d], dim=1))
        for blk in self.blocks:
            h = blk(h)
        out = self.head(h).squeeze(1) + 0.1 * (self.gate(h) * g_raw).sum(dim=1) + self.spline(x_cat[:, 0], sp_b)
        return out


# =====================================================================
# MODEL 2: V3 CLEAN DCNv2 + 2D BILINEAR + PER-DRUG SPLINE!
# =====================================================================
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


class V3DCNv2Net(nn.Module):
    def __init__(self, n_num, cat_cards, n_gate, n_sp, d_proj=256, dropout=0.35):
        super().__init__()
        emb_dims = [20, 10, 8, 12, 12, 8, 12, 12, 10, 10]
        self.embs = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(cat_cards, emb_dims)])
        for e in self.embs:
            nn.init.normal_(e.weight, 0, 0.03)
        self.emb_drop = nn.Dropout(dropout)
        self.in_proj = nn.Sequential(nn.Linear(n_num + sum(emb_dims), d_proj), nn.LayerNorm(d_proj), nn.SiLU())
        self.cross = nn.ModuleList([CrossV2(d_proj, rank=48, drop=dropout * 0.6) for _ in range(3)])
        self.deep = nn.Sequential(
            nn.Linear(d_proj, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(dropout),
        )
        self.head = nn.Linear(d_proj + 128, 1)
        self.gate = nn.Linear(d_proj + 128, n_gate)
        self.spline = PerDrugSplineHead(cat_cards[0], n_sp)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.gate.weight); nn.init.zeros_(self.gate.bias)

    def forward(self, x_num, x_cat, g_raw, sp_b):
        ec = self.emb_drop(torch.cat([emb(x_cat[:, j]) for j, emb in enumerate(self.embs)], dim=1))
        x0 = self.in_proj(torch.cat([x_num, ec], dim=1))
        xc = x0
        for cl in self.cross:
            xc = cl(x0, xc)
        h = torch.cat([xc, self.deep(x0)], dim=1)
        return self.head(h).squeeze(1) + 0.1 * (self.gate(h) * g_raw).sum(dim=1) + self.spline(x_cat[:, 0], sp_b)


# =====================================================================
# MODEL 3: V3 CLEAN GROUPED FT-TRANSFORMER + PER-DRUG SPLINE!
# =====================================================================
class V3FTTransformer(nn.Module):
    def __init__(self, n_num, cat_cards, n_gate, n_sp, n_tokens=16, d_model=96, n_heads=4, dropout=0.30):
        super().__init__()
        self.splits = np.array_split(np.arange(n_num), n_tokens - 2)
        self.num_projs = nn.ModuleList([
            nn.Sequential(nn.Linear(len(idx), d_model), nn.LayerNorm(d_model), nn.SiLU())
            for idx in self.splits
        ])
        emb_dims = [20, 10, 8, 12, 12, 8, 12, 12, 10, 10]
        self.embs = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(cat_cards, emb_dims)])
        for e in self.embs:
            nn.init.normal_(e.weight, 0, 0.03)
        self.d_tok = nn.Sequential(nn.Dropout(dropout), nn.Linear(62, d_model), nn.LayerNorm(d_model))
        self.c_tok = nn.Sequential(nn.Dropout(dropout), nn.Linear(52, d_model), nn.LayerNorm(d_model))
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
                                         dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=3)
        self.head = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Linear(d_model * 2, 1))
        self.gate = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Linear(d_model * 2, n_gate))
        self.spline = PerDrugSplineHead(cat_cards[0], n_sp)
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.gate[-1].weight); nn.init.zeros_(self.gate[-1].bias)

    def forward(self, x_num, x_cat, g_raw, sp_b):
        B = x_num.shape[0]
        toks = [self.cls.expand(B, -1, -1)]
        for proj, idx in zip(self.num_projs, self.splits):
            toks.append(proj(x_num[:, idx]).unsqueeze(1))
        es = [emb(x_cat[:, j]) for j, emb in enumerate(self.embs)]
        toks.append(self.d_tok(torch.cat([es[0], es[2], es[3], es[4], es[8]], dim=1)).unsqueeze(1))
        toks.append(self.c_tok(torch.cat([es[1], es[5], es[6], es[7], es[9]], dim=1)).unsqueeze(1))
        H = self.encoder(torch.cat(toks, dim=1))
        hp = torch.cat([H[:, 0], H[:, 1:].mean(dim=1)], dim=1)
        return self.head(hp).squeeze(1) + 0.1 * (self.gate(hp) * g_raw).sum(dim=1) + self.spline(x_cat[:, 0], sp_b)


def train_v3_gpu(name, model_fn, epochs=35, batch_size=1024, lr=8e-4, wd=5e-2, noise_std=0.06, n_seeds=2):
    """
    Clean 10-fold x multi-seed bagged GPU training!
    No broken full-train cosine mismatch: 10 folds x 2 seeds = 20 bagged neural networks!
    """
    t0 = time.time()
    oof = np.zeros(len(y_train), dtype=np.float64)
    val_10f = np.zeros(len(y_valid), dtype=np.float64)
    best_eps = []

    for f in range(10):
        tr_idx = torch.tensor(np.where(folds_10 != f)[0], device=DEVICE)
        va_idx = torch.tensor(np.where(folds_10 == f)[0], device=DEVICE)
        va_m = folds_10 == f
        n_tr = len(tr_idx)
        fold_oof = np.zeros(va_m.sum(), dtype=np.float64)
        fold_val = np.zeros(len(y_valid), dtype=np.float64)

        for s in range(n_seeds):
            torch.manual_seed(42 + f * 17 + s * 101)
            np.random.seed(42 + f * 17 + s * 101)
            model = model_fn().to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

            best_sc = 999.0
            best_ep = epochs
            best_pva = None
            best_state = None
            for ep in range(1, epochs + 1):
                model.train()
                perm = tr_idx[torch.randperm(n_tr, device=DEVICE)]
                for i0 in range(0, n_tr, batch_size):
                    idx = perm[i0:i0 + batch_size]
                    xn = Xn_tr_t[idx] + torch.randn_like(Xn_tr_t[idx]) * noise_std
                    pred = model(xn, Xc_tr_t[idx], Gr_tr_t[idx], Sp_tr_t[idx])
                    loss = F.mse_loss(pred, yr_tr_t[idx])
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= 6 and (ep % 2 == 0 or ep == epochs):
                    model.eval()
                    with torch.no_grad():
                        pva = model(Xn_tr_t[va_idx], Xc_tr_t[va_idx], Gr_tr_t[va_idx], Sp_tr_t[va_idx]).cpu().numpy()
                        sc = rmse(y_train[va_m], base_tr[va_m] + pva)
                        if sc < best_sc:
                            best_sc = sc
                            best_ep = ep
                            best_pva = pva
                            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            best_eps.append(best_ep)
            fold_oof += (base_tr[va_m] + best_pva) / n_seeds
            model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
            model.eval()
            with torch.no_grad():
                pv = []
                for j0 in range(0, len(y_valid), 4096):
                    pv.append(model(Xn_va_t[j0:j0+4096], Xc_va_t[j0:j0+4096], Gr_va_t[j0:j0+4096], Sp_va_t[j0:j0+4096]).cpu().numpy())
                fold_val += (base_va + np.concatenate(pv)) / n_seeds

        oof[va_m] = fold_oof
        val_10f += fold_val / 10.0

    print(f"  {name:24s} (ep~{int(np.median(best_eps)):2d}): 10F OOF={rmse(y_train, oof):.5f} | Valid(10Fx{n_seeds}s)={rmse(y_valid, val_10f):.5f} ({time.time()-t0:.1f}s)", flush=True)
    save_preds(name, oof, val_10f, {"oof": rmse(y_train, oof), "valid": rmse(y_valid, val_10f)})
    return oof, val_10f


print("\n=== V3 CLEAN GPU DEEP LEARNING SUITE (NO cell_id + 2D BILINEAR + PER-DRUG SPLINE!) ===", flush=True)
n_num, n_gate, n_sp = X_tr_num.shape[1], G_tr_raw.shape[1], SP_tr.shape[1]

o1, v1 = train_v3_gpu("v3_gpu_bicluster_plr", lambda: V3BiclusterPLRNet(n_num, cat_cards, n_gate, n_sp, d_model=256, dropout=0.38),
                      epochs=36, batch_size=1024, lr=8e-4, wd=5e-2, noise_std=0.06, n_seeds=2)
o2, v2 = train_v3_gpu("v3_gpu_dcnv2_nocell",  lambda: V3DCNv2Net(n_num, cat_cards, n_gate, n_sp, d_proj=256, dropout=0.38),
                      epochs=36, batch_size=1024, lr=8e-4, wd=5e-2, noise_std=0.06, n_seeds=2)
o3, v3 = train_v3_gpu("v3_gpu_ft_nocell",     lambda: V3FTTransformer(n_num, cat_cards, n_gate, n_sp, n_tokens=16, d_model=96, n_heads=4, dropout=0.32),
                      epochs=36, batch_size=1024, lr=9e-4, wd=4e-2, noise_std=0.05, n_seeds=2)

print(f"\nEqual blend of 3 V3 GPU Deep Nets: 10F OOF={rmse(y_train, (o1+o2+o3)/3):.5f} | Valid={rmse(y_valid, (v1+v2+v3)/3):.5f}", flush=True)
