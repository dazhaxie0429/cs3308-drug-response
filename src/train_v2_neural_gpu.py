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
train = data["train"]
valid = data["valid"]
y_train = train["target"].values.astype(np.float32)
y_valid = valid["target"].values.astype(np.float32)
folds_10 = get_known_cell_folds(train, n_splits=10, seed=42)

X_tr_df = pd.read_pickle(os.path.join(CACHE_DIR, "X_tr_10f.pkl"))
X_va_df = pd.read_pickle(os.path.join(CACHE_DIR, "X_va_10f.pkl"))

base_tr = X_tr_df["m_gp3"].values.astype(np.float32)
base_va = X_va_df["m_gp3"].values.astype(np.float32)
res_tr = (y_train - base_tr).astype(np.float32)

# Categorical columns & cardinalities
cat_cols = ["drug_id", "cell_id", "tissue_id", "d_clus_12", "d_clus_28", "d_clus_60",
            "c_clus_12", "c_clus_28", "c_clus_60"]
skip_cols = set(cat_cols + ["drug_x_tis", "dclus28_x_cell", "drug_x_cclus28"])
num_cols = [c for c in X_tr_df.columns if c not in skip_cols]

# Key gating basis columns (for explicit drug/cell-conditioned linear+tail gating head!)
gate_cols = [
    "m_gp3", "m_gp_wide", "m_gp_sharp", "m_gp_drug", "m_gp_cell",
    "m_stem", "m_stem_raw", "m_dual_cem", "m_cop_gp", "m_om_krr", "m_dual_tf", "m_svr",
    "d_gp_cop", "d_stem_winsor", "d_krig_wmed", "top1_minus_gp", "krig_top1_minus_gp",
    "k5min_minus_gp", "k5max_minus_gp", "gp_neg10", "gp_neg15", "gp_neg20", "gp_pos15",
    "gp_sq_signed", "bio_top5", "bio_top15", "res_pow6_wm", "res_pow9_wm", "neg_k5_wm",
    "dcl28_minus_gp", "ccl28_minus_gp",
]
gate_cols = [c for c in gate_cols if c in num_cols]
gate_idx = [num_cols.index(c) for c in gate_cols]

# Clean & standardize numericals strictly using train statistics!
X_tr_num = np.nan_to_num(X_tr_df[num_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
X_va_num = np.nan_to_num(X_va_df[num_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
# Raw gating basis (unstandardized so linear combinations preserve scale!)
G_tr_raw = np.clip(X_tr_num[:, gate_idx], -10.0, 10.0).astype(np.float32)
G_va_raw = np.clip(X_va_num[:, gate_idx], -10.0, 10.0).astype(np.float32)

mu_n = X_tr_num.mean(axis=0, keepdims=True)
sd_n = X_tr_num.std(axis=0, keepdims=True) + 1e-6
X_tr_num = np.clip((X_tr_num - mu_n) / sd_n, -8.0, 8.0)
X_va_num = np.clip((X_va_num - mu_n) / sd_n, -8.0, 8.0)

# Encode categoricals 0..K-1 cleanly
X_tr_cat = np.zeros((len(train), len(cat_cols)), dtype=np.int64)
X_va_cat = np.zeros((len(valid), len(cat_cols)), dtype=np.int64)
cat_cards = []
for j, c in enumerate(cat_cols):
    tr_v = X_tr_df[c].values.astype(np.int64)
    va_v = X_va_df[c].values.astype(np.int64)
    mn = min(tr_v.min(), va_v.min())
    tr_v = tr_v - mn
    va_v = va_v - mn
    card = int(max(tr_v.max(), va_v.max()) + 1)
    X_tr_cat[:, j] = tr_v
    X_va_cat[:, j] = va_v
    cat_cards.append(card)

print(f"Prepared GPU arrays: num={X_tr_num.shape}, cat={X_tr_cat.shape} (cards={cat_cards}), gate={G_tr_raw.shape}", flush=True)


# =====================================================================
# PLR Periodic Embeddings (Gorishniy et al., NeurIPS 2022)
# =====================================================================
class PeriodicNumEmbedding(nn.Module):
    def __init__(self, n_num, n_freq=8, d_out=256, sigma=0.3):
        super().__init__()
        self.freq = nn.Parameter(torch.randn(n_num, n_freq) * sigma)
        self.proj = nn.Sequential(
            nn.Linear(n_num * (2 * n_freq + 1), d_out),
            nn.LayerNorm(d_out),
            nn.SiLU(),
        )

    def forward(self, x):
        # x: (B, n_num)
        ang = 2.0 * math.pi * x.unsqueeze(-1) * self.freq.unsqueeze(0)  # (B, F, K)
        per = torch.cat([x.unsqueeze(-1), torch.sin(ang), torch.cos(ang)], dim=-1).flatten(1)
        return self.proj(per)


class SwiGLUBlock(nn.Module):
    def __init__(self, dim, hidden_mult=2, dropout=0.30):
        super().__init__()
        h = int(dim * hidden_mult)
        self.norm = nn.LayerNorm(dim)
        self.w12 = nn.Linear(dim, 2 * h)
        self.drop = nn.Dropout(dropout)
        self.w3 = nn.Linear(h, dim)

    def forward(self, x):
        h = self.norm(x)
        u, v = self.w12(h).chunk(2, dim=-1)
        h = F.silu(u) * v
        return x + self.drop(self.w3(self.drop(h)))


# =====================================================================
# GPU MODEL 1: PLR-TabResNet-SwiGLU + Per-Drug/Cell Bilinear Gating Head!
# =====================================================================
class PLRTabResNet(nn.Module):
    def __init__(self, n_num, cat_cards, n_gate, d_model=256, n_blocks=3, dropout=0.35):
        super().__init__()
        emb_dims = [16, 16, 8, 6, 8, 10, 6, 8, 10]
        self.embs = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(cat_cards, emb_dims)])
        for e in self.embs:
            nn.init.normal_(e.weight, 0, 0.03)
        self.emb_drop = nn.Dropout(dropout)
        tot_emb = sum(emb_dims)

        self.num_enc = PeriodicNumEmbedding(n_num, n_freq=6, d_out=d_model, sigma=0.25)
        self.in_fuse = nn.Sequential(
            nn.Linear(d_model + tot_emb, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([SwiGLUBlock(d_model, hidden_mult=1.5, dropout=dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
        )
        # Explicit smooth drug+cell-conditioned gating over base models & tail/Kriging basis!
        self.gate_net = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_gate),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.gate_net[-1].weight)
        nn.init.zeros_(self.gate_net[-1].bias)

    def forward(self, x_num, x_cat, g_raw):
        e_list = [emb(x_cat[:, j]) for j, emb in enumerate(self.embs)]
        e_cat = self.emb_drop(torch.cat(e_list, dim=1))
        h_num = self.num_enc(x_num)
        h = self.in_fuse(torch.cat([h_num, e_cat], dim=1))
        for blk in self.blocks:
            h = blk(h)
        res_mlp = self.head(h).squeeze(1)
        gate_w = self.gate_net(h) * 0.1  # gentle scale for stability
        res_gate = (gate_w * g_raw).sum(dim=1)
        return res_mlp + res_gate


# =====================================================================
# GPU MODEL 2: DCNv2 (Explicit Multiplicative Cross Network + Deep MLP)
# =====================================================================
class CrossLayerV2(nn.Module):
    def __init__(self, dim, rank=48, dropout=0.20):
        super().__init__()
        self.u = nn.Linear(dim, rank, bias=False)
        self.v = nn.Linear(rank, dim, bias=True)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.u.weight, 0, 0.02)
        nn.init.normal_(self.v.weight, 0, 0.02)
        nn.init.zeros_(self.v.bias)

    def forward(self, x0, xl):
        cross = x0 * self.v(F.silu(self.u(xl)))
        return self.norm(xl + self.drop(cross))


class DCNv2Net(nn.Module):
    def __init__(self, n_num, cat_cards, n_gate, d_proj=224, dropout=0.35):
        super().__init__()
        emb_dims = [16, 16, 8, 6, 8, 10, 6, 8, 10]
        self.embs = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(cat_cards, emb_dims)])
        for e in self.embs:
            nn.init.normal_(e.weight, 0, 0.03)
        self.emb_drop = nn.Dropout(dropout)
        in_dim = n_num + sum(emb_dims)
        self.in_proj = nn.Sequential(nn.Linear(in_dim, d_proj), nn.LayerNorm(d_proj), nn.SiLU())
        self.cross_layers = nn.ModuleList([CrossLayerV2(d_proj, rank=48, dropout=dropout * 0.6) for _ in range(3)])
        self.deep = nn.Sequential(
            nn.Linear(d_proj, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(dropout),
        )
        self.out = nn.Linear(d_proj + 128, 1)
        self.gate = nn.Linear(d_proj + 128, n_gate)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.gate.weight); nn.init.zeros_(self.gate.bias)

    def forward(self, x_num, x_cat, g_raw):
        e_cat = self.emb_drop(torch.cat([emb(x_cat[:, j]) for j, emb in enumerate(self.embs)], dim=1))
        x0 = self.in_proj(torch.cat([x_num, e_cat], dim=1))
        xc = x0
        for cl in self.cross_layers:
            xc = cl(x0, xc)
        xd = self.deep(x0)
        h = torch.cat([xc, xd], dim=1)
        return self.out(h).squeeze(1) + 0.1 * (self.gate(h) * g_raw).sum(dim=1)


# =====================================================================
# GPU MODEL 3: GROUPED FEATURE-TOKENIZER TRANSFORMER (FT-Transformer)
# =====================================================================
class GroupedFTTransformer(nn.Module):
    def __init__(self, n_num, cat_cards, n_gate, n_tokens=16, d_model=96, n_heads=4, dropout=0.30):
        super().__init__()
        self.n_tokens = n_tokens
        # Split n_num into (n_tokens - 2) chunks + 2 entity tokens (drug-side cats, cell-side cats)
        n_num_tok = n_tokens - 2
        self.splits = np.array_split(np.arange(n_num), n_num_tok)
        self.num_projs = nn.ModuleList([
            nn.Sequential(nn.Linear(len(idx), d_model), nn.LayerNorm(d_model), nn.SiLU())
            for idx in self.splits
        ])
        emb_dims = [16, 16, 8, 6, 8, 10, 6, 8, 10]
        self.embs = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(cat_cards, emb_dims)])
        for e in self.embs:
            nn.init.normal_(e.weight, 0, 0.03)
        # Drug-side cats: idx 0, 3, 4, 5; Cell-side cats: idx 1, 2, 6, 7, 8
        self.drug_tok_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(16 + 6 + 8 + 10, d_model), nn.LayerNorm(d_model))
        self.cell_tok_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(16 + 8 + 6 + 8 + 10, d_model), nn.LayerNorm(d_model))
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.out = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Linear(d_model * 2, 1))
        self.gate = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Linear(d_model * 2, n_gate))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)
        nn.init.zeros_(self.gate[-1].weight); nn.init.zeros_(self.gate[-1].bias)

    def forward(self, x_num, x_cat, g_raw):
        B = x_num.shape[0]
        toks = [self.cls_tok.expand(B, -1, -1)]
        for proj, idx in zip(self.num_projs, self.splits):
            toks.append(proj(x_num[:, idx]).unsqueeze(1))
        es = [emb(x_cat[:, j]) for j, emb in enumerate(self.embs)]
        d_tok = self.drug_tok_proj(torch.cat([es[0], es[3], es[4], es[5]], dim=1)).unsqueeze(1)
        c_tok = self.cell_tok_proj(torch.cat([es[1], es[2], es[6], es[7], es[8]], dim=1)).unsqueeze(1)
        toks.extend([d_tok, c_tok])
        H = torch.cat(toks, dim=1)  # (B, n_tokens+1, d_model)
        H = self.encoder(H)
        h_pool = torch.cat([H[:, 0], H[:, 1:].mean(dim=1)], dim=1)
        return self.out(h_pool).squeeze(1) + 0.1 * (self.gate(h_pool) * g_raw).sum(dim=1)


# Preload tensors onto GPU for blazing speed!
Xn_tr_t = torch.tensor(X_tr_num, device=DEVICE)
Xc_tr_t = torch.tensor(X_tr_cat, device=DEVICE)
Gr_tr_t = torch.tensor(G_tr_raw, device=DEVICE)
yr_tr_t = torch.tensor(res_tr, device=DEVICE)

Xn_va_t = torch.tensor(X_va_num, device=DEVICE)
Xc_va_t = torch.tensor(X_va_cat, device=DEVICE)
Gr_va_t = torch.tensor(G_va_raw, device=DEVICE)


def train_one_gpu_model(name, model_fn, epochs=45, batch_size=512, lr=1.2e-3, wd=3e-2, noise_std=0.05):
    t0 = time.time()
    oof = np.zeros(len(train), dtype=np.float64)
    val_10f = np.zeros(len(valid), dtype=np.float64)
    best_eps = []

    for f in range(10):
        torch.manual_seed(42 + f)
        np.random.seed(42 + f)
        tr_idx = torch.tensor(np.where(folds_10 != f)[0], device=DEVICE)
        va_idx = torch.tensor(np.where(folds_10 == f)[0], device=DEVICE)
        va_m = folds_10 == f

        model = model_fn().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

        best_sc = 999.0
        best_ep = epochs
        best_pred_va = None
        best_state = None
        n_tr = len(tr_idx)

        for ep in range(1, epochs + 1):
            model.train()
            perm = tr_idx[torch.randperm(n_tr, device=DEVICE)]
            for i0 in range(0, n_tr, batch_size):
                idx = perm[i0:i0 + batch_size]
                xn = Xn_tr_t[idx]
                if noise_std > 0:
                    xn = xn + torch.randn_like(xn) * noise_std
                pred = model(xn, Xc_tr_t[idx], Gr_tr_t[idx])
                loss = F.mse_loss(pred, yr_tr_t[idx])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep >= 6 and (ep % 2 == 0 or ep == epochs):
                model.eval()
                with torch.no_grad():
                    ps = []
                    for j0 in range(0, len(va_idx), 2048):
                        j = va_idx[j0:j0+2048]
                        ps.append(model(Xn_tr_t[j], Xc_tr_t[j], Gr_tr_t[j]).cpu().numpy())
                    p_va = np.concatenate(ps)
                    sc = rmse(y_train[va_m], base_tr[va_m] + p_va)
                    if sc < best_sc:
                        best_sc = sc
                        best_ep = ep
                        best_pred_va = p_va
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        best_eps.append(best_ep)
        oof[va_m] = base_tr[va_m] + best_pred_va
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
        model.eval()
        with torch.no_grad():
            pv = []
            for j0 in range(0, len(valid), 2048):
                pv.append(model(Xn_va_t[j0:j0+2048], Xc_va_t[j0:j0+2048], Gr_va_t[j0:j0+2048]).cpu().numpy())
            val_10f += (base_va + np.concatenate(pv)) / 10.0

    # Retrain 3 seeds on 100% of train.csv for median optimal epoch!
    med_ep = max(10, int(np.median(best_eps)))
    val_full = np.zeros(len(valid), dtype=np.float64)
    all_idx = torch.arange(len(train), device=DEVICE)
    for s in range(3):
        torch.manual_seed(300 + s)
        np.random.seed(300 + s)
        model = model_fn().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=med_ep, eta_min=lr * 0.02)
        ema_state = None
        for ep in range(1, med_ep + 1):
            model.train()
            perm = all_idx[torch.randperm(len(train), device=DEVICE)]
            for i0 in range(0, len(train), batch_size):
                idx = perm[i0:i0 + batch_size]
                xn = Xn_tr_t[idx] + torch.randn_like(Xn_tr_t[idx]) * noise_std
                pred = model(xn, Xc_tr_t[idx], Gr_tr_t[idx])
                loss = F.mse_loss(pred, yr_tr_t[idx])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            if ep >= max(5, med_ep - 6):
                if ema_state is None:
                    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    for k, v in model.state_dict().items():
                        ema_state[k].mul_(0.7).add_(v.detach(), alpha=0.3)
        if ema_state is not None:
            model.load_state_dict(ema_state)
        model.eval()
        with torch.no_grad():
            pv = []
            for j0 in range(0, len(valid), 2048):
                pv.append(model(Xn_va_t[j0:j0+2048], Xc_va_t[j0:j0+2048], Gr_va_t[j0:j0+2048]).cpu().numpy())
            val_full += (base_va + np.concatenate(pv)) / 3.0

    val_mix = 0.55 * val_10f + 0.45 * val_full
    print(f"  {name:22s} (ep~{med_ep:2d}): 10F OOF={rmse(y_train, oof):.5f} | Val(10F)={rmse(y_valid, val_10f):.5f} | Val(Full)={rmse(y_valid, val_full):.5f} | Val(Mix)={rmse(y_valid, val_mix):.5f} ({time.time()-t0:.1f}s)", flush=True)
    save_preds(name, oof, val_mix, {"oof": rmse(y_train, oof), "valid": rmse(y_valid, val_mix), "val_10f": rmse(y_valid, val_10f), "val_full": rmse(y_valid, val_full)})
    return oof, val_mix


print("\n=== RUNNING V2 10-FOLD GPU DEEP LEARNING SUITE ===", flush=True)
n_num = X_tr_num.shape[1]
n_gate = G_tr_raw.shape[1]

o_plr, v_plr = train_one_gpu_model(
    "v2_gpu_plr_resnet",
    lambda: PLRTabResNet(n_num, cat_cards, n_gate, d_model=256, n_blocks=3, dropout=0.38),
    epochs=40, batch_size=512, lr=1.0e-3, wd=4e-2, noise_std=0.06
)

o_dcn, v_dcn = train_one_gpu_model(
    "v2_gpu_dcnv2",
    lambda: DCNv2Net(n_num, cat_cards, n_gate, d_proj=224, dropout=0.38),
    epochs=40, batch_size=512, lr=1.0e-3, wd=4e-2, noise_std=0.06
)

o_ft, v_ft = train_one_gpu_model(
    "v2_gpu_ft_transformer",
    lambda: GroupedFTTransformer(n_num, cat_cards, n_gate, n_tokens=16, d_model=96, n_heads=4, dropout=0.32),
    epochs=40, batch_size=512, lr=1.0e-3, wd=3e-2, noise_std=0.05
)

O_nn = (o_plr + o_dcn + o_ft) / 3.0
V_nn = (v_plr + v_dcn + v_ft) / 3.0
print(f"\nEqual blend of 3 V2 GPU Deep Nets: 10F OOF={rmse(y_train, O_nn):.5f}, Valid={rmse(y_valid, V_nn):.5f}", flush=True)
