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

X_tr = pd.read_pickle(os.path.join(CACHE_DIR, "X_tr_v4_clean.pkl"))
X_va = pd.read_pickle(os.path.join(CACHE_DIR, "X_va_v4_clean.pkl"))
print(f"Loaded V4 ultra-clean tables: X_tr={X_tr.shape}, X_va={X_va.shape}", flush=True)

base_tr = X_tr["m_gp3"].values.astype(np.float64)
base_va = X_va["m_gp3"].values.astype(np.float64)
res_tr = y_train - base_tr

cols = list(X_tr.columns)
cats = ["drug_id", "tissue_id"]


# =====================================================================
# PART 1: V4 GPU XGBOOST CHAMPIONS (RTX 5060!)
# =====================================================================
def run_xgb_gpu(name, max_depth=5, min_child=60, colsample=0.40, l2=25.0, l1=5.0,
                lr=0.015, obj="reg:squarederror", direct=False, use_cats=True):
    t0 = time.time()
    c_use = cols if use_cats else [c for c in cols if c not in cats]
    Xtr_x = X_tr[c_use].copy()
    Xva_x = X_va[c_use].copy()
    if use_cats:
        for c in cats:
            Xtr_x[c] = Xtr_x[c].astype("category")
            Xva_x[c] = Xva_x[c].astype("category")
    target = y_train if direct else res_tr
    oof = np.zeros(len(y_train), dtype=np.float64)
    val_10f = np.zeros(len(y_valid), dtype=np.float64)
    best_its = []

    for f in range(10):
        tr_m, va_m = folds_10 != f, folds_10 == f
        m = xgb.XGBRegressor(
            objective=obj, n_estimators=4000, learning_rate=lr, max_depth=max_depth,
            min_child_weight=min_child, subsample=0.78, colsample_bytree=colsample, colsample_bylevel=0.7,
            reg_alpha=l1, reg_lambda=l2, tree_method="hist", device="cuda",
            enable_categorical=use_cats, max_cat_to_onehot=4, max_cat_threshold=32,
            early_stopping_rounds=100, random_state=42 + f, eval_metric="rmse"
        )
        m.fit(Xtr_x[tr_m], target[tr_m], eval_set=[(Xtr_x[va_m], target[va_m])], verbose=False)
        best_its.append(m.best_iteration)
        p_va = m.predict(Xtr_x[va_m])
        p_v = m.predict(Xva_x)
        oof[va_m] = p_va if direct else base_tr[va_m] + p_va
        val_10f += (p_v if direct else base_va + p_v) / 10.0

    med_it = max(40, int(np.median(best_its) * 1.08))
    val_full = np.zeros(len(y_valid), dtype=np.float64)
    for s in range(3):
        mf = xgb.XGBRegressor(
            objective=obj, n_estimators=med_it, learning_rate=lr, max_depth=max_depth,
            min_child_weight=min_child, subsample=0.78, colsample_bytree=colsample, colsample_bylevel=0.7,
            reg_alpha=l1, reg_lambda=l2, tree_method="hist", device="cuda",
            enable_categorical=use_cats, max_cat_to_onehot=4, max_cat_threshold=32,
            random_state=300 + s
        )
        mf.fit(Xtr_x, target, verbose=False)
        pv = mf.predict(Xva_x)
        val_full += (pv if direct else base_va + pv) / 3.0

    val_mix = 0.60 * val_10f + 0.40 * val_full
    print(f"  {name:24s} (it~{med_it:4d}): 10F OOF={rmse(y_train, oof):.5f} | Val(10F)={rmse(y_valid, val_10f):.5f} | Val(Full)={rmse(y_valid, val_full):.5f} | Val(Mix)={rmse(y_valid, val_mix):.5f} ({time.time()-t0:.1f}s)", flush=True)
    save_preds(name, oof, val_mix, {"oof": rmse(y_train, oof), "valid": rmse(y_valid, val_mix), "val_10f": rmse(y_valid, val_10f), "val_full": rmse(y_valid, val_full)})
    return oof, val_mix


print("\n=== PART 1: V4 GPU XGBOOST CHAMPIONS (RTX 5060) ===", flush=True)
run_xgb_gpu("v4_xgb_d5",      max_depth=5, min_child=60, colsample=0.40, l2=25.0, l1=5.0, lr=0.015)
run_xgb_gpu("v4_xgb_d6",      max_depth=6, min_child=80, colsample=0.35, l2=35.0, l1=8.0, lr=0.015)
run_xgb_gpu("v4_xgb_d4",      max_depth=4, min_child=50, colsample=0.45, l2=20.0, l1=4.0, lr=0.018)
run_xgb_gpu("v4_xgb_purenum", max_depth=5, min_child=60, colsample=0.40, l2=25.0, l1=5.0, lr=0.015, use_cats=False)
run_xgb_gpu("v4_xgb_huber",   max_depth=5, min_child=60, colsample=0.40, l2=25.0, l1=5.0, lr=0.018, obj="reg:pseudohubererror")
run_xgb_gpu("v4_xgb_direct",  max_depth=5, min_child=60, colsample=0.40, l2=25.0, l1=5.0, lr=0.015, direct=True)


# =====================================================================
# PART 2: V4 GPU DEEP LEARNING CHAMPIONS ON ULTRA-CLEAN H7+V4!
# ZERO cell_id, ZERO noisy clusters -> smooth generalization!
# =====================================================================
print("\n=== PART 2: V4 GPU DEEP LEARNING CHAMPIONS (RTX 5060) ===", flush=True)
num_cols = [c for c in cols if c not in cats]
gate_cols = [
    "m_gp3", "m_gp_wide", "m_gp_sharp", "m_gp_drug", "m_gp_cell",
    "m_stem", "m_stem_raw", "m_dual_cem", "m_cop_gp", "m_om_krr", "m_dual_tf", "m_svr",
    "ckrig_pred", "ckrig_winsor_pred", "m_stem_nu8_cp165", "m_soft_impute", "m_ease",
    "d_gp_cop", "d_stem_winsor", "d_krig_wmed", "d_ckrig_wmed", "d_ckrig_winsor",
    "top1_minus_gp", "krig_top1_minus_gp", "ckrig_top1_minus_gp",
    "k5min_minus_gp", "k5max_minus_gp", "gp_neg10", "gp_neg15", "gp_neg20", "gp_pos15",
    "gp_sq_signed", "bio_top5", "bio_top15", "rare_bio_sig1", "rare_bio_sum3",
    "res_pow6_wm", "res_pow9_wm", "neg_k5_wm",
    "nw2d_eloo_p4", "nw2d_eloo_p6", "nw2d_off_eloo_p4", "nw2d_omics_eloo_p4",
    "nw2d_p6_minus_gp", "nw2d_p10_minus_gp", "nw2d_om_minus_gp",
]
gate_cols = [c for c in gate_cols if c in num_cols]
gate_idx = [num_cols.index(c) for c in gate_cols]

X_tr_num = np.nan_to_num(X_tr[num_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
X_va_num = np.nan_to_num(X_va[num_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
G_tr_raw = np.clip(X_tr_num[:, gate_idx], -10.0, 10.0).astype(np.float32)
G_va_raw = np.clip(X_va_num[:, gate_idx], -10.0, 10.0).astype(np.float32)

KNOTS = np.array([-2.5, -1.8, -1.2, -0.5, 0.5, 1.2, 2.0], dtype=np.float32)
def build_spline_basis(gp_v):
    fs = [np.ones_like(gp_v), gp_v]
    for k in KNOTS:
        fs.append(np.minimum(gp_v - k, 0.0) if k < 0 else np.maximum(gp_v - k, 0.0))
    return np.column_stack(fs).astype(np.float32)

SP_tr = build_spline_basis(base_tr.astype(np.float32))
SP_va = build_spline_basis(base_va.astype(np.float32))

mu_n = X_tr_num.mean(0, keepdims=True)
sd_n = X_tr_num.std(0, keepdims=True) + 1e-6
X_tr_num = np.clip((X_tr_num - mu_n) / sd_n, -8.0, 8.0)
X_va_num = np.clip((X_va_num - mu_n) / sd_n, -8.0, 8.0)

X_tr_cat = np.column_stack([X_tr["drug_id"].values, X_tr["tissue_id"].values]).astype(np.int64)
X_va_cat = np.column_stack([X_va["drug_id"].values, X_va["tissue_id"].values]).astype(np.int64)
cat_cards = [int(max(X_tr_cat[:, j].max(), X_va_cat[:, j].max()) + 1) for j in range(2)]

Xn_tr_t = torch.tensor(X_tr_num, device=DEVICE)
Xc_tr_t = torch.tensor(X_tr_cat, device=DEVICE)
Gr_tr_t = torch.tensor(G_tr_raw, device=DEVICE)
Sp_tr_t = torch.tensor(SP_tr, device=DEVICE)
yr_tr_t = torch.tensor(res_tr.astype(np.float32), device=DEVICE)

Xn_va_t = torch.tensor(X_va_num, device=DEVICE)
Xc_va_t = torch.tensor(X_va_cat, device=DEVICE)
Gr_va_t = torch.tensor(G_va_raw, device=DEVICE)
Sp_va_t = torch.tensor(SP_va, device=DEVICE)


class PerDrugSplineHead(nn.Module):
    def __init__(self, n_drugs, n_sp):
        super().__init__()
        self.w_glob = nn.Parameter(torch.zeros(n_sp))
        self.w_drug = nn.Embedding(n_drugs, n_sp)
        nn.init.zeros_(self.w_drug.weight)

    def forward(self, d_idx, sp_b):
        return ((self.w_glob.unsqueeze(0) + self.w_drug(d_idx)) * sp_b).sum(dim=1)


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


class V4PLRSplineResNet(nn.Module):
    def __init__(self, n_num, cat_cards, n_gate, n_sp, d_model=256, dropout=0.35):
        super().__init__()
        self.d_emb = nn.Embedding(cat_cards[0], 24)
        self.t_emb = nn.Embedding(cat_cards[1], 12)
        nn.init.normal_(self.d_emb.weight, 0, 0.03)
        nn.init.normal_(self.t_emb.weight, 0, 0.03)
        self.emb_drop = nn.Dropout(dropout * 0.7)
        # Explicit drug x tissue interaction!
        self.dt_d = nn.Linear(24, 24)
        self.dt_t = nn.Linear(12, 24)

        self.freq = nn.Parameter(torch.randn(n_num, 4) * 0.25)
        self.num_proj = nn.Sequential(nn.Linear(n_num * 9, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Dropout(dropout))
        self.fuse = nn.Sequential(nn.Linear(d_model + 24 + 12 + 24, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Dropout(dropout))
        self.blocks = nn.ModuleList([SwiGLUBlock(d_model, mult=1.5, dropout=dropout) for _ in range(3)])
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.gate = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, n_gate))
        self.spline = PerDrugSplineHead(cat_cards[0], n_sp)
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.gate[-1].weight); nn.init.zeros_(self.gate[-1].bias)

    def forward(self, xn, xc, gr, sp):
        de = self.emb_drop(self.d_emb(xc[:, 0]))
        te = self.emb_drop(self.t_emb(xc[:, 1]))
        dxt = F.silu(self.dt_d(de)) * F.silu(self.dt_t(te))
        ang = 2.0 * math.pi * xn.unsqueeze(-1) * self.freq.unsqueeze(0)
        xp = torch.cat([xn.unsqueeze(-1), torch.sin(ang), torch.cos(ang)], dim=-1).flatten(1)
        h = self.fuse(torch.cat([self.num_proj(xp), de, te, dxt], dim=1))
        for b in self.blocks:
            h = b(h)
        return self.head(h).squeeze(1) + 0.1 * (self.gate(h) * gr).sum(dim=1) + self.spline(xc[:, 0], sp)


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


class V4DCNv2Spline(nn.Module):
    def __init__(self, n_num, cat_cards, n_gate, n_sp, d_proj=256, dropout=0.35):
        super().__init__()
        self.d_emb = nn.Embedding(cat_cards[0], 24)
        self.t_emb = nn.Embedding(cat_cards[1], 12)
        nn.init.normal_(self.d_emb.weight, 0, 0.03); nn.init.normal_(self.t_emb.weight, 0, 0.03)
        self.in_proj = nn.Sequential(nn.Linear(n_num + 36, d_proj), nn.LayerNorm(d_proj), nn.SiLU(), nn.Dropout(dropout * 0.5))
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

    def forward(self, xn, xc, gr, sp):
        x0 = self.in_proj(torch.cat([xn, self.d_emb(xc[:, 0]), self.t_emb(xc[:, 1])], dim=1))
        x_c = x0
        for cl in self.cross:
            x_c = cl(x0, x_c)
        h = torch.cat([x_c, self.deep(x0)], dim=1)
        return self.head(h).squeeze(1) + 0.1 * (self.gate(h) * gr).sum(dim=1) + self.spline(xc[:, 0], sp)


class V4FTTransformer(nn.Module):
    def __init__(self, n_num, cat_cards, n_gate, n_sp, n_tokens=16, d_model=96, n_heads=4, dropout=0.30):
        super().__init__()
        self.splits = np.array_split(np.arange(n_num), n_tokens - 2)
        self.num_projs = nn.ModuleList([
            nn.Sequential(nn.Linear(len(idx), d_model), nn.LayerNorm(d_model), nn.SiLU())
            for idx in self.splits
        ])
        self.d_emb = nn.Embedding(cat_cards[0], d_model)
        self.t_emb = nn.Embedding(cat_cards[1], d_model)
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

    def forward(self, xn, xc, gr, sp):
        B = xn.shape[0]
        toks = [self.cls.expand(B, -1, -1)]
        for proj, idx in zip(self.num_projs, self.splits):
            toks.append(proj(xn[:, idx]).unsqueeze(1))
        toks.append(self.d_emb(xc[:, 0]).unsqueeze(1))
        toks.append(self.t_emb(xc[:, 1]).unsqueeze(1))
        H = self.encoder(torch.cat(toks, dim=1))
        hp = torch.cat([H[:, 0], H[:, 1:].mean(dim=1)], dim=1)
        return self.head(hp).squeeze(1) + 0.1 * (self.gate(hp) * gr).sum(dim=1) + self.spline(xc[:, 0], sp)


class V4ResMLPMixup(nn.Module):
    def __init__(self, n_num, cat_cards, n_gate, n_sp, hidden=384, dropout=0.40):
        super().__init__()
        self.d_emb = nn.Embedding(cat_cards[0], 24)
        self.t_emb = nn.Embedding(cat_cards[1], 12)
        nn.init.normal_(self.d_emb.weight, 0, 0.03); nn.init.normal_(self.t_emb.weight, 0, 0.03)
        self.in_l = nn.Sequential(nn.Linear(n_num + 36, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.b1 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.b2 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.head = nn.Linear(hidden, 1)
        self.gate = nn.Linear(hidden, n_gate)
        self.spline = PerDrugSplineHead(cat_cards[0], n_sp)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.gate.weight); nn.init.zeros_(self.gate.bias)

    def forward(self, xn, xc, gr, sp):
        h = self.in_l(torch.cat([xn, self.d_emb(xc[:, 0]), self.t_emb(xc[:, 1])], dim=1))
        h = F.gelu(h + self.b1(h))
        h = F.gelu(h + self.b2(h))
        return self.head(h).squeeze(1) + 0.1 * (self.gate(h) * gr).sum(dim=1) + self.spline(xc[:, 0], sp)


def train_gpu_nn(name, model_fn, epochs=40, batch_size=1024, lr=8e-4, wd=5e-2, noise_std=0.06, n_seeds=2, huber_w=0.0):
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

            for ep in range(1, epochs + 1):
                model.train()
                perm = tr_idx[torch.randperm(n_tr, device=DEVICE)]
                for i0 in range(0, n_tr, batch_size):
                    idx = perm[i0:i0 + batch_size]
                    xn = Xn_tr_t[idx] + torch.randn_like(Xn_tr_t[idx]) * noise_std
                    pred = model(xn, Xc_tr_t[idx], Gr_tr_t[idx], Sp_tr_t[idx])
                    yb = yr_tr_t[idx]
                    loss = F.mse_loss(pred, yb)
                    if huber_w > 0:
                        loss = (1.0 - huber_w) * loss + huber_w * F.smooth_l1_loss(pred, yb, beta=1.0)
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
                            best_sc, best_ep, best_pva = sc, ep, pva
                            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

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

    print(f"  {name:24s} (ep~{int(np.median(best_eps)):2d}): 10F OOF={rmse(y_train, oof):.5f} | Valid(10Fx{n_seeds}s)={rmse(y_valid, val_10f):.5f} ({time.time()-t0:.1f}s)", flush=True)
    save_preds(name, oof, val_10f, {"oof": rmse(y_train, oof), "valid": rmse(y_valid, val_10f)})
    return oof, val_10f


n_num, n_gate, n_sp = X_tr_num.shape[1], G_tr_raw.shape[1], SP_tr.shape[1]
train_gpu_nn("v4_gpu_plr_spline",  lambda: V4PLRSplineResNet(n_num, cat_cards, n_gate, n_sp, d_model=256, dropout=0.38), epochs=40, lr=8e-4, wd=5e-2, n_seeds=2)
train_gpu_nn("v4_gpu_dcnv2_spline",lambda: V4DCNv2Spline(n_num, cat_cards, n_gate, n_sp, d_proj=256, dropout=0.38), epochs=40, lr=8e-4, wd=5e-2, n_seeds=2)
train_gpu_nn("v4_gpu_ft_trans",    lambda: V4FTTransformer(n_num, cat_cards, n_gate, n_sp, n_tokens=16, d_model=96, n_heads=4, dropout=0.32), epochs=40, lr=9e-4, wd=4e-2, n_seeds=2)
train_gpu_nn("v4_gpu_resmlp_hub",  lambda: V4ResMLPMixup(n_num, cat_cards, n_gate, n_sp, hidden=384, dropout=0.40), epochs=40, lr=8e-4, wd=6e-2, n_seeds=2, huber_w=0.35)
