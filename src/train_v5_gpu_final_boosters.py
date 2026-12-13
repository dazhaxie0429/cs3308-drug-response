import os
import sys
import time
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
from src.utils import load_data, rmse, save_preds

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data = load_data()
y_tr = data["train"]["target"].values.astype(np.float64)
y_va = data["valid"]["target"].values.astype(np.float64)
folds_20 = np.load(os.path.join(CACHE_DIR, "folds_20.npy"))
P = len(data["drug_ids"])
N_TIS = int(pd.Categorical(data["kcells"]["tissue_id"]).codes.max()) + 1

X_tr = pd.read_pickle(os.path.join(CACHE_DIR, "X_tr_v5_20f.pkl"))
X_va = pd.read_pickle(os.path.join(CACHE_DIR, "X_va_v5_20f.pkl"))
cats = ["drug_id", "tissue_id"]
num_cols = [c for c in X_tr.columns if c not in cats]

ir_tr, ir_va = X_tr["irls_st4_p3"].values.astype(np.float64), X_va["irls_st4_p3"].values.astype(np.float64)
kd_tr, kd_va = X_tr["m_gp3_2dkron"].values.astype(np.float64), X_va["m_gp3_2dkron"].values.astype(np.float64)
bl_tr = 0.45 * ir_tr + 0.35 * kd_tr + 0.20 * X_tr["cop4_mean_s085"].values.astype(np.float64)
bl_va = 0.45 * ir_va + 0.35 * kd_va + 0.20 * X_va["cop4_mean_s085"].values.astype(np.float64)

# 1. Pure 20F x 2s GPU XGBoost (ZERO full-retrain dilution!)
print("=== 1. PURE 20-FOLD MULTI-SEED GPU XGBOOST CHAMPIONS ===", flush=True)
Xtr_x = X_tr.copy(); Xva_x = X_va.copy()
for c in cats:
    Xtr_x[c] = Xtr_x[c].astype("category")
    Xva_x[c] = Xva_x[c].astype("category")

def run_xgb_p20(name, b_tr, b_va, max_depth=5, min_child=65, colsample=0.34, l2=30.0, l1=6.0, lr=0.015, n_seeds=2):
    t0 = time.time()
    target = y_tr - b_tr
    oof = np.zeros(len(y_tr)); val = np.zeros(len(y_va)); bits = []
    for f in range(20):
        tr_m, va_m = folds_20 != f, folds_20 == f
        for s in range(n_seeds):
            m = xgb.XGBRegressor(
                objective="reg:squarederror", n_estimators=4500, learning_rate=lr, max_depth=max_depth,
                min_child_weight=min_child, subsample=0.78, colsample_bytree=colsample, colsample_bylevel=0.7,
                reg_alpha=l1, reg_lambda=l2, tree_method="hist", device="cuda",
                enable_categorical=True, max_cat_to_onehot=4, max_cat_threshold=32,
                early_stopping_rounds=100, random_state=2000 + f * 19 + s * 137, eval_metric="rmse"
            )
            m.fit(Xtr_x[tr_m], target[tr_m], eval_set=[(Xtr_x[va_m], target[va_m])], verbose=False)
            bits.append(m.best_iteration)
            oof[va_m] += (b_tr[va_m] + m.predict(Xtr_x[va_m])) / n_seeds
            val += (b_va + m.predict(Xva_x)) / (20.0 * n_seeds)
    print(f"  {name:26s} (20Fx{n_seeds}s, it~{int(np.median(bits)):4d}): OOF={rmse(y_tr, oof):.5f} | Val(Pure20F)={rmse(y_va, val):.5f} ({time.time()-t0:.1f}s)", flush=True)
    save_preds(name, oof, val, {"oof": rmse(y_tr, oof), "valid": rmse(y_va, val)})

run_xgb_p20("v5_xgb_p20_irls_2s",   ir_tr, ir_va, max_depth=5, min_child=65, colsample=0.34, l2=30.0, l1=6.0, lr=0.015, n_seeds=2)
run_xgb_p20("v5_xgb_p20_2dkron_2s", kd_tr, kd_va, max_depth=5, min_child=65, colsample=0.34, l2=30.0, l1=6.0, lr=0.015, n_seeds=2)

# 2. Pure 20F Semantic FT-Transformer v2 on Multi-GP Blend Base!
print("\n=== 2. 20-FOLD SEMANTIC FT-TRANSFORMER v2 (MULTI-GP BLEND BASE) ===", flush=True)
Xtr_raw = np.nan_to_num(X_tr[num_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
Xva_raw = np.nan_to_num(X_va[num_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
mu_n = Xtr_raw.mean(0, keepdims=True); sd_n = Xtr_raw.std(0, keepdims=True) + 1e-6
Xn_tr_t = torch.tensor(np.clip((Xtr_raw - mu_n) / sd_n, -8.0, 8.0), device=DEVICE)
Xn_va_t = torch.tensor(np.clip((Xva_raw - mu_n) / sd_n, -8.0, 8.0), device=DEVICE)
Dq_tr_t = torch.tensor(X_tr["drug_id"].values.astype(np.int64), device=DEVICE)
Dq_va_t = torch.tensor(X_va["drug_id"].values.astype(np.int64), device=DEVICE)
Tq_tr_t = torch.tensor(X_tr["tissue_id"].values.astype(np.int64), device=DEVICE)
Tq_va_t = torch.tensor(X_va["tissue_id"].values.astype(np.int64), device=DEVICE)

gate_cols = [c for c in [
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
] if c in num_cols]
gidx = [num_cols.index(c) for c in gate_cols]
Gr_tr_t = torch.tensor(np.clip(Xtr_raw[:, gidx], -10.0, 10.0).astype(np.float32), device=DEVICE)
Gr_va_t = torch.tensor(np.clip(Xva_raw[:, gidx], -10.0, 10.0).astype(np.float32), device=DEVICE)

groups = {k: [] for k in ["gp","irls","cop","ds","cs","tail","nw","dn","cn","bio","marg","stat","diff"]}
for i, c in enumerate(num_cols):
    if c.startswith("irls_") or "out_frac" in c: groups["irls"].append(i)
    elif c.startswith("cop4_"): groups["cop"].append(i)
    elif c.startswith("krig_") or c in ["em_cond_std", "tot_cond_std"]: groups["ds"].append(i)
    elif c.startswith("ckrig_"): groups["cs"].append(i)
    elif c.startswith(("tail_", "deep_", "pos_d_", "ecdf_", "dist_")): groups["tail"].append(i)
    elif c.startswith("nw2d_"): groups["nw"].append(i)
    elif c.startswith(("raw_", "res_", "neg_", "tan_")): groups["dn"].append(i)
    elif c.startswith("cell_"): groups["cn"].append(i)
    elif c.startswith(("bio_", "rare_bio", "m_om_")): groups["bio"].append(i)
    elif c.startswith(("m_gp", "m_stem", "m_dual", "m_soft", "m_svr", "m_std", "m_range", "m_med")): groups["gp"].append(i)
    elif c.startswith(("c_", "d_skew", "d_kurt", "d_q", "d_cnt", "d_psi")): groups["marg"].append(i)
    elif c.startswith(("fp_", "v_svd_", "svd_")): groups["stat"].append(i)
    else: groups["diff"].append(i)
SEM_GROUPS = [np.array(v, dtype=np.int64) for v in groups.values() if len(v) > 0]

KNOTS = np.array([-2.8, -2.2, -1.6, -1.0, -0.4, 0.4, 1.0, 1.8], dtype=np.float32)
def build_spline(v):
    return np.column_stack([np.ones_like(v), v] + [np.minimum(v - k, 0.0) if k < 0 else np.maximum(v - k, 0.0) for k in KNOTS]).astype(np.float32)

class PerDrugSplineHead(nn.Module):
    def __init__(self, n_drugs, n_sp):
        super().__init__()
        self.w_glob = nn.Parameter(torch.zeros(n_sp))
        self.w_drug = nn.Embedding(n_drugs, n_sp)
        nn.init.zeros_(self.w_drug.weight)
    def forward(self, d_idx, sp):
        return ((self.w_glob.unsqueeze(0) + self.w_drug(d_idx)) * sp).sum(dim=1)

class SemFTV2(nn.Module):
    def __init__(self, sem_groups, n_gate, n_sp, d_model=96, n_heads=4, n_layers=3, dropout=0.36):
        super().__init__()
        self.sem_groups = sem_groups
        self.projs = nn.ModuleList([nn.Sequential(nn.Linear(len(g), d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Linear(d_model, d_model), nn.LayerNorm(d_model)) for g in sem_groups])
        self.d_emb = nn.Embedding(P, d_model); self.t_emb = nn.Embedding(N_TIS, d_model)
        nn.init.normal_(self.d_emb.weight, 0, 0.03); nn.init.normal_(self.t_emb.weight, 0, 0.03)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.tok_pos = nn.Parameter(torch.randn(1, len(sem_groups) + 3, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2, dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model * 3), nn.Linear(d_model * 3, 1))
        self.gate = nn.Sequential(nn.LayerNorm(d_model * 3), nn.Linear(d_model * 3, n_gate))
        self.spline = PerDrugSplineHead(P, n_sp)
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.gate[-1].weight); nn.init.zeros_(self.gate[-1].bias)
    def forward(self, xn, dq, tq, gr, sp):
        B = xn.shape[0]
        toks = [self.cls.expand(B, -1, -1)] + [proj(xn[:, g]).unsqueeze(1) for proj, g in zip(self.projs, self.sem_groups)] + [self.d_emb(dq).unsqueeze(1), self.t_emb(tq).unsqueeze(1)]
        H = self.encoder(torch.cat(toks, dim=1) + self.tok_pos)
        hp = torch.cat([H[:, 0], H[:, 1:-2].mean(dim=1), H[:, -2]], dim=1)
        return self.head(hp).squeeze(1) + 0.07 * (self.gate(hp) * gr).sum(dim=1) + self.spline(dq, sp)

t0 = time.time()
res_t = torch.tensor((y_tr - bl_tr).astype(np.float32), device=DEVICE)
Sp_tr_t = torch.tensor(build_spline(bl_tr.astype(np.float32)), device=DEVICE)
Sp_va_t = torch.tensor(build_spline(bl_va.astype(np.float32)), device=DEVICE)
oof_ft = np.zeros(len(y_tr)); val_ft = np.zeros(len(y_va)); beps = []
for f in range(20):
    tr_idx = torch.tensor(np.where(folds_20 != f)[0], device=DEVICE)
    va_idx = torch.tensor(np.where(folds_20 == f)[0], device=DEVICE)
    va_m = folds_20 == f; n_tr = len(tr_idx)
    torch.manual_seed(888 + f * 41); np.random.seed(888 + f * 41)
    model = SemFTV2(SEM_GROUPS, len(gidx), len(KNOTS) + 2, d_model=96, n_layers=3, dropout=0.36).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3.6e-4, weight_decay=8e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=16, eta_min=4e-6)
    best_sc, best_ep, best_pva, best_st, ema_st, no_imp = 999.0, 16, None, None, None, 0
    for ep in range(1, 17):
        model.train()
        perm = tr_idx[torch.randperm(n_tr, device=DEVICE)]
        for i0 in range(0, n_tr, 1024):
            idx = perm[i0:i0 + 1024]
            pred = model(Xn_tr_t[idx] + torch.randn_like(Xn_tr_t[idx]) * 0.06, Dq_tr_t[idx], Tq_tr_t[idx], Gr_tr_t[idx], Sp_tr_t[idx])
            loss = F.mse_loss(pred, res_t[idx])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5); opt.step()
        sched.step()
        if ep >= 3:
            with torch.no_grad():
                if ema_st is None: ema_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    for k, v in model.state_dict().items(): ema_st[k].mul_(0.60).add_(v.detach(), alpha=0.40)
        if ep >= 4:
            cur_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if ema_st is not None: model.load_state_dict(ema_st)
            model.eval()
            with torch.no_grad():
                pva = model(Xn_tr_t[va_idx], Dq_tr_t[va_idx], Tq_tr_t[va_idx], Gr_tr_t[va_idx], Sp_tr_t[va_idx]).cpu().numpy()
                sc = rmse(y_tr[va_m], bl_tr[va_m] + pva)
                if sc < best_sc - 1e-5:
                    best_sc, best_ep, best_pva = sc, ep, pva
                    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; no_imp = 0
                else: no_imp += 1
            model.load_state_dict(cur_st)
            if no_imp >= 4: break
    beps.append(best_ep); oof_ft[va_m] = bl_tr[va_m] + best_pva
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()}); model.eval()
    with torch.no_grad():
        pv = [model(Xn_va_t[j0:j0+4096], Dq_va_t[j0:j0+4096], Tq_va_t[j0:j0+4096], Gr_va_t[j0:j0+4096], Sp_va_t[j0:j0+4096]).cpu().numpy() for j0 in range(0, len(y_va), 4096)]
        val_ft += (bl_va + np.concatenate(pv)) / 20.0
print(f"  v5_gpu_sem_ft_blend_20f    (20F, ep~{int(np.median(beps)):2d}): OOF={rmse(y_tr, oof_ft):.5f} | Valid={rmse(y_va, val_ft):.5f} ({time.time()-t0:.1f}s)", flush=True)
save_preds("v5_gpu_sem_ft_blend_20f", oof_ft, val_ft, {"oof": rmse(y_tr, oof_ft), "valid": rmse(y_va, val_ft)})
