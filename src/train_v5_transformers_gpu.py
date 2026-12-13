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
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.utils import load_data, get_known_cell_folds, rmse, save_preds

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE, flush=True)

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

# Clean Linear Z-Score (empirically beat RankGauss by -0.0014 on valid.csv!)
Xtr_raw = np.nan_to_num(X_tr[num_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
Xva_raw = np.nan_to_num(X_va[num_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
mu_n = Xtr_raw.mean(0, keepdims=True); sd_n = Xtr_raw.std(0, keepdims=True) + 1e-6
Xtr_z = np.clip((Xtr_raw - mu_n) / sd_n, -8.0, 8.0)
Xva_z = np.clip((Xva_raw - mu_n) / sd_n, -8.0, 8.0)

gate_cols = [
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
]
gate_cols = [c for c in gate_cols if c in num_cols]
gate_idx = [num_cols.index(c) for c in gate_cols]
G_tr = np.clip(Xtr_raw[:, gate_idx], -10.0, 10.0).astype(np.float32)
G_va = np.clip(Xva_raw[:, gate_idx], -10.0, 10.0).astype(np.float32)

# Build Semantic Feature Token Groups for Semantic FT-Transformer v2!
def build_semantic_groups(cols_list):
    groups = {
        "gp_bank": [], "irls_bank": [], "copula_bank": [], "drug_schur": [], "cell_schur": [],
        "tail_rank": [], "nw2d": [], "drug_nbr": [], "cell_nbr": [], "bio_om": [],
        "marginals": [], "diffs_inter": [], "static_svd": [],
    }
    for i, c in enumerate(cols_list):
        if c.startswith("irls_") or "out_frac" in c: groups["irls_bank"].append(i)
        elif c.startswith("cop4_"): groups["copula_bank"].append(i)
        elif c.startswith("krig_") or c in ["em_cond_std", "tot_cond_std"]: groups["drug_schur"].append(i)
        elif c.startswith("ckrig_"): groups["cell_schur"].append(i)
        elif c.startswith(("tail_", "deep_", "pos_d_", "ecdf_", "dist_")): groups["tail_rank"].append(i)
        elif c.startswith("nw2d_"): groups["nw2d"].append(i)
        elif c.startswith(("raw_", "res_", "neg_", "tan_")): groups["drug_nbr"].append(i)
        elif c.startswith("cell_"): groups["cell_nbr"].append(i)
        elif c.startswith(("bio_", "rare_bio", "m_om_")): groups["bio_om"].append(i)
        elif c.startswith(("m_gp", "m_stem", "m_dual", "m_soft", "m_svr", "m_std", "m_range", "m_med")): groups["gp_bank"].append(i)
        elif c.startswith(("c_", "d_skew", "d_kurt", "d_q", "d_cnt", "d_psi")): groups["marginals"].append(i)
        elif c.startswith(("fp_", "v_svd_", "svd_")): groups["static_svd"].append(i)
        else: groups["diffs_inter"].append(i)
    return [np.array(v, dtype=np.int64) for v in groups.values() if len(v) > 0]

SEM_GROUPS = build_semantic_groups(num_cols)
print(f"Built {len(SEM_GROUPS)} semantic token groups (sizes={[len(g) for g in SEM_GROUPS]})", flush=True)

KNOTS = np.array([-2.8, -2.2, -1.6, -1.0, -0.4, 0.4, 1.0, 1.8], dtype=np.float32)
def build_spline(v):
    fs = [np.ones_like(v), v]
    for k in KNOTS:
        fs.append(np.minimum(v - k, 0.0) if k < 0 else np.maximum(v - k, 0.0))
    return np.column_stack(fs).astype(np.float32)

Xn_tr_t = torch.tensor(Xtr_z, device=DEVICE); Xn_va_t = torch.tensor(Xva_z, device=DEVICE)
Dq_tr_t = torch.tensor(X_tr["drug_id"].values.astype(np.int64), device=DEVICE)
Dq_va_t = torch.tensor(X_va["drug_id"].values.astype(np.int64), device=DEVICE)
Tq_tr_t = torch.tensor(X_tr["tissue_id"].values.astype(np.int64), device=DEVICE)
Tq_va_t = torch.tensor(X_va["tissue_id"].values.astype(np.int64), device=DEVICE)
Gr_tr_t = torch.tensor(G_tr, device=DEVICE); Gr_va_t = torch.tensor(G_va, device=DEVICE)


class PerDrugSplineHead(nn.Module):
    def __init__(self, n_drugs, n_sp):
        super().__init__()
        self.w_glob = nn.Parameter(torch.zeros(n_sp))
        self.w_drug = nn.Embedding(n_drugs, n_sp)
        nn.init.zeros_(self.w_drug.weight)

    def forward(self, d_idx, sp):
        return ((self.w_glob.unsqueeze(0) + self.w_drug(d_idx)) * sp).sum(dim=1)


class SemanticFTTransformerV2(nn.Module):
    """Semantic Feature-Group Tokenizer Transformer v2 + Drug/Tissue Attention Tokens + Per-Drug Spline."""
    def __init__(self, sem_groups, n_gate, n_sp, d_model=112, n_heads=4, n_layers=3, dropout=0.34):
        super().__init__()
        self.sem_groups = sem_groups
        self.projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(len(g), d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Dropout(dropout * 0.4),
                nn.Linear(d_model, d_model), nn.LayerNorm(d_model)
            ) for g in sem_groups
        ])
        self.d_emb = nn.Embedding(P, d_model)
        self.t_emb = nn.Embedding(N_TIS, d_model)
        nn.init.normal_(self.d_emb.weight, 0, 0.03); nn.init.normal_(self.t_emb.weight, 0, 0.03)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.tok_pos = nn.Parameter(torch.randn(1, len(sem_groups) + 3, d_model) * 0.02)

        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
                                         dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model * 3), nn.Linear(d_model * 3, 1))
        self.gate = nn.Sequential(nn.LayerNorm(d_model * 3), nn.Linear(d_model * 3, n_gate))
        self.spline = PerDrugSplineHead(P, n_sp)
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.gate[-1].weight); nn.init.zeros_(self.gate[-1].bias)

    def forward(self, xn, dq, tq, gr, sp):
        B = xn.shape[0]
        toks = [self.cls.expand(B, -1, -1)]
        for proj, g in zip(self.projs, self.sem_groups):
            toks.append(proj(xn[:, g]).unsqueeze(1))
        toks.append(self.d_emb(dq).unsqueeze(1))
        toks.append(self.t_emb(tq).unsqueeze(1))
        H = self.encoder(torch.cat(toks, dim=1) + self.tok_pos)
        # Pool CLS + mean over semantic tokens + contextualized Drug token!
        hp = torch.cat([H[:, 0], H[:, 1:-2].mean(dim=1), H[:, -2]], dim=1)
        return self.head(hp).squeeze(1) + 0.08 * (self.gate(hp) * gr).sum(dim=1) + self.spline(dq, sp)


def train_ft_v2(name, base_tr, base_va, d_model=112, n_layers=3, epochs=18, batch_size=1024, lr=3.8e-4, wd=6e-2):
    if os.path.exists(os.path.join(PROJECT_DIR, "predictions", f"{name}.npz")):
        print(f"  [SKIP] {name} already saved!", flush=True)
        return
    t0 = time.time()
    res_t = torch.tensor((y_tr - base_tr).astype(np.float32), device=DEVICE)
    Sp_tr_t = torch.tensor(build_spline(base_tr.astype(np.float32)), device=DEVICE)
    Sp_va_t = torch.tensor(build_spline(base_va.astype(np.float32)), device=DEVICE)

    oof = np.zeros(len(y_tr), dtype=np.float64)
    val_20f = np.zeros(len(y_va), dtype=np.float64)
    best_eps = []

    for f in range(20):
        tr_idx = torch.tensor(np.where(folds_20 != f)[0], device=DEVICE)
        va_idx = torch.tensor(np.where(folds_20 == f)[0], device=DEVICE)
        va_m = folds_20 == f
        n_tr = len(tr_idx)

        torch.manual_seed(555 + f * 37)
        np.random.seed(555 + f * 37)
        model = SemanticFTTransformerV2(SEM_GROUPS, G_tr.shape[1], len(KNOTS) + 2, d_model=d_model, n_layers=n_layers, dropout=0.34).to(DEVICE)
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
                xn = Xn_tr_t[idx] + torch.randn_like(Xn_tr_t[idx]) * 0.06
                pred = model(xn, Dq_tr_t[idx], Tq_tr_t[idx], Gr_tr_t[idx], Sp_tr_t[idx])
                loss = F.mse_loss(pred, res_t[idx])
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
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
            for j0 in range(0, len(y_va), 4096):
                pv.append(model(Xn_va_t[j0:j0+4096], Dq_va_t[j0:j0+4096], Tq_va_t[j0:j0+4096], Gr_va_t[j0:j0+4096], Sp_va_t[j0:j0+4096]).cpu().numpy())
            val_20f += (base_va + np.concatenate(pv)) / 20.0

    print(f"  {name:26s} (20F, ep~{int(np.median(best_eps)):2d}): OOF={rmse(y_tr, oof):.5f} | Valid={rmse(y_va, val_20f):.5f} ({time.time()-t0:.1f}s)", flush=True)
    save_preds(name, oof, val_20f, {"oof": rmse(y_tr, oof), "valid": rmse(y_va, val_20f)})


# =====================================================================
# PART 1: 20-FOLD SEMANTIC FT-TRANSFORMER v2 (OUR #1 NEURAL ARCHITECTURE!)
# =====================================================================
print("\n=== PART 1: 20-FOLD SEMANTIC FT-TRANSFORMER v2 (RTX 5060) ===", flush=True)
gp_tr, gp_va = X_tr["m_gp3"].values.astype(np.float64), X_va["m_gp3"].values.astype(np.float64)
ir_tr, ir_va = X_tr["irls_st4_p3"].values.astype(np.float64), X_va["irls_st4_p3"].values.astype(np.float64)
train_ft_v2("v5_gpu_sem_ft_gp3_20f",  gp_tr, gp_va, d_model=112, n_layers=3, epochs=18, lr=3.8e-4, wd=6e-2)
train_ft_v2("v5_gpu_sem_ft_irls_20f", ir_tr, ir_va, d_model=96,  n_layers=3, epochs=18, lr=4.0e-4, wd=7e-2)

# =====================================================================
# PART 2: FAST 20-FOLD DUAL-NEIGHBOR ATTENTION-POOL NET (LINEAR Z-SCORE!)
# =====================================================================
print("\n=== PART 2: 20-FOLD DUAL-NEIGHBOR ATTENTION-POOL NET (TOP-32 DRUG + TOP-32 CELL!) ===", flush=True)
zc = np.load(os.path.join(CACHE_DIR, "v4_dual_nbr_tensors.npz"))
Df_tr, Di_tr, Cf_tr, Ct_tr = zc["Df_tr"], zc["Di_tr"], zc["Cf_tr"], zc["Ct_tr"]
Df_va, Di_va, Cf_va, Ct_va = zc["Df_va"], zc["Di_va"], zc["Cf_va"], zc["Ct_va"]

mu_df = Df_tr.mean(axis=(0, 1), keepdims=True); sd_df = Df_tr.std(axis=(0, 1), keepdims=True) + 1e-6
Df_tr_n = np.clip((Df_tr - mu_df) / sd_df, -8.0, 8.0); Df_va_n = np.clip((Df_va - mu_df) / sd_df, -8.0, 8.0)
mu_cf = Cf_tr.mean(axis=(0, 1), keepdims=True); sd_cf = Cf_tr.std(axis=(0, 1), keepdims=True) + 1e-6
Cf_tr_n = np.clip((Cf_tr - mu_cf) / sd_cf, -8.0, 8.0); Cf_va_n = np.clip((Cf_va - mu_cf) / sd_cf, -8.0, 8.0)

Dft_tr = torch.tensor(Df_tr_n, device=DEVICE); Dft_va = torch.tensor(Df_va_n, device=DEVICE)
Dit_tr = torch.tensor(Di_tr.astype(np.int64), device=DEVICE); Dit_va = torch.tensor(Di_va.astype(np.int64), device=DEVICE)
Cft_tr = torch.tensor(Cf_tr_n, device=DEVICE); Cft_va = torch.tensor(Cf_va_n, device=DEVICE)
Ctt_tr = torch.tensor(Ct_tr.astype(np.int64), device=DEVICE); Ctt_va = torch.tensor(Ct_va.astype(np.int64), device=DEVICE)
Dd_tr = torch.tensor(np.clip(Df_tr[:, :, 1], -6.0, 6.0).astype(np.float32), device=DEVICE)
Dd_va = torch.tensor(np.clip(Df_va[:, :, 1], -6.0, 6.0).astype(np.float32), device=DEVICE)
Cd_tr = torch.tensor(np.clip(Cf_tr[:, :, 1], -6.0, 6.0).astype(np.float32), device=DEVICE)
Cd_va = torch.tensor(np.clip(Cf_va[:, :, 1], -6.0, 6.0).astype(np.float32), device=DEVICE)


class FastDualNbrAttnPool(nn.Module):
    def __init__(self, n_q, n_gate, n_sp, d_dim=96, dropout=0.38):
        super().__init__()
        self.drug_emb = nn.Embedding(P, 20); self.tis_emb = nn.Embedding(N_TIS, 10)
        nn.init.normal_(self.drug_emb.weight, 0, 0.03); nn.init.normal_(self.tis_emb.weight, 0, 0.03)
        self.q_net = nn.Sequential(
            nn.Linear(n_q + 30, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(256, d_dim), nn.LayerNorm(d_dim), nn.SiLU()
        )
        self.d_enc = nn.Sequential(nn.Linear(10 + 20, d_dim), nn.LayerNorm(d_dim), nn.SiLU(), nn.Dropout(dropout * 0.5))
        self.c_enc = nn.Sequential(nn.Linear(9 + 10, d_dim), nn.LayerNorm(d_dim), nn.SiLU(), nn.Dropout(dropout * 0.5))
        self.d_qproj = nn.Linear(d_dim, d_dim * 4, bias=False)
        self.c_qproj = nn.Linear(d_dim, d_dim * 4, bias=False)
        self.out = nn.Sequential(
            nn.Linear(d_dim * 3 + 8, 224), nn.LayerNorm(224), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(224, 96), nn.LayerNorm(96), nn.SiLU(),
        )
        self.head = nn.Linear(96, 1)
        self.gate = nn.Linear(96, n_gate)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.gate.weight); nn.init.zeros_(self.gate.bias)
        self.spline = PerDrugSplineHead(P, n_sp)

    def forward(self, q, df, di, cf, ct, dd, cd, dq, tq, gr, sp):
        B = q.shape[0]
        hq = self.q_net(torch.cat([q, self.drug_emb(dq), self.tis_emb(tq)], dim=1))
        hd = self.d_enc(torch.cat([df, self.drug_emb(di)], dim=-1))
        hc = self.c_enc(torch.cat([cf, self.tis_emb(ct)], dim=-1))
        qd = self.d_qproj(hq).view(B, 4, -1); qc = self.c_qproj(hq).view(B, 4, -1)
        wd = F.softmax(torch.einsum("bhd,bkd->bkh", qd, hd) / (hd.shape[-1] ** 0.5), dim=1)
        wc = F.softmax(torch.einsum("bhd,bkd->bkh", qc, hc) / (hc.shape[-1] ** 0.5), dim=1)
        pd_pool = (wd.mean(dim=-1, keepdim=True) * hd).sum(dim=1)
        pc_pool = (wc.mean(dim=-1, keepdim=True) * hc).sum(dim=1)
        d_jumps = (wd * dd.unsqueeze(-1)).sum(dim=1)
        c_jumps = (wc * cd.unsqueeze(-1)).sum(dim=1)
        h = self.out(torch.cat([hq, pd_pool, pc_pool, d_jumps, c_jumps], dim=1))
        return self.head(h).squeeze(1) + 0.08 * (self.gate(h) * gr).sum(dim=1) + self.spline(dq, sp)


def train_dual_nbr(name, base_tr, base_va, epochs=18, batch_size=1024, lr=4e-4, wd=7e-2):
    t0 = time.time()
    res_t = torch.tensor((y_tr - base_tr).astype(np.float32), device=DEVICE)
    Sp_tr_t = torch.tensor(build_spline(base_tr.astype(np.float32)), device=DEVICE)
    Sp_va_t = torch.tensor(build_spline(base_va.astype(np.float32)), device=DEVICE)
    oof = np.zeros(len(y_tr), dtype=np.float64)
    val_20f = np.zeros(len(y_va), dtype=np.float64)
    best_eps = []
    for f in range(20):
        tr_idx = torch.tensor(np.where(folds_20 != f)[0], device=DEVICE)
        va_idx = torch.tensor(np.where(folds_20 == f)[0], device=DEVICE)
        va_m = folds_20 == f
        n_tr = len(tr_idx)
        torch.manual_seed(777 + f * 31); np.random.seed(777 + f * 31)
        model = FastDualNbrAttnPool(Xtr_z.shape[1], G_tr.shape[1], len(KNOTS) + 2, d_dim=96, dropout=0.38).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)
        best_sc, best_ep, best_pva, best_st = 999.0, epochs, None, None
        ema_st = None; no_imp = 0
        for ep in range(1, epochs + 1):
            model.train()
            perm = tr_idx[torch.randperm(n_tr, device=DEVICE)]
            for i0 in range(0, n_tr, batch_size):
                idx = perm[i0:i0 + batch_size]
                pred = model(Xn_tr_t[idx] + torch.randn_like(Xn_tr_t[idx]) * 0.06,
                             Dft_tr[idx] + torch.randn_like(Dft_tr[idx]) * 0.05, Dit_tr[idx],
                             Cft_tr[idx] + torch.randn_like(Cft_tr[idx]) * 0.05, Ctt_tr[idx],
                             Dd_tr[idx], Cd_tr[idx], Dq_tr_t[idx], Tq_tr_t[idx], Gr_tr_t[idx], Sp_tr_t[idx])
                loss = F.mse_loss(pred, res_t[idx])
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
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
                    pva = model(Xn_tr_t[va_idx], Dft_tr[va_idx], Dit_tr[va_idx], Cft_tr[va_idx], Ctt_tr[va_idx],
                                Dd_tr[va_idx], Cd_tr[va_idx], Dq_tr_t[va_idx], Tq_tr_t[va_idx], Gr_tr_t[va_idx], Sp_tr_t[va_idx]).cpu().numpy()
                    sc = rmse(y_tr[va_m], base_tr[va_m] + pva)
                    if sc < best_sc - 1e-5:
                        best_sc, best_ep, best_pva = sc, ep, pva
                        best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        no_imp = 0
                    else: no_imp += 1
                model.load_state_dict(cur_st)
                if no_imp >= 4: break
        best_eps.append(best_ep)
        oof[va_m] = base_tr[va_m] + best_pva
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
        model.eval()
        with torch.no_grad():
            pv = []
            for j0 in range(0, len(y_va), 2048):
                pv.append(model(Xn_va_t[j0:j0+2048], Dft_va[j0:j0+2048], Dit_va[j0:j0+2048], Cft_va[j0:j0+2048], Ctt_va[j0:j0+2048],
                                Dd_va[j0:j0+2048], Cd_va[j0:j0+2048], Dq_va_t[j0:j0+2048], Tq_va_t[j0:j0+2048], Gr_va_t[j0:j0+2048], Sp_va_t[j0:j0+2048]).cpu().numpy())
            val_20f += (base_va + np.concatenate(pv)) / 20.0
    print(f"  {name:26s} (20F, ep~{int(np.median(best_eps)):2d}): OOF={rmse(y_tr, oof):.5f} | Valid={rmse(y_va, val_20f):.5f} ({time.time()-t0:.1f}s)", flush=True)
    save_preds(name, oof, val_20f, {"oof": rmse(y_tr, oof), "valid": rmse(y_va, val_20f)})


train_dual_nbr("v5_gpu_dual_nbr_attn_20f", gp_tr, gp_va, epochs=18, batch_size=1024, lr=4e-4, wd=7e-2)
