import os
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

DATA_DIR = r"C:\Users\17507\.gemini\antigravity\scratch\cs3308-drug-response\data"
train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
valid = pd.read_csv(os.path.join(DATA_DIR, "valid.csv"))
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
drugs = pd.read_csv(os.path.join(DATA_DIR, "drug_features.csv"))
cells = pd.read_csv(os.path.join(DATA_DIR, "cell_features.csv"))

piv = train.pivot(index="cell_id", columns="drug_id", values="target")
R = piv.values  # 491 x 232 with NaNs
M = ~np.isnan(R)

print("=== MISSINGNESS & COVERAGE ===")
cell_obs = M.sum(axis=1)
drug_obs = M.sum(axis=0)
print("Cells with < 50 train drugs:", (cell_obs < 50).sum(), "counts:", np.sort(cell_obs[cell_obs < 50]))
print("Cells with 50..100 train drugs:", ((cell_obs >= 50) & (cell_obs < 100)).sum())
print("Drugs with < 150 train cells:", (drug_obs < 150).sum(), "counts:", np.sort(drug_obs[drug_obs < 150]))

# Pairwise drug-drug Pearson correlations (using overlapping cells)
corr_df = piv.corr(min_periods=20)
corr_mat = corr_df.values.copy()
np.fill_diagonal(corr_mat, np.nan)
max_corr = np.nanmax(corr_mat, axis=1)
top3_corr = np.sort(np.nan_to_num(corr_mat, nan=-1.0), axis=1)[:, -3:]
print("\n=== DRUG-DRUG CORRELATION STRUCTURE ===")
print("Per-drug max corr with another drug: min=%.3f, q25=%.3f, med=%.3f, q75=%.3f, max=%.3f" % (
    np.nanmin(max_corr), np.nanpercentile(max_corr, 25), np.nanmedian(max_corr), np.nanpercentile(max_corr, 75), np.nanmax(max_corr)
))
print("Drugs with max_corr > 0.80:", (max_corr > 0.80).sum())
print("Drugs with max_corr > 0.70:", (max_corr > 0.70).sum())
print("Drugs with max_corr < 0.40:", (max_corr < 0.40).sum())
print("Median of 3rd-highest drug corr:", np.median(top3_corr[:, 0]))

# Subtract cell mean first, then check residual drug-drug correlations!
cell_means = np.nanmean(R, axis=1, keepdims=True)
R_res = R - cell_means
piv_res = pd.DataFrame(R_res, index=piv.index, columns=piv.columns)
corr_res = piv_res.corr(min_periods=20).values.copy()
np.fill_diagonal(corr_res, np.nan)
max_corr_res = np.nanmax(corr_res, axis=1)
print("\n=== RESIDUAL (AFTER CELL MEAN) DRUG-DRUG CORR ===")
print("Per-drug max residual corr: min=%.3f, q25=%.3f, med=%.3f, q75=%.3f, max=%.3f" % (
    np.nanmin(max_corr_res), np.nanpercentile(max_corr_res, 25), np.nanmedian(max_corr_res), np.nanpercentile(max_corr_res, 75), np.nanmax(max_corr_res)
))
print("Drugs with max_res_corr > 0.70:", (max_corr_res > 0.70).sum())
print("Drugs with max_res_corr > 0.50:", (max_corr_res > 0.50).sum())
print("Drugs with max_res_corr < 0.25:", (max_corr_res < 0.25).sum())

# Pairwise cell-cell correlations on residual
corr_cell = piv_res.T.corr(min_periods=20).values.copy()
np.fill_diagonal(corr_cell, np.nan)
max_cc = np.nanmax(corr_cell, axis=1)
print("\n=== RESIDUAL CELL-CELL CORR ===")
print("Per-cell max residual corr: min=%.3f, q25=%.3f, med=%.3f, q75=%.3f, max=%.3f" % (
    np.nanmin(max_cc), np.nanpercentile(max_cc, 25), np.nanmedian(max_cc), np.nanpercentile(max_cc, 75), np.nanmax(max_cc)
))

# Check drug-fingerprint similarity vs drug-response correlation
drug_ids = list(piv.columns)
drugs_idx = drugs.set_index("drug_id").loc[drug_ids]
FP = drugs_idx.values.astype(np.float64)
# Tanimoto similarity
dot = FP @ FP.T
norms = FP.sum(axis=1)
tanimoto = dot / np.maximum(norms[:, None] + norms[None, :] - dot, 1e-8)
iu = np.triu_indices(len(drug_ids), k=1)
mask_fin = np.isfinite(corr_mat[iu]) & np.isfinite(corr_res[iu])
print("\n=== FINGERPRINT TANIMOTO VS RESPONSE CORR ===")
print("Corr(Tanimoto, raw drug corr):", np.corrcoef(tanimoto[iu][mask_fin], corr_mat[iu][mask_fin])[0, 1])
print("Corr(Tanimoto, res drug corr):", np.corrcoef(tanimoto[iu][mask_fin], corr_res[iu][mask_fin])[0, 1])
high_tan = tanimoto[iu][mask_fin] > 0.5
print(f"Pairs with Tanimoto > 0.5: n={high_tan.sum()}, mean raw corr={corr_mat[iu][mask_fin][high_tan].mean():.3f}, mean res corr={corr_res[iu][mask_fin][high_tan].mean():.3f}")

# Check cell-feature similarity vs cell-response correlation
cell_ids = list(piv.index)
cells_idx = cells.set_index("cell_id").loc[cell_ids]
expr_cols = [c for c in cells.columns if c.startswith("expr_")]
cnv_cols = [c for c in cells.columns if c.startswith("cnv_")]
mut_cols = [c for c in cells.columns if c.startswith("mut_")]

for name, cols in [("expr", expr_cols), ("cnv", cnv_cols), ("mut", mut_cols), ("all_num", expr_cols+cnv_cols+mut_cols)]:
    X = cells_idx[cols].values.astype(np.float64)
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    csim = Xn @ Xn.T
    iu_c = np.triu_indices(len(cell_ids), k=1)
    m_c = np.isfinite(corr_cell[iu_c])
    r_c = np.corrcoef(csim[iu_c][m_c], corr_cell[iu_c][m_c])[0, 1]
    print(f"Cell {name:8s} cosine sim vs res response corr: r = {r_c:.4f}")

# Check tissue_id signal!
tissues = cells_idx["tissue_id"].values
same_t = (tissues[:, None] == tissues[None, :])[iu_c][m_c]
print(f"Same tissue mean res response corr: {corr_cell[iu_c][m_c][same_t].mean():.4f} vs diff tissue: {corr_cell[iu_c][m_c][~same_t].mean():.4f}")

# Check per-drug skewness & kurtosis in train (targeted vs cytotoxic drugs)
drug_skew = piv.skew()
drug_kurt = piv.kurt()
print("\n=== PER-DRUG DISTRIBUTION SHAPE ===")
print("Drug skewness quantiles:", drug_skew.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).to_dict())
print("Drug kurtosis quantiles:", drug_kurt.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).to_dict())

# Check if cell_features variance decreases with PC index
print("\n=== CELL PC VARIANCES (first 5 and last 5) ===")
for prefix, cols in [("expr", expr_cols), ("cnv", cnv_cols), ("mut", mut_cols)]:
    stds = cells[cols].std().values
    print(f"  {prefix}: first5={np.round(stds[:5], 2)}, last5={np.round(stds[-5:], 2)}")

# Check how well tissue_id + cell_features predict cell mean (unseen cells!)
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
X_cell = pd.get_dummies(cells_idx[["tissue_id"] + expr_cols + cnv_cols + mut_cols], columns=["tissue_id"], drop_first=False).values.astype(np.float64)
y_cmean = np.nanmean(R, axis=1)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros_like(y_cmean)
for tr_i, va_i in kf.split(X_cell):
    m = RidgeCV(alphas=np.logspace(0, 5, 25))
    m.fit(X_cell[tr_i], y_cmean[tr_i])
    oof[va_i] = m.predict(X_cell[va_i])
print(f"\nCell mean 5-fold CV R2 from cell_features: {1 - np.mean((y_cmean - oof)**2)/np.var(y_cmean):.4f}, RMSE: {np.sqrt(np.mean((y_cmean - oof)**2)):.4f} (std={np.std(y_cmean):.4f})")

# Check if drug_id or cell_id numerical order has any correlation with features or target
d_num = np.array([int(d[1:]) for d in drug_ids])
c_num = np.array([int(c[1:]) for c in cell_ids])
print("\n=== ID ORDERING SANITY CHECK ===")
print("Corr(cell_num, cell_mean):", np.corrcoef(c_num, y_cmean)[0, 1])
print("Corr(cell_num, expr_000):", np.corrcoef(c_num, cells_idx["expr_000"].values)[0, 1])
print("Corr(drug_num, drug_obs_count):", np.corrcoef(d_num, drug_obs)[0, 1])
print("Corr(cell_num, cell_obs_count):", np.corrcoef(c_num, cell_obs)[0, 1])

# Check sample_id ordering across train/valid/test
all_s = pd.concat([
    train[["sample_id", "drug_id", "cell_id"]].assign(split="train"),
    valid[["sample_id", "drug_id", "cell_id"]].assign(split="valid"),
    test[["sample_id", "drug_id", "cell_id", "setting"]].assign(split=lambda d: "test_" + d["setting"]).drop(columns=["setting"])
])
all_s["sid_num"] = all_s["sample_id"].str[1:].astype(int)
print("\n=== SAMPLE_ID SUMMARY ===")
print(all_s.groupby("split")["sid_num"].agg(["count", "min", "median", "max"]))
