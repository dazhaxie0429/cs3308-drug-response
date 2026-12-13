import os
import numpy as np
import pandas as pd

DATA_DIR = r"C:\Users\17507\.gemini\antigravity\scratch\cs3308-drug-response\data"

train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
valid = pd.read_csv(os.path.join(DATA_DIR, "valid.csv"))
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
drugs = pd.read_csv(os.path.join(DATA_DIR, "drug_features.csv"))
cells = pd.read_csv(os.path.join(DATA_DIR, "cell_features.csv"))
sub = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"))

print("=== SHAPES & COLUMNS ===")
for name, df in [("train", train), ("valid", valid), ("test", test), ("drugs", drugs), ("cells", cells), ("sub", sub)]:
    print(f"{name}: {df.shape}, nulls={df.isna().sum().sum()}, cols={list(df.columns[:8])}{'...' if len(df.columns)>8 else ''}")
    print(df.head(2))
    print()

print("=== TEST SETTINGS ===")
print(test["setting"].value_counts())

test_known = test[test["setting"] == "known_cell"]
test_new = test[test["setting"] == "new_cell"]

print("\n=== UNIQUE DRUGS & CELLS ===")
for name, df in [("train", train), ("valid", valid), ("test_known", test_known), ("test_new", test_new), ("drugs", drugs), ("cells", cells)]:
    nd = df["drug_id"].nunique() if "drug_id" in df.columns else "-"
    nc = df["cell_id"].nunique() if "cell_id" in df.columns else "-"
    print(f"{name:12s}: n_rows={len(df):6d}, n_drugs={str(nd):>4s}, n_cells={str(nc):>4s}")

train_drugs = set(train["drug_id"])
valid_drugs = set(valid["drug_id"])
tk_drugs = set(test_known["drug_id"])
tn_drugs = set(test_new["drug_id"])
all_drugs = set(drugs["drug_id"])

train_cells = set(train["cell_id"])
valid_cells = set(valid["cell_id"])
tk_cells = set(test_known["cell_id"])
tn_cells = set(test_new["cell_id"])
all_cells = set(cells["cell_id"])

print("\n=== SET OVERLAPS ===")
print("valid_drugs - train_drugs:", len(valid_drugs - train_drugs))
print("tk_drugs - train_drugs:", len(tk_drugs - train_drugs))
print("tn_drugs - train_drugs:", len(tn_drugs - train_drugs))
print("all_drugs - train_drugs:", len(all_drugs - train_drugs))
print("valid_cells - train_cells:", len(valid_cells - train_cells))
print("tk_cells - train_cells:", len(tk_cells - train_cells))
print("tn_cells & train_cells:", len(tn_cells & train_cells))
print("all_cells - (train_cells | tn_cells):", len(all_cells - (train_cells | tn_cells)))

# Check pair overlaps
tr_pairs = set(zip(train["drug_id"], train["cell_id"]))
va_pairs = set(zip(valid["drug_id"], valid["cell_id"]))
tk_pairs = set(zip(test_known["drug_id"], test_known["cell_id"]))
tn_pairs = set(zip(test_new["drug_id"], test_new["cell_id"]))
print("pair overlaps tr&va, tr&tk, va&tk:", len(tr_pairs & va_pairs), len(tr_pairs & tk_pairs), len(va_pairs & tk_pairs))
print("unique pairs vs len:", len(tr_pairs) == len(train), len(va_pairs) == len(valid), len(tk_pairs) == len(test_known), len(tn_pairs) == len(test_new))

print("\n=== TARGET STATS ===")
for name, s in [("train", train["target"]), ("valid", valid["target"])]:
    print(f"{name}: mean={s.mean():.5f}, std={s.std():.5f}, min={s.min():.4f}, q01={s.quantile(0.01):.4f}, q50={s.median():.4f}, q99={s.quantile(0.99):.4f}, max={s.max():.4f}, skew={s.skew():.4f}, kurt={s.kurt():.4f}")

# Per-drug target mean & std in train and valid
tr_drug_stats = train.groupby("drug_id")["target"].agg(["count", "mean", "std"])
va_drug_stats = valid.groupby("drug_id")["target"].agg(["count", "mean", "std"])
print("\nPer-drug train mean range:", tr_drug_stats["mean"].min(), tr_drug_stats["mean"].max())
print("Per-drug train std range:", tr_drug_stats["std"].min(), tr_drug_stats["std"].max())
print("Per-drug valid mean stats:\n", va_drug_stats["mean"].describe())
print("Per-drug valid std stats:\n", va_drug_stats["std"].describe())

# Per-cell target mean & std in train and valid
tr_cell_stats = train.groupby("cell_id")["target"].agg(["count", "mean", "std"])
va_cell_stats = valid.groupby("cell_id")["target"].agg(["count", "mean", "std"])
tk_cell_counts = test_known.groupby("cell_id").size()
tn_cell_counts = test_new.groupby("cell_id").size()
print("\nPer-cell counts in train:\n", tr_cell_stats["count"].describe())
print("Per-cell counts in valid:\n", va_cell_stats["count"].describe())
print("Per-cell counts in test_known:\n", tk_cell_counts.describe())
print("Per-cell counts in test_new:\n", tn_cell_counts.describe())

# Per-drug counts
tr_drug_counts = train.groupby("drug_id").size()
va_drug_counts = valid.groupby("drug_id").size()
tk_drug_counts = test_known.groupby("drug_id").size()
tn_drug_counts = test_new.groupby("drug_id").size()
print("\nPer-drug counts train/valid/tk/tn:")
for name, c in [("train", tr_drug_counts), ("valid", va_drug_counts), ("test_known", tk_drug_counts), ("test_new", tn_drug_counts)]:
    print(f"  {name:10s}: min={c.min()}, q25={c.quantile(0.25):.1f}, med={c.median():.1f}, q75={c.quantile(0.75):.1f}, max={c.max()}")

# Matrix coverage for known cells
total_possible_known = len(train_cells) * len(train_drugs)
observed_known = len(train) + len(valid) + len(test_known)
print(f"\nKnown matrix: {len(train_cells)} cells x {len(train_drugs)} drugs = {total_possible_known} entries")
print(f"  train={len(train)} ({len(train)/total_possible_known:.3f}), valid={len(valid)} ({len(valid)/total_possible_known:.3f}), test_known={len(test_known)} ({len(test_known)/total_possible_known:.3f})")
print(f"  sum(train+valid+test_known)={observed_known} ({observed_known/total_possible_known:.3f})")

# Ratios per cell and per drug between train, valid, test_known
ratio_cell = pd.DataFrame({
    "tr": tr_cell_stats["count"],
    "va": va_cell_stats["count"],
    "tk": tk_cell_counts
}).fillna(0)
ratio_cell["tot"] = ratio_cell.sum(axis=1)
ratio_cell["tr_frac"] = ratio_cell["tr"] / ratio_cell["tot"]
ratio_cell["va_frac"] = ratio_cell["va"] / ratio_cell["tot"]
ratio_cell["tk_frac"] = ratio_cell["tk"] / ratio_cell["tot"]
print("\nCell split fractions (tr/va/tk of total present per cell):")
print(ratio_cell[["tot", "tr_frac", "va_frac", "tk_frac"]].describe())

ratio_drug = pd.DataFrame({
    "tr": tr_drug_counts,
    "va": va_drug_counts,
    "tk": tk_drug_counts
}).fillna(0)
ratio_drug["tot"] = ratio_drug.sum(axis=1)
ratio_drug["tr_frac"] = ratio_drug["tr"] / ratio_drug["tot"]
ratio_drug["va_frac"] = ratio_drug["va"] / ratio_drug["tot"]
ratio_drug["tk_frac"] = ratio_drug["tk"] / ratio_drug["tot"]
print("\nDrug split fractions (tr/va/tk of total present per drug):")
print(ratio_drug[["tot", "tr_frac", "va_frac", "tk_frac"]].describe())

# Check cell features & tissue_id
print("\n=== CELL FEATURES ===")
print("cell feature cols prefixes:", pd.Series([c.split("_")[0] for c in cells.columns]).value_counts().to_dict())
print("tissue_id nunique:", cells["tissue_id"].nunique())
t_tr = cells[cells["cell_id"].isin(train_cells)]["tissue_id"].value_counts()
t_tn = cells[cells["cell_id"].isin(tn_cells)]["tissue_id"].value_counts()
t_unseen = set(cells[cells["cell_id"].isin(tn_cells)]["tissue_id"]) - set(cells[cells["cell_id"].isin(train_cells)]["tissue_id"])
print("tissues in test_new not in train:", t_unseen)
cell_num_cols = [c for c in cells.columns if c not in ["cell_id", "tissue_id"]]
print("cell num cols count:", len(cell_num_cols))
print("cell num cols std min/med/max:", cells[cell_num_cols].std().min(), cells[cell_num_cols].std().median(), cells[cell_num_cols].std().max())
print("cell num cols mean abs max:", cells[cell_num_cols].mean().abs().max())

# Check drug features
print("\n=== DRUG FEATURES ===")
drug_num_cols = [c for c in drugs.columns if c != "drug_id"]
D = drugs[drug_num_cols].values
print("drug feature unique values:", np.unique(D))
print("constant drug bits:", ((D.sum(axis=0) == 0) | (D.sum(axis=0) == len(D))).sum())
print("drug bit density mean/min/max:", D.mean(), D.mean(axis=1).min(), D.mean(axis=1).max())
# Check duplicate drug fingerprints
_, counts_fp = np.unique(D, axis=0, return_counts=True)
print("duplicate drug fingerprints count:", (counts_fp > 1).sum(), "max dup:", counts_fp.max())

# Check SVD spectrum of train matrix (zero-filled)
piv = train.pivot(index="cell_id", columns="drug_id", values="target")
R_zero = piv.fillna(0.0).values
s = np.linalg.svd(R_zero, compute_uv=False)
var_ratio = np.cumsum(s**2) / np.sum(s**2)
print("\n=== ZERO-FILLED MATRIX SVD SPECTRUM ===")
for k in [1, 2, 5, 10, 15, 20, 30, 50, 80, 100]:
    print(f"  k={k:3d}: s_k={s[k-1]:6.2f}, cum_energy={var_ratio[k-1]:.4f}")

# Check variance decomposition: cell mean baseline on valid
va_merged = valid.merge(tr_cell_stats[["mean"]].rename(columns={"mean": "cell_mean"}), on="cell_id", how="left")
rmse_zero = np.sqrt(np.mean((valid["target"] - 0.0)**2))
rmse_cell_mean = np.sqrt(np.mean((va_merged["target"] - va_merged["cell_mean"])**2))
print(f"\n=== TRIVIAL BASELINES ON VALID ===")
print(f"Predict 0 (drug train mean): RMSE = {rmse_zero:.5f}")
print(f"Predict train cell mean:     RMSE = {rmse_cell_mean:.5f}")

# Check correlation between train cell mean and valid cell mean
cm = pd.DataFrame({"tr": tr_cell_stats["mean"], "va": va_cell_stats["mean"]}).dropna()
print(f"Corr(train cell mean, valid cell mean) = {cm.corr().iloc[0,1]:.4f}")
