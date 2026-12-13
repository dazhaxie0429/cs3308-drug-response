import os
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, GroupKFold

PROJECT_DIR = r"C:\Users\17507\.gemini\antigravity\scratch\cs3308-drug-response"
DATA_DIR = os.path.join(PROJECT_DIR, "data")
PRED_DIR = os.path.join(PROJECT_DIR, "predictions")
os.makedirs(PRED_DIR, exist_ok=True)


def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def load_data():
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    valid = pd.read_csv(os.path.join(DATA_DIR, "valid.csv"))
    test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    drugs = pd.read_csv(os.path.join(DATA_DIR, "drug_features.csv"))
    cells = pd.read_csv(os.path.join(DATA_DIR, "cell_features.csv"))

    # Canonical sorted IDs
    drug_ids = sorted(drugs["drug_id"].unique().tolist())
    cell_ids = sorted(cells["cell_id"].unique().tolist())
    known_cell_ids = sorted(train["cell_id"].unique().tolist())

    drug2idx = {d: i for i, d in enumerate(drug_ids)}
    cell2idx = {c: i for i, c in enumerate(cell_ids)}
    kcell2idx = {c: i for i, c in enumerate(known_cell_ids)}

    for df in (train, valid, test):
        df["d_idx"] = df["drug_id"].map(drug2idx).astype(np.int32)
        df["c_idx"] = df["cell_id"].map(cell2idx).astype(np.int32)
        df["kc_idx"] = df["cell_id"].map(kcell2idx).fillna(-1).astype(np.int32)

    drugs_sorted = drugs.set_index("drug_id").loc[drug_ids].reset_index()
    cells_sorted = cells.set_index("cell_id").loc[cell_ids].reset_index()
    kcells_sorted = cells.set_index("cell_id").loc[known_cell_ids].reset_index()

    return {
        "train": train,
        "valid": valid,
        "test": test,
        "drugs": drugs_sorted,
        "cells": cells_sorted,
        "kcells": kcells_sorted,
        "drug_ids": drug_ids,
        "cell_ids": cell_ids,
        "known_cell_ids": known_cell_ids,
        "drug2idx": drug2idx,
        "cell2idx": cell2idx,
        "kcell2idx": kcell2idx,
    }


def get_known_cell_folds(train_df, n_splits=5, seed=42):
    """
    Stratified by cell_id to mirror the exact train/valid/test_known split mechanism
    (each cell line has its drugs randomly partitioned across splits).
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.zeros(len(train_df), dtype=np.int32)
    for fold, (_, val_idx) in enumerate(skf.split(train_df, train_df["kc_idx"])):
        folds[val_idx] = fold
    return folds


def get_cell_blind_folds(train_df, n_splits=5):
    """GroupKFold by cell_id for evaluating extension (new_cell) models."""
    gkf = GroupKFold(n_splits=n_splits)
    folds = np.zeros(len(train_df), dtype=np.int32)
    for fold, (_, val_idx) in enumerate(gkf.split(train_df, groups=train_df["kc_idx"])):
        folds[val_idx] = fold
    return folds


def build_matrix(df, n_cells=491, n_drugs=232, col="target"):
    R = np.full((n_cells, n_drugs), np.nan, dtype=np.float64)
    R[df["kc_idx"].values, df["d_idx"].values] = df[col].values
    return R


def save_preds(name, oof_pred, valid_pred, meta=None):
    path = os.path.join(PRED_DIR, f"{name}.npz")
    np.savez_compressed(path, oof=np.asarray(oof_pred, dtype=np.float64),
                        valid=np.asarray(valid_pred, dtype=np.float64))
    if meta is not None:
        meta_path = os.path.join(PRED_DIR, f"{name}.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
    return path


def load_preds(name):
    path = os.path.join(PRED_DIR, f"{name}.npz")
    d = np.load(path)
    return d["oof"], d["valid"]
