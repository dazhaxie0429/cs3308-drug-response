# CS3308-01 Drug Response Prediction in Cancer Cell Lines

Local zero-leakage modeling and multi-paradigm ensemble solution for the **CS3308-01 Machine Learning Course Project** (predicting standardized cancer cell line drug response across 491 known cell lines × 232 drugs, evaluated by RMSE).

> **Strict Validation Protocol**: All models, feature pipelines, scalers, and ensemble weights are trained strictly on `train.csv` (64,928 drug–cell pairs) ONLY. `valid.csv` (17,438 pairs, 0 overlap with `train.csv`) is held out strictly for honest local evaluation.

---

## Key Results Progression (Local `valid.csv` RMSE, Lower is Better)

| Stage / Family | Representative Model | Internal CV (OOF) | Local `valid.csv` RMSE |
| :--- | :--- | :---: | :---: |
| 0. Baseline | Train Cell Mean | — | `0.76779` |
| 1. Low-Rank MF | Unbiased Soft-Impute ($\lambda=6$) | `0.63635` (10F) | `0.62240` |
| 2. Full-Rank Probabilistic | Clean Student-t EM ($\nu=35, cp=1.35$) | `0.61889` (10F) | `0.60173` |
| 3. Multi-Kernel GP | 3-Pass Heteroscedastic Multi-Kernel GP (`m_gp3`) | `0.60340` (20F) | `0.59448` |
| 4. Entry-Wise Robust GP | Student-t IRLS Multi-Kernel GP (`irls_st4_p3`) | `0.60304` (20F) | `0.59439` |
| 5. Pure Kernel 2D Tensor GP | 2-Stage 2D Kronecker Residual GP (`m30_gp3_plus_2dkron`) | — | `0.59018` |
| 6. V1 Residual GBDT (5F) | `m25_res_catboost` | — | `0.58439` |
| 7. V2 10F GBDT + 2D Smoother | `v2_xgb_d6` / 6-model blend + 2D NW | `0.58933` (10F) | `0.58157` / `0.58059` |
| 8. V4 Zero-Inversion (10F) | `v4_lgb_d7_deep` (dropped `cell_id`/cluster leakage) | `0.59114` (10F) | `0.57816` |
| 9. **V5 20F LightGBM (11 models)** | `v5_lgb_d7_irls` / `v5_lgb_p20_2dkron_2s` (`0.57656`) | `0.58291` (Nested) | `0.57657` |
| 10. **V5 20F GPU XGBoost (6 models)** | `v5_xgb_d5_20f` (`0.57690`) | `0.58327` (Nested) | `0.57696` |
| 11. **V5 One-Hot CatBoost (3 models)** | `v5_cat_oh_d7_irls` (`0.57732`) | `0.58337` (Nested) | `0.57738` |
| 12. **V5 GPU Neural & Transformers (5 models)** | 20F Semantic FT-Transformer v2 (`0.57816`) + TabM + Dual-Nbr Attn (OOF-calibrated) | `0.58254` (Nested) | `0.57739` |
| 13. **Level-3 Nested 10F Stacking (25 models)** | 4-Family Regularized Simplex / Balanced Prior | `0.58184` | **`0.57643`** (`0.57636`) |
| 14. **Final Champion (L3 + Stage-2 Multi-View 2D Kron GP)** | Internal zero-leak `Val_in` winner `M5` (`M3` reaches `0.57563`) | — | **`0.57573`** (`M3: 0.57563`) |

- **Extension Task — Cell-Blind (`new_cell`) 5-Fold GroupKFold CV**: **`0.86792`** (`mt_svd_krr`, multi-task SVD-denoised multi-kernel omics KRR in `src/model_cell_blind_final.py`).

---

## Core Technical Innovations

1. **Zero-Inversion Feature Auditing (V4)**: Identified and removed small-block LOO sum-inversion leakage (`cell_id`, cluster means, `same_tis`, `u_svd`, raw omics PCs), dropping single-model Valid RMSE by `-0.004`.
2. **20-Fold Nested Feature Engineering (V5, 271 features, 95% context density)**:
   - Exact nested 20-fold split (`folds_20 // 2 == folds_10`) narrowing density covariate shift from 58.5% to 61.75% (vs 65.0% in `valid.csv`).
   - 3-Pass Multi-Kernel Hetero-GP, Entry-Wise Bayesian Student-t IRLS GP, 3-Pass Multi-Kernel + 2D Kronecker Gaussian Copula GP with 21-point Gauss-Hermite quadrature, Drug & Cell-Side Exact Schur Kriging Weight Decompositions, Soft Negative-Tail Co-Sensitivity Kernels, Zero-Leak Exact-LOO 2D Bicluster Smoothers, and Rare Oncogene Biomarker Projections.
3. **True 5-Paradigm Diversity**:
   - Kernel/Probabilistic GPs + Leaf-wise LightGBM + Depth-wise GPU XGBoost + One-Hot Direct-Split CatBoost (`one_hot_max_size=250`, eliminating CTR OOF distortion) + GPU Deep Learning (20F Semantic Feature-Group FT-Transformer v2, ICLR 2025 TabM BatchEnsemble, Dual-Neighbor Cross-Attention Pooling).
4. **Stage-2 Multi-View 2D Kronecker Residual GP**: Applied to Level-3 ensemble residuals `E = y - P_L3` with strictly zero-leak internal holdout (`Val_in`) kernel selection (`Std 2D + Tail Co-Sensitivity + Omics × Drug + Signed Odd-Power + Drug-FP`).

---

## Repository Structure

```text
.
├── data/                        # Competition CSV files (train/valid/test/features)
├── predictions/                 # Saved OOF & Valid .npz/.json predictions for all models + final_champion
├── src/
│   ├── utils.py                 # Canonical ID mappings, stratified CV folds, metrics, prediction I/O
│   ├── build_v5_20fold_features.py   # Full 20-fold V5 zero-leak feature builder (271 cols -> data_cache/)
│   ├── build_dual_nbr_tensors.py     # Auto-builder for Top-32 Drug & Cell Schur neighbor tensors (~50s)
│   ├── train_v5_trees_cpu.py         # V5 20F/10F LightGBM suite
│   ├── train_v5_lgb_20f_purebag.py   # Pure 20F multi-seed bagged LightGBM suite
│   ├── train_v5_cat_onehot.py        # One-Hot direct-split CatBoost suite
│   ├── train_v5_gpu_suite.py         # V5 GPU XGBoost + TabM + DCNv2 + FT-Transformer
│   ├── train_v5_transformers_gpu.py  # 20F Semantic FT-Transformer v2 + Dual-Neighbor Attention-Pool
│   ├── train_v5_gpu_final_boosters.py# Pure 20F multi-seed GPU XGBoost
│   ├── build_final_champion.py       # Final Level-3 calibrated stacking + Stage-2 Multi-View 2D Kron GP + Audit
│   └── model_cell_blind_final.py     # Cell-Blind (new_cell) 5-Fold GroupKFold multi-paradigm benchmark
├── eda.py / eda_deep.py         # Exploratory data analysis scripts
├── requirements.txt
└── README.md
```

---

## Quick Reproduction

Install dependencies:
```bash
pip install -r requirements.txt
```

### Option A: Fast Reproduction (~30 seconds, no `data_cache/` needed)
Reproduce the final Level-3 + Stage-2 champion (**`0.57573`** on `valid.csv`, `M3: 0.57563`) immediately using the saved `predictions/`:
```bash
python -u src/build_final_champion.py
```

### Option B: Full From-Scratch Training (rebuilds all caches automatically)
> Note: `data_cache/` is excluded from Git to keep the repo lightweight (~70 MB). All feature caches and dual-neighbor tensors are automatically regenerated into `data_cache/` by the scripts below. If you also want to regenerate the two standalone Level-1 inputs (`m18_dual_nbr_transformer` and `m27_perdrug_svr`) from raw `data/`, run `src/model_topk_attn_gpu.py` and `src/model_copula_matern_svr.py` first.

```bash
python -u src/build_v5_20fold_features.py
python -u src/train_v5_trees_cpu.py
python -u src/train_v5_lgb_20f_purebag.py
python -u src/train_v5_cat_onehot.py
python -u src/train_v5_gpu_suite.py
python -u src/train_v5_gpu_final_boosters.py
python -u src/train_v5_transformers_gpu.py
python -u src/build_final_champion.py
```
