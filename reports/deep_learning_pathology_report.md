# TerraSpectra — Phase 2 (Deep Models & Exploratory Pathology) Report

**Project:** TerraSpectra — Hyperspectral Crop Classification & Spectral Stress Analytics  
**Author:** Rohit Sahu  
**Branch:** `main`  
**Status:** Updated & Aligned with Leakage-Free Production Evaluation (`models/selected_model.json`)

---

## Scientific Scope & Ground-Truth Clarification

- **Real Ground-Truth Classification:** Supervised deep learning benchmarks in `src/terraspectra/models/` (`Spectral1DCNN`, `Spatial2DCNN`, `SpatialSpectral3DCNN`, `HybridSN`, `SpectralFormer`) are trained and evaluated on the **16 real AVIRIS Indian Pines crop/land-cover classes** using leakage-free **3-way Disjoint Parcel + Spatial Sub-block splits** and train-only `StandardScaler` / `PCA-30` fitting.
- **Exploratory Pathology & Forecasting Simulations:** Neither AVIRIS Indian Pines (June 1992) nor Salinas Valley (October 1998) contains verified pathogen/disease ground-truth labels or multi-temporal revisit dates. Accordingly, Section 4 below (`Composite DSI`, `Stage 0–3`, `RF-Phys`, and 2D Reaction-Diffusion PDE) documents **exploratory heuristic simulations** derived from narrowband spectral stress indices (`NDRE`, `PRI`, `PSRI`, `NDWI`, `REIP`) rather than field-measured disease labels.

---

## 1. Executive Summary & Phase 2 Objectives

1. **Leakage-Free Spatial-Spectral Deep Learning (`src/terraspectra/models/`):** Implemented and saved `Spectral1DCNN`, `Spatial2DCNN`, `SpatialSpectral3DCNN`, `HybridSN`, and `SpectralFormer` with weighted `CrossEntropyLoss` and validation-only checkpointing (`models/cnn/`, `models/dl/`).
2. **Quantifying the Spatial Leakage Cliff:** Confirmed across all 13 saved ML/DL models (`data/processed/unified_model_evaluation.json`) that naive random pixel splits inflate Macro-F1 by `+0.299` to `+0.644` via spatial autocorrelation leakage, while `9×9` spatial-patch DL models overfit field textures and degrade on completely unseen disjoint test parcels (`0.3492–0.3839` Test Macro-F1 vs. `0.5056` for `Random Forest (Unweighted)`).
3. **Exploratory Foundation & Domain Transfer Experiments (`scripts/transformers_mae_transfer.py`):** Explored `HyperspectralMAE` (70% token masking) and Correlation Alignment (CORAL) across Salinas Valley → Indian Pines (`2.33%` → `4.30%` OA).
4. **Auxiliary Biophysical Stress Indicators (`scripts/crop_disease_detection_forecasting.py`):** Computed narrowband indices (`NDRE`, `PRI`, `PSRI`, `NDWI`, `REIP`) and exploratory 2D Reaction-Diffusion simulations.

---

## 2. Verified Leakage-Free Deep Learning Benchmarks (Indian Pines, 16 Classes)

All deep learning models below were evaluated on the exact same 3-way Disjoint Parcel + Spatial Sub-block split (`models/preprocessing/disjoint_parcel_splits.npz`) with train-only `StandardScaler` / `PCA-30` fitting:

| Architecture | Input Modality | Val Macro-F1 | Disjoint Test Macro-F1 | Disjoint Test OA | Disjoint Test AA | Random Split Macro-F1 (Leaky) | Leakage Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Spectral 1D-CNN (Unweighted)** | 200-D Spectrum | 0.4861 | **0.4191** | **0.3575** | 0.4671 | 0.7867 | +0.3676 |
| **Spectral 1D-CNN (Weighted)** | 200-D Spectrum | 0.4448 | 0.3940 | 0.3396 | **0.5091** | 0.7994 | +0.4054 |
| **HybridSN 3D-2D (Weighted)** | 9×9×30 PCA Patch | 0.5738 | 0.3839 | 0.2524 | 0.4790 | 0.9995 | +0.6156 |
| **Spatial 2D-CNN (Weighted)** | 9×9×30 PCA Patch | **0.6352** | 0.3802 | 0.2555 | 0.5056 | 0.9981 | +0.6179 |
| **Spatial 2D-CNN (Unweighted)** | 9×9×30 PCA Patch | 0.6276 | 0.3779 | 0.2438 | 0.4787 | 0.9981 | +0.6202 |
| **Spatial-Spectral 3D-CNN (Weighted)** | 9×9×30 PCA Patch | 0.5232 | 0.3553 | 0.2381 | 0.4476 | 0.9848 | +0.6295 |
| **SpectralFormer ViT (Weighted)** | 9×9×30 PCA Patch | 0.5456 | 0.3492 | 0.2489 | 0.4573 | 0.9931 | +0.6439 |

**Key Finding:** Under strict parcel-disjoint testing, single-spectrum models (`Random Forest (Unweighted)` `0.5056` Macro-F1; `Spectral 1D-CNN` `0.4191` Macro-F1) generalize better to unseen parcels than `9×9` patch architectures (`0.3492–0.3839`), which memorize spatial neighborhood texture.

---

## 3. Exploratory Transformer & Domain Transfer Experiments

- **Hyperspectral Masked Autoencoder (`scripts/transformers_mae_transfer.py`):** Pre-trained on unlabeled Indian Pines `7×7×30` tokens with 70% masking ratio (`HS-MAE`) to explore representation learning prior to supervised fine-tuning (`data/processed/transformer_benchmark_results.json`).
- **Cross-Scene CORAL Adaptation:** Evaluated domain shift from Salinas Valley (`3.7 m` GSD) to Indian Pines (`20.0 m` GSD), observing zero-shot collapse (`2.33%` OA) and modest covariance alignment improvement (`4.30%` OA).

---

## 4. Exploratory Biophysical Stress Indexing & PDE Simulations

> **Note:** The DSI staging and PDE spread modules below operate on **formula-derived quartiles** of narrowband indices rather than real field-measured pathogen labels.

### 4.1. Auxiliary Composite Spectral Stress Formula
$$DSI = \mathrm{clip}\left(0.35 \cdot (1 - \widetilde{NDRE}) + 0.25 \cdot \widetilde{PSRI} + 0.20 \cdot (1 - \widetilde{PRI}) + 0.20 \cdot (1 - \widetilde{NDWI}),\ 0.0,\ 1.0\right)$$

- Heuristic buckets (`Stage 0` `< 0.25`, `Stage 1` `0.25–0.50`, `Stage 2` `0.50–0.75`, `Stage 3` `≥ 0.75`) are computed from the same spectral indices used as model inputs in the exploratory script (`scripts/crop_disease_detection_forecasting.py`), explaining why `RF-Phys` (`95.78%`) and `SpectralFormer-Disease` (`95.04%`) reproduce the formula buckets rather than representing real pathogen classification accuracy.
- **Reaction-Diffusion Simulation:** Parameterized 2D spatial dispersion model ($D = 0.12\text{ px}^2/\text{day}$, $r = 0.08\text{ day}^{-1}$) projecting hypothetical 14-day risk surfaces under simulated microclimate inputs.

---

## 5. Production & Exploratory Artifacts

- **Production Modules & Weights:** `src/terraspectra/models/` (`cnn.py`, `spatial_spectral.py`, `trainer.py`), `scripts/train_cnn.py`, `scripts/train_dl.py`, `scripts/evaluate_models.py`, `models/cnn/*.pt`, `models/dl/*.pt`, `models/selected_model.json`.
- **Exploratory Scripts & Notebooks:** `scripts/deep_learning_spatial_spectral.py`, `scripts/transformers_mae_transfer.py`, `scripts/crop_disease_detection_forecasting.py`, and corresponding notebooks in `notebooks/`.
- **Outputs:** `data/processed/cnn_benchmark.*`, `data/processed/dl_benchmark.*`, `data/processed/unified_model_evaluation.*`, and figures in `reports/figures/`.
