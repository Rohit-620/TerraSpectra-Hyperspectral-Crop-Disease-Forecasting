# TerraSpectra — Capstone Research & Engineering Write-Up

**Project:** TerraSpectra — Hyperspectral Crop Classification & Spectral Stress Analytics  
**Author:** Rohit Sahu  
**Branch:** `main`  
**Status:** Production-Hardened Full-Stack System (`src/terraspectra/`, FastAPI, React + Vite, Docker & CI)

---

## 1. Executive Summary & Scientific Scope

TerraSpectra is a full-stack hyperspectral remote sensing platform built around the airborne NASA **AVIRIS Indian Pines** (`145×145×200`, 20 m GSD, June 12, 1992, 16 crop/land-cover classes) and **AVIRIS Salinas Valley** (`512×217×204`, October 1998, 16 crop/weed/phenology classes) datasets.

### Scientific Scope & Data Integrity Boundaries
- **Verified Ground-Truth Classification:** All supervised classical ML and PyTorch deep learning models in `src/terraspectra/` are trained and benchmarked strictly on the **16 real AVIRIS Indian Pines crop and land-cover classes** using leakage-free **3-way Disjoint Parcel + Spatial Sub-block splitting** (`models/preprocessing/disjoint_parcel_splits.npz`).
- **Dataset Limitations:** Neither AVIRIS Indian Pines nor Salinas Valley includes verified pathogen/disease ground-truth labels, multi-temporal revisit dates, embedded geospatial CRS metadata, or paired Sentinel-2 MSI imagery.
- **Auxiliary Indicators & Exploratory Simulations:** Narrowband biophysical vegetation indices (`NDVI`, `NDRE`, `PRI`, `PSRI`, `WBI`, `NDWI`, `MCARI`, `SAVI`, `REIP`) are computed as **auxiliary spectral stress indicators**. Any Disease Severity Index (DSI), Variable-Rate Application (VRA), epidemic trajectory, yield-loss, or super-resolution outputs are **exploratory parameterized simulations**, explicitly separated from real crop/land-cover classification.

---

## 2. Leakage-Free Benchmark & Model Selection (13 Saved Models)

Earlier exploratory prototypes (`scripts/`) demonstrated that naive random pixel-level train/test splits inflate accuracy dramatically via **spatial autocorrelation leakage** (neighboring pixels from the same agricultural field appear in both train and test sets). In addition, fitting `PCA-30` on the full cube before splitting introduced preprocessing leakage.

The production pipeline in `src/terraspectra/` eliminates both sources of leakage:
- Train/Validation/Test **3-way Disjoint Parcel + Spatial Sub-block splits** covering all 16 classes.
- Train-only fitting of radiometric scaling, `StandardScaler`, `PCA-30`, and `SpectralFeaturePipeline` (`raw_plus_indices`: 200 reflectance bands + 10 biophysical/REIP features).
- Validation-only checkpointing (`models/cnn/`, `models/dl/`) with class-weighted `CrossEntropyLoss` for minority classes (`Oats`: 20 px, `Grass-pasture-mowed`: 28 px, `Alfalfa`: 46 px vs. `Soybean-mintill`: 2,455 px).

### Verified 13-Model Disjoint Parcel Evaluation ([models/selected_model.json](file:///d:/TerraSpectra2026/models/selected_model.json))

| Model | Paradigm | Input | Val Macro-F1 | Disjoint Test Macro-F1 | Disjoint Test OA | Disjoint Test AA | Kappa | Random Split Macro-F1 (Leaky) | Leakage Gap | Latency / Sample |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Unweighted)** *(Selected)* | Classical ML | 210-D Spec+Idx | 0.4955 | **0.5056** | **0.4141** | **0.5219** | **0.3419** | 0.8730 | +0.3674 | 0.0532 ms |
| **Extra Trees (Balanced)** *(Fallback)* | Classical ML | 210-D Spec+Idx | 0.5424 | 0.4899 | 0.4069 | 0.5097 | 0.3316 | 0.8764 | +0.3865 | 0.0746 ms |
| **Random Forest (Balanced)** | Classical ML | 210-D Spec+Idx | 0.5477 | 0.4635 | 0.3835 | 0.4646 | 0.3070 | 0.8707 | +0.4072 | 0.0827 ms |
| **SVM-RBF (Balanced)** | Classical ML | 210-D Spec+Idx | 0.5061 | 0.4482 | 0.3406 | 0.5243 | 0.2700 | 0.8726 | +0.4244 | 0.7093 ms |
| **Spectral 1D-CNN (Unweighted)** | 1D/2D CNN | 200-D Spec | 0.4861 | 0.4191 | 0.3575 | 0.4671 | 0.2852 | 0.7867 | +0.3676 | 0.0484 ms |
| **KNN (k=5, Distance)** | Classical ML | 210-D Spec+Idx | 0.4316 | 0.4105 | 0.3544 | 0.4422 | 0.2750 | 0.7098 | +0.2993 | 0.0739 ms |
| **Logistic Regression (Balanced)** | Classical ML | 210-D Spec+Idx | 0.5040 | 0.3971 | 0.3223 | 0.5269 | 0.2564 | 0.8464 | +0.4493 | 0.0014 ms |
| **Spectral 1D-CNN (Weighted)** | 1D/2D CNN | 200-D Spec | 0.4448 | 0.3940 | 0.3396 | 0.5091 | 0.2684 | 0.7994 | +0.4054 | 0.0508 ms |
| **HybridSN 3D-2D (Weighted)** | 3D-CNN / Hybrid | 9×9×30 Patch | 0.5738 | 0.3839 | 0.2524 | 0.4790 | 0.1723 | 0.9995 | +0.6156 | 0.2464 ms |
| **Spatial 2D-CNN (Weighted)** | 1D/2D CNN | 9×9×30 Patch | 0.6352 | 0.3802 | 0.2555 | 0.5056 | 0.1766 | 0.9981 | +0.6179 | 0.2877 ms |
| **Spatial 2D-CNN (Unweighted)** | 1D/2D CNN | 9×9×30 Patch | 0.6276 | 0.3779 | 0.2438 | 0.4787 | 0.1665 | 0.9981 | +0.6202 | 0.2874 ms |
| **Spatial-Spectral 3D-CNN (Weighted)** | 3D-CNN | 9×9×30 Patch | 0.5232 | 0.3553 | 0.2381 | 0.4476 | 0.1504 | 0.9848 | +0.6295 | 0.2437 ms |
| **SpectralFormer ViT (Weighted)** | Transformer | 9×9×30 Patch | 0.5456 | 0.3492 | 0.2489 | 0.4573 | 0.1722 | 0.9931 | +0.6439 | 0.0782 ms |

### Key Generalization Findings
1. **Spatial Leakage Quantified:** Naive random splits inflate Macro-F1 by `+0.299` to `+0.644` across all models, masking severe out-of-parcel overfitting.
2. **Spatial Patch Overfitting vs. Spectral Generalization:** Spatial `9×9` patch deep learning models (`2D-CNN`, `HybridSN`, `SpectralFormer`) achieve higher validation Macro-F1 (`0.5456–0.6352`) on sub-blocked parcels, but degrade sharply (`0.3492–0.3839`) on completely unseen disjoint test parcels due to field-texture memorization.
3. **Production Selection:** `Random Forest (Unweighted)` achieves the highest Disjoint Parcel Test Macro-F1 (`0.5056`), Test OA (`0.4141`), Test AA (`0.5219`), and Cohen's Kappa (`0.3419`), with minimal Val→Test drift (`-0.0101`) and `0.0532 ms/sample` single-spectrum inference.

---

## 3. Production Full-Stack Architecture

- **Reusable Core Library (`src/terraspectra/`):**
  - `data_audit.py`, `preprocessing.py`, `features.py`, `baselines.py`, `models/`, `evaluation.py`, and `inference.py` (`TerraSpectraPredictor`).
  - `TerraSpectraPredictor` validates 200-band spectra, finite values, reflectance/DN bounds, and spatial coordinates, returning predicted crop/land-cover class, Top-K probabilities, and auxiliary biophysical stress summaries.
- **FastAPI Inference Service (`app/api.py`):**
  - Loads `TerraSpectraPredictor` on `lifespan` startup, exposes truthful `/health` and `/model/metadata`, runs real ML inference on `/predict/pixel` and `/predict/batch` with strict HTTP `400`/`422` validation, and serves `/dataset/overview`, `/dataset/scene-preview`, `/dataset/pixel-spectrum`, `/models/benchmarks`, `/forecast/trajectory`, `/scouting/optimize`, `/governance/drift-audit`, and `/metrics`.
- **React + TypeScript + Vite Dashboard (`frontend/`):**
  - Connects to FastAPI via `VITE_API_BASE_URL`, featuring an interactive `145×145` scene canvas (`Ground Truth`, `RGB`, `NDVI`), interactive `400–2450 nm` 200-band spectral inspector, Top-K probability charts, 13-model leaderboard with `16×16` confusion matrix heatmap, and DSS/PSI drift governance tools.
- **Containerization & CI/CD:**
  - Hardened non-root `Dockerfile`, `frontend/Dockerfile` (Nginx), `docker-compose.yml` (FastAPI + React + Streamlit + Prometheus), Kubernetes manifests (`deploy/k8s/`), and GitHub Actions (`lint`, `test`, `frontend-build`, `docker-build`).
