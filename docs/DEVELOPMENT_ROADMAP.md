# TerraSpectra — Production Development Roadmap

**Project:** TerraSpectra – Hyperspectral Crop Classification & Stress Indicator Analysis  
**Target Git Branch:** `main`

---

## 1. How the Audit Shaped the Roadmap

Comparing the engineering requirements against the repository audit ([docs/PROJECT_AUDIT.md](file:///d:/TerraSpectra2026/docs/PROJECT_AUDIT.md)):

1. **Data, Features, Classical ML & Deep Learning (Milestones 1–5):** Exploratory scripts and figures already existed, so redundant EDA was skipped in favor of scientific and engineering rigor:
   - Fixing **unsupervised PCA leakage** and **missing Train/Val/Test 3-way splits**.
   - Addressing **extreme class imbalance** (e.g., `Oats`: 20 px, `Grass-pasture-mowed`: 28 px, `Alfalfa`: 46 px vs. `Soybean-mintill`: 2,455 px) with class weights / stratified parcel splits.
   - Extracting **clean, reusable Python modules** (`src/terraspectra/`) without deleting existing `scripts/`.
   - **Saving actual trained model weights and preprocessing pipelines** (`.joblib` / `.pt` + config JSON) so downstream inference is real.
   - Grounding all classification tasks strictly in **real ground-truth crop/land-cover labels** (16 classes in Indian Pines; optional cross-check on Salinas), while clearly framing biophysical vegetation indices (`NDVI`, `NDRE`, `PRI`, `PSRI`, `NDWI`, `REIP`) as **auxiliary spectral stress indicators**.
2. **Evaluation, Prediction Pipeline & FastAPI Backend (Milestones 6–9):** `app/api.py` already has a FastAPI skeleton, so its working contract is preserved and upgraded:
   - Replace hardcoded `models_loaded` and formula-only `/predict/pixel` with **real trained model inference** (crop class prediction + class probabilities + verified biophysical spectral indices).
   - Fix input validation gaps (band count = 200, NaN/Inf rejection, coordinate bounds, empty-payload `500` bug).
3. **Frontend Dashboard & Integration (Milestones 10–12):** `app/app.py` (Streamlit) exists as an early prototype using in-process `TestClient`. A clean **React + Vite** dashboard in `frontend/` will connect to FastAPI via real HTTP requests (while preserving `app/app.py` for backward compatibility until final release cleanup).
4. **Testing, Documentation & Release (Milestones 13–15):** Upgrade tests from dummy-array checks to real model inference, invalid-input edge cases, and live API/frontend integration; audit and correct overclaimed scientific statements in `README.md` / `docs/`; finalize Docker/deployment configuration and verify end-to-end on `main`.

---

## 2. Detailed Milestone Plan

### Milestone 1 – Git `main` Alignment & Data Quality Verification *(Completed)*
- Merge exploratory branch into `main` and remain on `main`.
- Verify AVIRIS Indian Pines & Salinas data integrity (radiometric ranges, zero/negative values in Salinas, NaN/Inf checks, exact parcel connectivity counts).
- Audit class distribution under Disjoint Parcel Split (identify classes with single vs. multiple connected parcels so train/val/test parcel splitting never drops classes silently).
- **Outputs:** `scripts/audit_data_quality.py`, `src/terraspectra/data_audit.py`, `data/processed/data_quality_audit.json`, `reports/figures/data_quality_and_parcel_coverage.png`.

### Milestone 2 – Reusable, Leakage-Free Feature Engineering *(Completed)*
- Build `src/terraspectra/features.py` and `src/terraspectra/preprocessing.py` with train-only `fit` / `transform`:
  - Radiometric scaling (`DN / 10000.0`, clipped `[0, 1]`), standard scaling, and `PCA` fitted strictly on training pixels.
  - 8 narrowband biophysical vegetation indices (`NDVI`, `NDRE`, `PRI`, `PSRI`, `WBI`, `NDWI`, `MCARI`, `SAVI`) + REIP/first-derivative features.
  - Top-K informative band selection (mutual information / RF importance on train split only).
- **Outputs:** `models/preprocessing/disjoint_parcel_splits.npz`, `pca30_preprocessor.joblib`, `best_feature_pipeline.joblib`, `data/processed/feature_representation_comparison.csv`.

### Milestone 3 – Baseline Machine Learning & Model Persistence *(Completed)*
- Train baseline classifiers (`RandomForestClassifier`, `ExtraTreesClassifier`, `SVC(RBF, probability=True)`, `LogisticRegression`, `KNeighborsClassifier`) across 3-way Disjoint Parcel and Random Stratified splits.
- Evaluate OA, AA, Cohen's Kappa, Macro-F1, Weighted-F1, and log 16-class confusion matrices.
- **Outputs:** `src/terraspectra/baselines.py`, `scripts/train_baselines.py`, `models/baselines/*.joblib`, `models/baselines/baselines_metadata.json`, `data/processed/baseline_ml_benchmark.csv`.

### Milestone 4 – 1D & 2D CNN Model Development *(Completed)*
- Implement clean, modular PyTorch `Spectral1DCNN` (200-band spectral vector) and `Spatial2DCNN` (PCA-reduced spatial patch) in `src/terraspectra/models/`.
- Train on the leakage-free Train split, checkpoint best weights using the **Validation** split, and handle class imbalance via weighted `CrossEntropyLoss`.
- Save training histories, best model weights (`models/cnn/*.pt`), and validation/test evaluation metrics.
- **Outputs:** `src/terraspectra/models/cnn.py`, `src/terraspectra/models/trainer.py`, `scripts/train_cnn.py`, `models/cnn/*.pt`, `models/cnn/cnn_metadata.json`, `data/processed/cnn_benchmark.csv`, `data/processed/cnn_benchmark.json`, `reports/figures/cnn_training_and_benchmark.png`.

### Milestone 5 – Advanced Spatial-Spectral Deep Learning (`3D-CNN`, `HybridSN`, `SpectralFormer`) *(Completed)*
- Evaluate volumetric `SpatialSpectral3DCNN`, `HybridSN`, and patch-based `SpectralFormer` using train-only PCA-30 3D patches.
- Compare directly against classical baselines and 1D/2D CNNs on the exact same Disjoint Parcel Train/Val/Test splits, and save best weights (`models/dl/*.pt`).
- **Outputs:** `src/terraspectra/models/spatial_spectral.py`, `scripts/train_dl.py`, `models/dl/*.pt`, `models/dl/dl_metadata.json`, `data/processed/dl_benchmark.csv`, `data/processed/dl_benchmark.json`, `reports/figures/dl_spatial_spectral_benchmark.png`.

### Milestone 6 – Model Evaluation, Generalization Audit & Model Selection *(Completed)*
- Run unified evaluation across all saved ML & DL models on the untouched Disjoint Parcel Test set (comparing against Random Split to quantify spatial leakage).
- Generate full 16-class confusion matrices, classification reports, and train-vs-val-vs-test generalization gap plots.
- Select the **best justified production model** and save the selection manifest to `models/selected_model.json`.
- **Outputs:** `src/terraspectra/evaluation.py`, `scripts/evaluate_models.py`, `models/selected_model.json`, `data/processed/unified_model_evaluation.csv`, `data/processed/unified_model_evaluation.json`, `reports/figures/unified_model_generalization_audit.png`, `reports/figures/selected_model_confusion_matrix.png`.

### Milestone 7 – Reusable Prediction & Inference Pipeline *(Completed)*
- Build `src/terraspectra/inference.py` (`TerraSpectraPredictor` class) loading `models/selected_model.json`, saved preprocessing pipeline, and model weights.
- Validate input spectra (200 bands, finite values, reflectance bounds) and return predicted crop class ID/name, top-k probabilities, confidence score, and auxiliary biophysical spectral stress indicators.
- **Outputs:** `src/terraspectra/inference.py`, `tests/test_inference.py`.

### Milestone 8 – Backend Foundation Refactoring (`app/api.py`) *(Completed)*
- Load `TerraSpectraPredictor` during FastAPI `lifespan` startup.
- Update `GET /health` and `GET /model/metadata` to report real loaded model artifacts, metrics, and honest scientific scope.

### Milestone 9 – Backend Prediction Endpoints & Error Handling *(Completed)*
- Upgrade `POST /predict/pixel` and `POST /predict/batch` to run real trained model inference via `TerraSpectraPredictor`.
- Reject malformed inputs (`!= 200` bands, `NaN`/`Inf`, out-of-bounds coordinates, empty payloads) with clean HTTP `400`/`422` errors.

### Milestone 10 – Frontend Dashboard Foundation (React + Vite) *(Completed)*
- Scaffold `frontend/` using **React + Vite** (`src/api/`, `src/components/`, `src/pages/`).
- Implement dataset overview, scene coordinate picker / spectrum upload, and navigation tabs.

### Milestone 11 – Dashboard Visualizations & Model Insights *(Completed)*
- Add interactive 200-band reflectance plots (`400–2450 nm`), prediction probability bars, auxiliary biophysical indicators, and real benchmark/confusion matrix views.

### Milestone 12 – Frontend and Backend Live Integration *(Completed)*
- Connect React + Vite frontend (`frontend/`) to FastAPI (`http://localhost:8000`) via `VITE_API_BASE_URL` and verify end-to-end workflows in the browser.

### Milestone 13 – End-to-End Testing, Edge-Case Hardening & Optimization *(Completed)*
- Expand `tests/` to verify preprocessing parity, real model loading, invalid API inputs, and frontend/backend output consistency.
- Run `npm run build`, `pytest tests/ -v --cov`, `flake8`, and live latency benchmarks.

### Milestone 14 – Documentation Correction & Deployment Preparation *(Completed)*
- Update `README.md` and `docs/PROJECT_PROGRESS.md` with verified metrics, architecture diagrams, and honest scientific scope.
- Update `Dockerfile` / `docker-compose.yml` to package `src/`, `models/`, and `frontend/`.

### Milestone 15 – Final End-to-End Verification & Release *(Completed)*
- Run final full-stack verification, clean up temporary/cache files, and finalize release on `main`.
