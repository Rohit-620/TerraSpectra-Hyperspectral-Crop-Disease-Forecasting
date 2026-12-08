# TerraSpectra — Project Progress Tracker

**Current Phase:** Reusable Prediction Pipeline Complete → Ready for FastAPI Backend Refactoring (M8)  
**Active Target Branch:** `main` (PR #1 merged; working directly on `main`)  
**Last Verified Test Run:** `pytest tests/ -v` → 52 passed (Dec 8, 2026)

---

## 1. Status Summary

| Milestone Area | Classification | Notes |
| :--- | :--- | :--- |
| Dataset acquisition & verification (Indian Pines, Salinas) | **COMPLETED** | Raw `.mat` files verified in `data/raw/`; metadata & class CSVs in `data/processed/`. |
| Structural tensor inspection & spatial parcel splitting | **COMPLETED** | 39 connected-component parcels (Indian Pines); autocorrelation leakage documented. |
| Exploratory data analysis & spectral visualization | **COMPLETED** | Core figures exist; Data Quality Audit completed radiometric/negative-DN audit, per-class parcel coverage audit, and explicit dataset limitation docs. |
| Feature engineering & dimensionality reduction | **COMPLETED** | Added `src/terraspectra/preprocessing.py` & `features.py`: leakage-free 3-way Disjoint Parcel + Sub-block splits (all 16 classes), train-only scaler/PCA-30, 10 biophysical/REIP features, Top-K band selector, and representation benchmark. |
| Classical ML baselines | **COMPLETED** | Added `src/terraspectra/baselines.py` & `scripts/train_baselines.py`: evaluated 6 classifiers across 3-way Disjoint Parcel & Random splits (`raw_plus_indices`), logged 16-class confusion matrices/per-class F1, and persisted `.joblib` models + `baselines_metadata.json` to `models/baselines/`. |
| CNN & advanced deep learning models | **COMPLETED** | Leakage-free `Spectral1DCNN`, `Spatial2DCNN`, `SpatialSpectral3DCNN`, `HybridSN`, and `SpectralFormer` implemented in `src/terraspectra/models/` with train-only scalers/PCA-30, weighted `CrossEntropyLoss`, Val-only checkpointing, and saved `.pt` weights (`models/cnn/`, `models/dl/`). |
| Model evaluation, comparison & selection | **COMPLETED** | Unified live evaluation across all 13 saved ML, 1D/2D CNN, and 3D/Transformer models completed on Disjoint Parcel splits; `Random Forest (Unweighted)` selected (`Test Macro-F1: 0.5056`, `Test OA: 0.4141`, `Extra Trees (Balanced)` fallback `0.4899`), persisted to `models/selected_model.json` & `data/processed/unified_model_evaluation.*`. |
| Reusable prediction pipeline | **COMPLETED** | `TerraSpectraPredictor` implemented in `src/terraspectra/inference.py` loading `models/selected_model.json`, exact training-time preprocessors, and `.joblib`/`.pt` weights; validates 200-band spectra, bounds, NaNs, and coordinates, returning crop class, top-k probabilities, confidence, and auxiliary biophysical stress indicators. |
| FastAPI backend foundation & prediction API | **PARTIALLY COMPLETED** | FastAPI scaffold & 9 routes exist; needs real model loading, strict input validation, and truthful `/health` & `/model/metadata` responses. |
| Frontend dashboard (React + Vite) & visualizations | **PENDING** (Streamlit exists) | Streamlit prototype exists in `app/app.py` using in-process `TestClient`; React + Vite dashboard + live HTTP charts pending. |
| Frontend-backend integration & end-to-end testing | **PENDING** | Live HTTP integration, invalid-input test suite, and response-matching verification pending. |
| Scientifically accurate docs & deployment prep | **PARTIALLY COMPLETED** | `README.md` & `docs/` exist but require final alignment with verified model metrics and Docker packaging of `src/` + `models/`. |

---

## 2. Engineering Milestone Log

| Milestone | Focus | Status | Reference | Summary |
| :--- | :--- | :--- | :--- | :--- |
| **Audit** | Repository & Prototype Audit | **COMPLETED** | *Dec 2, 2026* | Audited repository; created `PROJECT_AUDIT.md`, `PROJECT_PROGRESS.md`, `DEVELOPMENT_ROADMAP.md`. |
| **M1** | Git `main` Alignment & Data Quality Audit | **COMPLETED** | *Committed Dec 2, 2026* | Switched to `main` after PR #1, added `src/terraspectra/` & `models/`, audited tensor quality & per-class parcel coverage, documented limitations. |
| **M2** | Leakage-Free Feature Engineering Module | **COMPLETED** | *Committed Dec 3, 2026* | Built `src/terraspectra/preprocessing.py` & `features.py`, 3-way disjoint parcel + spatial sub-block splits (16/16 classes), train-only PCA-30 & Top-K selector, 10 biophysical/REIP features, representation benchmark (`Val Macro-F1: 0.5423` for `Raw 200 + Indices`). |
| **M3** | Baseline Machine Learning & Model Persistence | **COMPLETED** | *Committed Dec 4, 2026* | Built `src/terraspectra/baselines.py` & `scripts/train_baselines.py`, evaluated 6 baseline classifiers (RF Balanced/Unweighted, Extra Trees, SVM-RBF, Logistic Regression, KNN) on 3-way Disjoint Parcel & Random splits (`Val Macro-F1: 0.5477` for `Random Forest (Balanced)`; `Test Macro-F1: 0.5056` / `0.4899` for `RF Unweighted` / `Extra Trees Balanced`), persisted `.joblib` bundles & `baselines_metadata.json` to `models/baselines/`. |
| **M4** | 1D & 2D CNN Model Development & Weight Saving | **COMPLETED** | *Dec 8, 2026* | Built `src/terraspectra/models/` (`Spectral1DCNN`, `Spatial2DCNN`, patch extractor, weighted `CrossEntropyLoss`, Val-only checkpointing) & `scripts/train_cnn.py`; evaluated weighted vs unweighted 1D/2D CNNs on 3-way Disjoint Parcel & Random splits (`Val Macro-F1: 0.6352` / `Val OA: 0.6678` for `Spatial 2D-CNN (Weighted)`, `Test Macro-F1: 0.4191` / `0.3940` for `Spectral 1D-CNN` vs `0.9981` under Random Split leakage); persisted `.pt` checkpoints, preprocessors, & `cnn_metadata.json` to `models/cnn/`. |
| **M5** | Advanced Deep Learning (3D-CNN / HybridSN / SpectralFormer) | **COMPLETED** | *Dec 8, 2026* | Built `src/terraspectra/models/spatial_spectral.py` (`SpatialSpectral3DCNN`, `HybridSN`, `SpectralFormer`) & `scripts/train_dl.py`; evaluated all 3 architectures on identical 3-way Disjoint Parcel & Random splits using train-only PCA-30 9×9 patches (`Val Macro-F1: 0.5738` / `0.5456` / `0.5232` vs `Test Macro-F1: 0.3839` / `0.3492` / `0.3553` on Disjoint Parcel; `0.9995` / `0.9931` / `0.9848` under Random Split leakage), and persisted `.pt` weights, `preprocessor_dl_pca30.joblib`, & `dl_metadata.json` to `models/dl/`. |
| **M6** | Rigorous Model Evaluation & Best-Model Selection | **COMPLETED** | *Dec 8, 2026* | Built `src/terraspectra/evaluation.py` & `scripts/evaluate_models.py`; audited all 13 saved models on Disjoint Parcel Train/Val/Test vs Random Split leakage, generated 16-class confusion matrix & generalization-gap plots, and selected `random_forest_unweighted` (`Test Macro-F1: 0.5056`, `OA: 0.4141`, `Val→Test gap: -0.0101`) with `extra_trees_balanced` (`0.4899`) fallback in `models/selected_model.json`. |
| **M7** | Reusable Model-Backed Prediction Pipeline | **COMPLETED** | *Dec 8, 2026* | Built `src/terraspectra/inference.py` (`TerraSpectraPredictor`) supporting `.joblib` baselines and `.pt` PyTorch models, strict 200-band/NaN/bounds/coordinate validation, DN auto-scale option, tie-break parity with `sklearn.predict`, and auxiliary biophysical stress summaries; verified synthetic & real Indian Pines test-parcel parity in `tests/test_inference.py`. |
| **M8** | FastAPI Backend Refactoring & Model Loading | **PENDING** | — | — |
| **M9** | FastAPI Prediction Endpoints & Validation | **PENDING** | — | — |
| **M10** | Frontend Dashboard (React + Vite) | **PENDING** | — | — |
| **M11** | Dashboard Spectral Visualizations & Model Insights | **PENDING** | — | — |
| **M12** | Frontend–Backend Live API Integration | **PENDING** | — | — |
| **M13** | End-to-End Testing, Validation & Optimization | **PENDING** | — | — |
| **M14** | Documentation Correction & Deployment Prep | **PENDING** | — | — |
| **M15** | Final End-to-End Verification & Release | **PENDING** | — | — |
