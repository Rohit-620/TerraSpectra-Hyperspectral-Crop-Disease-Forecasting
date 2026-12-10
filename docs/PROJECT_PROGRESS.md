# TerraSpectra — Project Progress Tracker

**Current Phase:** All 15 Milestones Completed — Production-Ready Full-Stack Release on `main`  
**Active Target Branch:** `main`  
**Last Verified Checks:** `pytest tests/ -v --cov`, `flake8`, `npm --prefix frontend run build`, live FastAPI + Vite HTTP verification (Dec 8, 2026)

---

## 1. Status Summary

| Milestone Area | Classification | Notes |
| :--- | :--- | :--- |
| Dataset acquisition & verification (Indian Pines, Salinas) | **COMPLETED** | Raw `.mat` files verified in `data/raw/`; metadata, class CSVs, and `data_quality_audit.json` in `data/processed/`. |
| Structural tensor inspection & spatial parcel splitting | **COMPLETED** | 39 connected-component parcels (Indian Pines); spatial autocorrelation leakage quantified. |
| Exploratory data analysis & spectral visualization | **COMPLETED** | Core figures exist; Data Quality Audit completed radiometric/negative-DN audit and limitation docs. |
| Feature engineering & dimensionality reduction | **COMPLETED** | `src/terraspectra/preprocessing.py` & `features.py`: leakage-free 3-way Disjoint Parcel + Sub-block splits (16/16 classes), train-only scaler/PCA-30, 10 biophysical/REIP features, Top-K band selector. |
| Classical ML baselines | **COMPLETED** | `src/terraspectra/baselines.py` & `scripts/train_baselines.py`: 6 classifiers trained & persisted to `models/baselines/`. |
| CNN & advanced deep learning models | **COMPLETED** | Leakage-free `Spectral1DCNN`, `Spatial2DCNN`, `SpatialSpectral3DCNN`, `HybridSN`, and `SpectralFormer` saved to `models/cnn/` and `models/dl/`. |
| Model evaluation, comparison & selection | **COMPLETED** | Unified 13-model audit completed; `Random Forest (Unweighted)` selected (`Test Macro-F1: 0.5056`, `Test OA: 0.4141`, `Val→Test gap: -0.0101`), persisted to `models/selected_model.json`. |
| Reusable prediction pipeline | **COMPLETED** | `TerraSpectraPredictor` in `src/terraspectra/inference.py` loads `models/selected_model.json`, preprocessors, and `.joblib`/`.pt` weights with strict input validation. |
| FastAPI backend foundation & prediction API | **COMPLETED** | `app/api.py` loads `TerraSpectraPredictor` on startup, reports truthful `/health` & `/model/metadata`, enforces strict HTTP `400`/`422` validation, and serves real model inference + dataset/benchmark endpoints. |
| Frontend dashboard (React + Vite) & visualizations | **COMPLETED** | `frontend/` built with React + TypeScript + Vite: 145×145 interactive scene canvas, 200-band (`400–2450 nm`) spectral plot, Top-K probabilities, 13-model leaderboard & 16×16 confusion matrix heatmap, and DSS/PSI drift tools. |
| Frontend-backend integration & end-to-end testing | **COMPLETED** | Live HTTP + CORS integration verified between FastAPI and React/Vite; expanded `tests/test_api.py` covering real model inference, parity, and malformed inputs. |
| Scientifically accurate docs & deployment prep | **COMPLETED** | `README.md`, `docs/`, `Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml`, and `.github/workflows/ci.yml` updated with verified metrics, honest scientific scope, and full-stack build packaging. |

---

## 2. Engineering Milestone Log

| Milestone | Focus | Status | Reference | Summary |
| :--- | :--- | :--- | :--- | :--- |
| **Audit** | Repository & Prototype Audit | **COMPLETED** | *Dec 2, 2026* | Audited repository; created `PROJECT_AUDIT.md`, `PROJECT_PROGRESS.md`, `DEVELOPMENT_ROADMAP.md`. |
| **M1** | Git `main` Alignment & Data Quality Audit | **COMPLETED** | *Dec 2, 2026* | Switched to `main`, added `src/terraspectra/`, audited tensor quality & per-class parcel coverage. |
| **M2** | Leakage-Free Feature Engineering Module | **COMPLETED** | *Dec 3, 2026* | Built `preprocessing.py` & `features.py`, 3-way disjoint parcel + spatial sub-block splits, train-only PCA-30 & 10 biophysical/REIP features. |
| **M3** | Baseline Machine Learning & Model Persistence | **COMPLETED** | *Dec 4, 2026* | Built `baselines.py` & `train_baselines.py`; evaluated 6 classifiers and persisted `.joblib` bundles to `models/baselines/`. |
| **M4** | 1D & 2D CNN Model Development & Weight Saving | **COMPLETED** | *Dec 8, 2026* | Built `Spectral1DCNN` & `Spatial2DCNN` with weighted `CrossEntropyLoss` & Val-only checkpointing (`models/cnn/`). |
| **M5** | Advanced Deep Learning (3D-CNN / HybridSN / SpectralFormer) | **COMPLETED** | *Dec 8, 2026* | Built `SpatialSpectral3DCNN`, `HybridSN`, & `SpectralFormer` on train-only PCA-30 9×9 patches (`models/dl/`). |
| **M6** | Rigorous Model Evaluation & Best-Model Selection | **COMPLETED** | *Dec 8, 2026* | Audited all 13 saved models on Disjoint Parcel vs Random Split; selected `random_forest_unweighted` (`models/selected_model.json`). |
| **M7** | Reusable Model-Backed Prediction Pipeline | **COMPLETED** | *Dec 8, 2026* | Built `TerraSpectraPredictor` in `src/terraspectra/inference.py` with synthetic & real Indian Pines parity tests. |
| **M8** | FastAPI Backend Refactoring & Model Loading | **COMPLETED** | *Dec 8, 2026* | Refactored `app/api.py` to load `TerraSpectraPredictor`, serve truthful `/health` & `/model/metadata`, and expose `/dataset/*` & `/models/benchmarks`. |
| **M9** | FastAPI Prediction Endpoints & Validation | **COMPLETED** | *Dec 8, 2026* | Upgraded `/predict/pixel`, `/predict/batch`, & `/governance/drift-audit` with real inference and strict HTTP `400`/`422` validation. |
| **M10** | Frontend Dashboard (React + Vite) | **COMPLETED** | *Dec 8, 2026* | Scaffolded `frontend/` (React + TypeScript + Vite) with Overview, Inference, Benchmarks, and DSS/Governance pages. |
| **M11** | Dashboard Spectral Visualizations & Model Insights | **COMPLETED** | *Dec 8, 2026* | Implemented interactive 200-band `SpectrumPlot`, 145×145 `SceneExplorerCanvas`, probability bars, and 16×16 `ConfusionMatrixHeatmap`. |
| **M12** | Frontend–Backend Live API Integration | **COMPLETED** | *Dec 8, 2026* | Connected `frontend/src/api/client.ts` via `VITE_API_BASE_URL` to FastAPI and verified live HTTP + CORS responses. |
| **M13** | End-to-End Testing, Validation & Optimization | **COMPLETED** | *Dec 8, 2026* | Expanded `tests/test_api.py` & `tests/test_deployment.py`; verified `pytest --cov`, `flake8`, and `npm run build`. |
| **M14** | Documentation Correction & Deployment Prep | **COMPLETED** | *Dec 8, 2026* | Updated `README.md`, `docs/`, `Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml`, and `.github/workflows/ci.yml`. |
| **M15** | Final End-to-End Verification & Release | **COMPLETED** | *Dec 8, 2026* | Completed final full-stack verification, cleanup, and release readiness on `main`. |
