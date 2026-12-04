# TerraSpectra — Project Progress Tracker

**Current Phase:** Day 14 Complete → Ready for Day 15  
**Active Target Branch:** `main` (PR #1 merged; working directly on `main`)  
**Last Verified Test Run:** `pytest tests/ -v` → 40 passed (Dec 4, 2026)

---

## 1. Status Summary (Days 1–11 Foundation)

| Milestone Area | Classification | Notes |
| :--- | :--- | :--- |
| Dataset acquisition & verification (Indian Pines, Salinas) | **COMPLETED** | Raw `.mat` files verified in `data/raw/`; metadata & class CSVs in `data/processed/`. |
| Structural tensor inspection & spatial parcel splitting | **COMPLETED** | 39 connected-component parcels (Indian Pines); autocorrelation leakage documented. |
| Exploratory data analysis & spectral visualization | **COMPLETED** | Core figures exist; Day 12 completed radiometric/negative-DN audit, per-class parcel coverage audit, and explicit dataset limitation docs. |
| Feature engineering & dimensionality reduction | **COMPLETED** | Day 13 added `src/terraspectra/preprocessing.py` & `features.py`: leakage-free 3-way Disjoint Parcel + Sub-block splits (all 16 classes), train-only scaler/PCA-30, 10 biophysical/REIP features, Top-K band selector, and representation benchmark. |
| Classical ML baselines | **COMPLETED** | Day 14 added `src/terraspectra/baselines.py` & `scripts/train_baselines.py`: evaluated 6 classifiers across 3-way Disjoint Parcel & Random splits (`raw_plus_indices`), logged 16-class confusion matrices/per-class F1, and persisted `.joblib` models + `baselines_metadata.json` to `models/baselines/`. |
| CNN & advanced deep learning models | **PARTIALLY COMPLETED** | 1D/2D/3D CNN, HybridSN, SpectralFormer, HS-MAE implemented; needs leakage-free PCA/splits, class-imbalance handling, & saved `.pt`/`.pth` weights. |
| Model evaluation, comparison & selection | **PARTIALLY COMPLETED** | Metrics JSONs exist; missing 16-class confusion matrices, overfitting/generalization audit, and justified production model selection. |
| Reusable prediction pipeline | **PENDING** | No model-backed inference pipeline exists yet; current API/CLI compute formulaic DSI only. |
| FastAPI backend foundation & prediction API | **PARTIALLY COMPLETED** | FastAPI scaffold & 8 routes exist; needs real model loading, strict input validation, and truthful `/health` & `/model/metadata` responses. |
| Frontend dashboard (React + Vite) & visualizations | **PENDING** (Streamlit exists) | Streamlit prototype exists in `app/app.py` using in-process `TestClient`; React + Vite dashboard + live HTTP charts pending. |
| Frontend-backend integration & end-to-end testing | **PENDING** | Live HTTP integration, invalid-input test suite, and response-matching verification pending. |
| Scientifically accurate docs & deployment prep | **PARTIALLY COMPLETED** | `README.md` & `docs/` exist but require correction of overclaims and addition of architecture/methodology/actual results. |

---

## 2. Daily Log (Days 12–26)

| Day | Focus | Status | Commit Hash | Summary |
| :--- | :--- | :--- | :--- | :--- |
| **Audit** | Repository & Days 1–11 Audit | **COMPLETED** | Included in Day 12 commit | Audited repository; created `PROJECT_AUDIT.md`, `PROJECT_PROGRESS.md`, `REMAINING_15_DAY_PLAN.md`. |
| **Day 12** | Git `main` alignment & Remaining Data Analysis | **COMPLETED** | *Committed Dec 2, 2026* | Switched to `main` after PR #1, removed redundant `RELEASE_CANDIDATE.md`, added `src/terraspectra/` & `models/`, audited tensor quality & per-class parcel coverage, documented limitations. |
| **Day 13** | Leakage-Free Feature Engineering Module | **COMPLETED** | *Committed Dec 3, 2026* | Built `src/terraspectra/preprocessing.py` & `features.py`, 3-way disjoint parcel + spatial sub-block splits (16/16 classes), train-only PCA-30 & Top-K selector, 10 biophysical/REIP features, representation benchmark (`Val Macro-F1: 0.5423` for `Raw 200 + Indices`). |
| **Day 14** | Baseline Machine Learning & Model Persistence | **COMPLETED** | *Ready to commit Dec 4, 2026* | Built `src/terraspectra/baselines.py` & `scripts/train_baselines.py`, evaluated 6 baseline classifiers (RF Balanced/Unweighted, Extra Trees, SVM-RBF, Logistic Regression, KNN) on 3-way Disjoint Parcel & Random splits (`Val Macro-F1: 0.5477` for `Random Forest (Balanced)`; `Test Macro-F1: 0.5056` / `0.4899` for `RF Unweighted` / `Extra Trees Balanced`), persisted `.joblib` bundles & `baselines_metadata.json` to `models/baselines/`, and verified `40/40` pytest tests. |
| **Day 15** | CNN Model Development & Weight Saving | **PENDING** | — | — |
| **Day 16** | Advanced Deep Learning (3D-CNN / HybridSN / SpectralFormer) | **PENDING** | — | — |
| **Day 17** | Rigorous Model Evaluation & Best-Model Selection | **PENDING** | — | — |
| **Day 18** | Reusable Model-Backed Prediction Pipeline | **PENDING** | — | — |
| **Day 19** | FastAPI Backend Refactoring & Model Loading | **PENDING** | — | — |
| **Day 20** | FastAPI Prediction Endpoints & Validation | **PENDING** | — | — |
| **Day 21** | Frontend Dashboard (React + Vite) | **PENDING** | — | — |
| **Day 22** | Dashboard Spectral Visualizations & Model Insights | **PENDING** | — | — |
| **Day 23** | Frontend–Backend Live API Integration | **PENDING** | — | — |
| **Day 24** | End-to-End Testing, Validation & Optimization | **PENDING** | — | — |
| **Day 25** | Documentation Correction & Deployment Prep | **PENDING** | — | — |
| **Day 26** | Final End-to-End Verification & Release | **PENDING** | — | — |
