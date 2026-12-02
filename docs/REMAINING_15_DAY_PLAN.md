# TerraSpectra — Adjusted Remaining 15-Day Development Plan (Days 12–26)

**Project:** TerraSpectra – Hyperspectral Crop Classification & Stress Indicator Analysis  
**Schedule Horizon:** Days 12–26 (15 working days following Days 1–11 audit)  
**Target Git Branch:** `main` (exclusively; `Rohit-EDA-Analysis` will be fast-forwarded/merged into `main` as the first step on Day 12 so all Days 1–11 work is preserved without feature branches).

---

## 1. How the Audit Adjusted the Proposed Days 12–26 Roadmap

Comparing the proposed 15-day roadmap against the actual Days 1–11 repository audit ([docs/PROJECT_AUDIT.md](file:///d:/TerraSpectra2026/docs/PROJECT_AUDIT.md)):

1. **Days 12–16 (Data, Features, ML, CNN, Advanced DL):** Already have exploratory scripts and figures, **so we will NOT repeat basic EDA or recreate notebooks unnecessarily**. Instead, we replace redundant work with the missing scientific and engineering rigor:
   - Fixing **unsupervised PCA leakage** and **missing Train/Val/Test 3-way splits**.
   - Addressing **extreme class imbalance** (e.g., `Oats`: 20 px, `Grass-pasture-mowed`: 28 px, `Alfalfa`: 46 px vs. `Soybean-mintill`: 2,455 px) with class weights / stratified parcel splits.
   - Extracting **clean, reusable Python modules** (`src/terraspectra/`) without deleting existing `scripts/`.
   - **Saving actual trained model weights and preprocessing pipelines** (`.joblib` / `.pt` + config JSON) so downstream inference is real.
   - Grounding all classification tasks strictly in **real ground-truth crop/land-cover labels** (16 classes in Indian Pines; optional cross-check on Salinas), while clearly framing biophysical vegetation indices (`NDVI`, `NDRE`, `PRI`, `PSRI`, `NDWI`, `REIP`) as **auxiliary spectral stress indicators** (never claiming verified pathogen forecasting without temporal disease ground truth).
2. **Days 17–20 (Evaluation, Prediction Pipeline, FastAPI Backend):** `app/api.py` already has a FastAPI skeleton, **so we will preserve its working contract and upgrade it** rather than rewriting from scratch:
   - Replace hardcoded `models_loaded` and formula-only `/predict/pixel` with **real trained model inference** (crop class prediction + class probabilities + verified biophysical spectral indices).
   - Fix input validation gaps (band count = 200, NaN/Inf rejection, coordinate bounds, empty-payload `500` bug).
3. **Days 21–23 (Frontend Dashboard & Integration):** `app/app.py` (Streamlit) exists as an early prototype using in-process `TestClient`. Per the Day 21 specification (*"Develop the TerraSpectra dashboard using React and Vite, unless an existing frontend stack is already established"*), we will build a clean, modern **React + Vite** dashboard in `frontend/` connected to FastAPI via real HTTP requests (while preserving `app/app.py` untouched for backward compatibility unless you choose to retire it on Day 25).
4. **Days 24–26 (Testing, Documentation & Release):** Upgrade tests from dummy-array checks to real model inference, invalid-input edge cases, and live API/frontend integration; audit and correct overclaimed scientific statements in `README.md` / `docs/`; finalize Docker/deployment configuration and verify end-to-end on `main`.

---

## 2. Adjusted 15-Day Schedule (Days 12–26)

### Day 12 – Git `main` Alignment & Remaining Data Quality / EDA Verification
- **Git Setup:** Check `git status`, merge/fast-forward `Rohit-EDA-Analysis` into local `main` (preserving all Days 1–11 commits), push `main` to `origin main`, and stay strictly on `main` from Day 12 onward.
- **Remaining Data Analysis:** Verify exact AVIRIS Indian Pines & Salinas data integrity (radiometric ranges, zero/negative values in Salinas, NaN/Inf checks, exact parcel connectivity counts).
- **Dataset & Scientific Audit:** Audit class distribution under Disjoint Parcel Split (identify classes with single vs. multiple connected parcels so train/val/test parcel splitting never drops classes silently).
- **Outputs:** `scripts/audit_data_quality.py` (or clean audit module), updated `data/processed/data_quality_audit.json`, class-parcel distribution figure, and documented dataset limitations (licensing/source, single-date acquisition, no disease/temporal/geospatial labels).

### Day 13 – Reusable, Leakage-Free Feature Engineering (`src/terraspectra/`)
- Build reusable Python package `src/terraspectra/features.py` and `src/terraspectra/preprocessing.py` (reusing verified formulas without breaking existing `scripts/`).
- Implement **leakage-free** preprocessing transformers (`fit` strictly on training split only):
  - Radiometric scaling (`DN / 10000.0`, clipped `[0, 1]`), standard scaling, and `PCA` fitted strictly on training pixels.
  - 8 narrowband biophysical vegetation indices (`NDVI`, `NDRE`, `PRI`, `PSRI`, `WBI`, `NDWI`, `MCARI`, `SAVI`) + REIP/first-derivative features.
  - Top-K informative band selection (mutual information / RF importance on train split only).
- Compare feature representations (Raw 200 bands vs. PCA-30 vs. Top-K bands + Vegetation Indices) and save reproducible preprocessing config + fitted feature pipeline tests.

### Day 14 – Baseline Machine Learning & Model Persistence
- Implement reproducible 3-way **Train / Validation / Test** splits for both Naive Random Split (for leakage reference) and **Spatial Disjoint Parcel Split** (primary leak-free evaluation).
- Train baseline classifiers (`RandomForestClassifier`, `ExtraTreesClassifier`, `SVC(RBF, probability=True)`, `LogisticRegression` / `KNeighborsClassifier`) with `class_weight="balanced"` options to address the 122.75:1 class imbalance (`Oats` 20 px vs. `Soybean-mintill` 2,455 px).
- Evaluate across OA, AA, Cohen's Kappa, Macro-F1, Weighted-F1, and log metrics.
- Save trained baseline models and preprocessing scalers to `models/baselines/` (`.joblib` + metadata JSON).

### Day 15 – 1D & 2D CNN Model Development
- Implement clean, modular PyTorch `Spectral1DCNN` (200-band spectral vector) and `Spatial2DCNN` (PCA-reduced spatial patch) in `src/terraspectra/models/`.
- Train on the leakage-free Train split, tune/checkpoint best weights using the **Validation** split (never the Test split!), and handle class imbalance via weighted `CrossEntropyLoss`.
- Save training histories, best model weights (`models/cnn/*.pt`), and validation/test evaluation metrics.

### Day 16 – Advanced Spatial-Spectral Deep Learning (`3D-CNN`, `HybridSN`, `SpectralFormer`)
- Evaluate volumetric `SpatialSpectral3DCNN`, `HybridSN`, and patch-based `SpectralFormer` (justified by 3D spatial-spectral cube structure `H×W×B`, using train-only PCA-30 for 3D patches).
- Compare directly against Day 14 baselines and Day 15 1D/2D CNNs on the exact same Disjoint Parcel Train/Val/Test splits.
- Document whether spatial-spectral / transformer architectures genuinely improve generalization over pixel-wise models on unseen parcels, and save best weights (`models/dl/*.pt`).

### Day 17 – Model Evaluation, Generalization Audit & Model Selection
- Run unified evaluation across all saved ML & DL models on the untouched Disjoint Parcel Test set (and compare against Random Split to quantify overfitting/spatial leakage).
- Generate full 16-class **confusion matrices**, precision/recall/F1 classification reports, per-class error analysis, and train-vs-val-vs-test generalization gap plots.
- Select the **best justified production model** (and secondary fallback/ensemble if justified) based on Macro-F1, OA, Kappa, minority-class recall, and inference latency; save selection manifest to `models/selected_model.json`.

### Day 18 – Reusable Prediction & Inference Pipeline
- Build `src/terraspectra/inference.py` (`TerraSpectraPredictor` class):
  - Loads `models/selected_model.json`, saved preprocessing pipeline (wavelength table, scaler/PCA), and model weights.
  - Validates input spectra (exact 200-band length, finite numeric values, reflectance bounds `[0, 1]` or DN auto-detection check, batch shape validation, patch extraction for spatial models if applicable).
  - Applies exact training-time preprocessing and returns predicted crop class ID/name, top-k class probabilities, confidence score, and auxiliary biophysical spectral indices (`NDVI`, `NDRE`, `PRI`, `PSRI`, `NDWI`, `REIP`) clearly labeled as spectral stress indicators.
- Write unit tests verifying training–inference preprocessing parity and predictions on real Indian Pines test-parcel samples.

### Day 19 – Backend Foundation Refactoring (`app/api.py`)
- Refactor `app/api.py` into clean service architecture (`app/api.py` + `app/schemas.py` / `app/services/`):
  - Load the real `TerraSpectraPredictor` during FastAPI `lifespan` startup.
  - Update `GET /health` to report actual loaded model name, artifact path, version, and dataset cache status (no hardcoded fake model names).
  - Update `GET /model/metadata` to return real model metrics, class labels (16 Indian Pines classes), wavelength config, and honest scientific scope/limitations.
  - Keep existing Prometheus `/metrics` and CORS middleware intact.

### Day 20 – Backend Prediction Endpoints & Error Handling
- Upgrade `POST /predict/pixel` and `POST /predict/batch` to run **real trained model inference** via `TerraSpectraPredictor`, returning crop class prediction, top-k probabilities, confidence, biophysical vegetation indices, and inference latency.
- Fix all audited bugs:
  - Reject empty requests, wrong band counts (`!= 200`), `NaN`/`Inf` values, out-of-range reflectance, and out-of-bounds `(x, y)` coordinates with clear HTTP `400`/`422` JSON errors (zero `500` crashes).
  - Validate batch sizes and `POST /governance/drift-audit` input dimensions (`200` bands, `>= 5` samples).
  - Clearly document `/forecast/trajectory` as an illustrative theoretical simulation or scope it cleanly so no unverified disease forecasting claims are made.
- Test all endpoints with `TestClient` and live `uvicorn` checks.

### Day 21 – Frontend Dashboard Foundation (React + Vite)
- Scaffold `frontend/` using **React + Vite** (clean modular structure: `src/api/`, `src/components/`, `src/pages/`).
- Implement:
  - **Project Overview & Dataset Information Panel:** Honest AVIRIS Indian Pines & Salinas metadata, 16 crop classes, spatial leakage explanation, and dataset limitations.
  - **Hyperspectral Input Interface:** Select sample pixels from an interactive scene coordinate picker / preset Indian Pines test-parcel samples, upload a JSON/CSV 200-band spectrum (or batch CSV), and run live prediction requests.
  - Clean, responsive agronomic UI layout with navigation tabs.

### Day 22 – Dashboard Visualizations & Model Insights
- Add interactive data visualizations (using lightweight charting such as Recharts or SVG/Canvas spectral plots):
  - **200-Band Reflectance Curve** (`400–2450 nm`) highlighting VIS / Red-Edge / NIR / SWIR regions and absorption bands.
  - **Model Prediction Card:** Predicted crop class, top-5 class probability bar chart, confidence score, and auxiliary biophysical indices (`NDVI`, `NDRE`, `PRI`, `PSRI`, `NDWI`, `REIP`).
  - **Model Benchmark View:** Real Disjoint Parcel vs. Random Split metrics and confusion matrix loaded from actual backend/artifact JSONs (zero fabricated numbers).
  - Full **loading, empty, and API error states**.

### Day 23 – Frontend and Backend Live Integration
- Connect React + Vite frontend (`frontend/`) to FastAPI (`http://localhost:8000`) via configurable `VITE_API_BASE_URL` and Vite proxy.
- Wire end-to-end prediction requests (`/predict/pixel`, `/predict/batch`, `/model/metadata`, `/health`, `/governance/drift-audit`) and verify response parsing.
- Test complete user workflows in browser (coordinate selection, spectrum upload, batch sweep, error handling when backend is offline or input is malformed) and fix CORS/schema/UI integration bugs.

### Day 24 – End-to-End Testing, Edge-Case Hardening & Optimization
- Expand `tests/` to cover:
  - Leakage-free preprocessing parity and real saved model loading.
  - Valid and invalid API inputs (`len != 200`, NaNs, out-of-bounds coords, empty payloads, malformed batch items).
  - Model inference consistency (verify frontend displayed predictions match exact backend JSON responses and `TerraSpectraPredictor` outputs).
- Run `npm run build` + frontend lint/tests, `pytest tests/ -v --cov`, `flake8`, and live server latency benchmarks; fix any critical bugs.

### Day 25 – Documentation Correction & Deployment Preparation
- Rewrite/update `README.md` and `docs/PROJECT_PROGRESS.md` to reflect:
  - Honest scientific methodology, dataset sources & licenses, and explicit limitations (no fabricated disease forecasting or real Sentinel-2 claims).
  - Verified actual model evaluation results from Day 17.
  - Clear architecture diagram (React + Vite → FastAPI → `TerraSpectraPredictor` + saved models).
  - Step-by-step installation, training, API, and frontend execution instructions.
- Update `Dockerfile` / `docker-compose.yml` (add `frontend` build/serve or multi-service setup, ensure `models/` and `src/` are packaged) and validate container/deployment configs.

### Day 26 – Final End-to-End Verification & Release
- Run full end-to-end verification (training reproducibility check, `pytest`, `flake8`, React production build `npm run build`, live FastAPI + React smoke test).
- Clean up unnecessary temporary/cache files without deleting any useful code, reports, or preserved Days 1–11 work.
- Verify repository structure, `requirements.txt`, `frontend/package.json`, `docs/PROJECT_AUDIT.md`, `docs/PROJECT_PROGRESS.md`, `docs/REMAINING_15_DAY_PLAN.md`, and `README.md`.
- Commit and push final release state to `origin main`, and prepare final project summary and demonstration walkthrough.
