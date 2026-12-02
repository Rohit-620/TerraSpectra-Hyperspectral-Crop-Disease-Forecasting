# TerraSpectra — Repository & Days 1–11 Audit

**Audit Date:** December 2, 2026  
**Audited Branch:** `Rohit-EDA-Analysis` (HEAD `a4eef34`)  
**Remote `origin/main`:** `a21fbd7` (initial README only)  
**Scope:** Full audit of existing datasets, scripts, notebooks, processed outputs, figures, backend/frontend code, tests, deployment manifests, documentation, and Git history prior to starting the 15-day continuation schedule (Days 12–26).

---

## 1. Executive Summary

Days 1–11 produced an extensive exploratory and experimental codebase on branch `Rohit-EDA-Analysis` (14 commits ahead of `origin/main`), including raw AVIRIS datasets (`data/raw/`), 12 Python scripts (`scripts/`), 10 Jupyter notebooks (`notebooks/`), 52 processed CSV/JSON outputs (`data/processed/`), 40 figures (`reports/figures/`), 11 module docs (`docs/`), 4 reports (`reports/`), a FastAPI service (`app/api.py`), a Streamlit dashboard (`app/app.py`), Docker/Kubernetes manifests, and 27 passing tests (`pytest tests/ -v`).

However, a rigorous engineering and scientific audit reveals **critical gaps between the existing artifacts and a genuinely functional, leakage-free, scientifically accurate end-to-end ML/DL web application**:

1. **No Saved Trained Models:** No trained `.pkl`, `.joblib`, `.pt`, or `.pth` weights are saved anywhere in the repository. All ML/DL models in `scripts/` were trained in memory and discarded.
2. **Backend/CLI Perform Zero Real Model Inference:** `app/api.py` (`/predict/pixel`, `/predict/batch`) and `scripts/cli.py` (`diagnose`) do not load any trained ML/DL model. `/health` returns a hardcoded `models_loaded` list, while predictions are computed from a deterministic weighted linear formula of 6 vegetation indices (`compute_composite_dsi_from_indices`).
3. **Scientific & Dataset Scope Overclaims:**
   - The actual datasets in `data/raw/` are **AVIRIS Indian Pines** (`145×145×200`, 16 crop/land-cover classes, June 1992) and **AVIRIS Salinas Valley** (`512×217×204`, 16 crop/phenology/weed classes, October 1998).
   - Neither dataset contains **verified pathogen/disease ground-truth labels**, **multi-temporal observations**, **geospatial CRS/coordinates**, or **paired Sentinel-2 satellite imagery**.
   - In `scripts/crop_disease_detection_forecasting.py`, the 4 "Disease Severity Stages" (`Stage 0–3`) are quartile buckets of a deterministic DSI formula computed from `PSRI`, `NDRE`, `PRI`, and `NDWI`. Therefore, the reported `95.78%` (`RF-Phys`) and `95.04%` (`SpectralFormer-Disease`) accuracies reflect predicting a formula from its own input indices rather than real field-measured disease labels.
   - By contrast, on the **real** 16-class Indian Pines crop/land-cover labels under leakage-free Disjoint Parcel Split, verified accuracies are `38.63%` (Random Forest), `30.25%` (1D-CNN), `36.59%` (2D-CNN), `31.75%` (3D-CNN), `36.55%` (HybridSN), `43.82%` (SpectralFormer), and `63.89%` (HS-MAE).
4. **Preprocessing & Evaluation Leakage:**
   - `scripts/deep_learning_spatial_spectral.py` and `scripts/crop_disease_detection_forecasting.py` fit `PCA(n_components=30)` on the **entire scene** prior to train/test splitting.
   - DL training loops evaluate on the test split after every epoch (`test_loader`) with no dedicated validation split, and `dl_benchmark_results.json` / `model_benchmark_results.json` lack confusion matrices for the 16-class models.
5. **Frontend Integration & Stack Gap:**
   - `app/app.py` is a Streamlit app that calls `TestClient(fastapi_app)` in-process instead of live HTTP requests, hardcodes sidebar metrics, and primarily displays static pre-generated PNGs and CSVs.
   - No React + Vite frontend exists yet (Node `v24.16.0` and npm `11.13.0` are available locally).
6. **Git Branch Rule Mismatch:**
   - All Days 1–11 work resides on `Rohit-EDA-Analysis`; local `main` does not exist yet and `origin/main` is at the initial commit `a21fbd7`.

---

## 2. Detailed Component Classification (Days 1–11)

| Component | Status | What Is Complete | Gaps / Issues Found |
| :--- | :--- | :--- | :--- |
| **Raw Datasets (`data/raw/`)** | **COMPLETED** | `Indian_pines.mat`, `Indian_pines_corrected.mat`, `Indian_pines_gt.mat`, `Salinas_corrected.mat`, `Salinas_gt.mat` present locally; download mirrors in `scripts/download_data.py`. | Gitignored (expected). No disease ground truth, temporal series, geospatial CRS, or Sentinel-2 data; license/citation notes need explicit documentation. |
| **EDA & Structural Inspection** | **COMPLETED** | Metadata JSONs, class distributions, wavelength CSV (`indian_pines_wavelengths.csv`), water-band removal docs, 3D tensor health checks, patch extraction (`k ∈ {5, 9, 13}`), spatial autocorrelation audit, 39-parcel 8-connected split definition, 8+ figures. | Wavelengths use nominal `np.linspace(400, 2450, 220)`. No standalone reusable preprocessing module (`src/`); code is duplicated across scripts. |
| **Feature Engineering & Classical ML** | **PARTIALLY COMPLETED** | 8 narrowband vegetation indices (`NDVI, NDRE, PRI, WBI, MSI, CRI1, MCARI, SAVI`), SAM matrix, RF Gini importance ranking (`band_importance_ranking.csv`), Random vs. Disjoint Parcel benchmarks (`model_benchmark_results.json`). | No saved classical model artifacts (`.joblib`/`.pkl`). No leakage-free `fit_transform` pipeline (`StandardScaler`/`PCA`/band selector). No systematic feature-set ablation saved for inference reuse. |
| **CNN & Deep Learning Models** | **PARTIALLY COMPLETED** | `Spectral1DCNN`, `Spatial2DCNN`, `SpatialSpectral3DCNN`, `HybridSN`, `SpectralFormer`, `HyperspectralMAE`, `DomainAdaptationTransformer` implemented and benchmarked (`dl_benchmark_results.json`, `transformer_benchmark_results.json`, training histories). | **Zero saved `.pt`/`.pth` model weights.** PCA-30 fit on full cube before splitting (leakage). No 3-way Train/Val/Test split. Minority classes (`Oats`, `Alfalfa`, `Grass-pasture-mowed`) suffer 0% recall in 1D-CNN without class weighting/handling. |
| **Model Evaluation & Selection** | **PARTIALLY COMPLETED** | OA, AA, Kappa, Macro-F1, Weighted-F1, per-class recall/F1 exported for classical & DL models. | Missing confusion matrices and precision/recall/F1 comparison reports for the real 16-class models; no justified best-model selection artifact for production inference. |
| **Prediction Pipeline** | **PENDING** (Critical Gap) | CLI (`scripts/cli.py`) and helper index formulas exist. | No reusable inference pipeline loading saved preprocessing config + trained model weights. No consistent input schema/validation between training and serving. |
| **Backend (`app/api.py`)** | **PARTIALLY COMPLETED** | FastAPI app with Lifespan handler, Pydantic V2 schemas, CORS, Prometheus `/metrics`, `/health`, `/model/metadata`, `/predict/pixel`, `/predict/batch`, `/forecast/trajectory`, `/scouting/optimize`, `/governance/drift-audit`; 9 API tests pass. | Does not load real trained models; `/health` hardcodes `models_loaded`. `/predict/pixel` raises `KeyError` (`500`) if body is empty when `cube_refl` is absent. `/predict/batch` and `/governance/drift-audit` do not validate 200-band vector length. |
| **Frontend (`app/app.py`)** | **PARTIALLY COMPLETED** | Streamlit dashboard renders raster layers, pixel spectrum plotter, and pre-generated figures/CSVs. | Uses `TestClient(fastapi_app)` in-process instead of HTTP calls; displays hardcoded sidebar telemetry and static charts; no React + Vite frontend exists yet. |
| **Testing & CI (`tests/`, `.github/`)** | **PARTIALLY COMPLETED** | 27/27 tests pass (`test_api.py`, `test_cli.py`, `test_deployment.py`, `test_pipeline.py`); `flake8` syntax check passes (0 critical errors); GitHub Actions CI workflow defined. | Tests validate dummy `[0.15]*200` arrays and formulaic DSI rather than trained model inference, invalid-input error handling, preprocessing parity, or live HTTP integration. |
| **Deployment Configs (`Dockerfile`, `deploy/`)** | **PARTIALLY COMPLETED** | Hardened non-root `Dockerfile`, `docker-compose.yml`, K8s YAML manifests, Prometheus config. | `Dockerfile` copies `app/`, `scripts/`, `docs/`, `data/`, `tests/` — will need saved `models/` / `src/` once added; `docker-compose.yml` only covers FastAPI + Streamlit + Prometheus. |
| **Documentation (`README.md`, `docs/`, `reports/`)** | **PARTIALLY COMPLETED** | Comprehensive module docs and figures exist. | Contains overclaims (e.g., 48–72 hr pre-visual disease warning, real Sentinel-2 super-resolution, validated yield/\$ savings) without clearly separating real crop-type classification from synthetic/heuristic simulations. Missing `PROJECT_AUDIT.md`, `PROJECT_PROGRESS.md`, `REMAINING_15_DAY_PLAN.md`. |

---

## 3. Baseline Verification Snapshot (Observed December 2, 2026)

- `git status`: Clean working tree on branch `Rohit-EDA-Analysis`.
- `pytest tests/ -v`: **27 passed, 1 warning in 64.58s**.
- `flake8 app scripts tests --count --select=E9,F63,F7,F82 --show-source --statistics`: **0 errors**.
- Local runtimes verified: `Python 3.13.5`, `Node v24.16.0`, `npm 11.13.0`.
