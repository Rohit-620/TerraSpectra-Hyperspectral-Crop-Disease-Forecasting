# TerraSpectra — Phase 3 (Deployment, Edge & Digital Twin) Report

**Project:** TerraSpectra — Hyperspectral Crop Classification & Spectral Stress Analytics  
**Author:** Rohit Sahu  
**Branch:** `main`  
**Status:** Production-Hardened Full-Stack Deployment (`TerraSpectraPredictor`, FastAPI, React + Vite, Docker & Kubernetes)

---

## Scientific Scope & Verification Notice

- **Production Model-Backed Serving:** The live API (`app/api.py`), CLI (`scripts/cli.py`), and React + Vite dashboard (`frontend/`) execute real 16-class AVIRIS crop/land-cover inference via `TerraSpectraPredictor` (`src/terraspectra/inference.py`) loading `models/selected_model.json` (`Random Forest (Unweighted)`, Disjoint Test Macro-F1 `0.5056`, Test OA `0.4141`, `0.0532 ms/sample`).
- **Exploratory Simulation Modules:** Because AVIRIS Indian Pines lacks paired Sentinel-2 acquisitions, multi-temporal dates, geospatial CRS, and verified pathogen ground truth, the Sentinel-2 super-resolution (`Satellite2HyperNet` trained on spectrally resampled AVIRIS), RUE crop yield/dollar savings, INT8 synthetic pathology quantization, and Boustrophedon UAV waypoint scripts in `scripts/` represent **exploratory engineering prototypes and parameterized simulations**.

---

## 1. Production Architecture & Full-Stack Deliverables

1. **Reusable Inference Pipeline (`src/terraspectra/inference.py`):**
   - `TerraSpectraPredictor` loads `models/selected_model.json`, the exact training-time `SpectralFeaturePipeline` / `SpectralPreprocessor`, and `.joblib` or `.pt` weights.
   - Enforces strict 200-band spectral shape, finiteness (`NaN`/`Inf` rejection), reflectance `[0, 1]` / DN `[0, 10000]` bounds, and scene coordinate validation.
2. **RESTful FastAPI Microservice (`app/api.py`):**
   - Loads `TerraSpectraPredictor` on `lifespan` startup and reports truthful `/health` and `/model/metadata` status.
   - Executes real trained inference on `POST /predict/pixel` and `POST /predict/batch` with HTTP `400`/`422` validation.
   - Serves `/dataset/overview`, `/dataset/scene-preview`, `/dataset/pixel-spectrum`, `/models/benchmarks`, `/forecast/trajectory`, `/scouting/optimize`, `/governance/drift-audit` (PSI & Wasserstein-1), and `/metrics` (Prometheus).
3. **Interactive React + TypeScript + Vite Dashboard (`frontend/`):**
   - Connects over HTTP (`VITE_API_BASE_URL`) to FastAPI, providing an interactive `145×145` scene canvas (`Ground Truth`, `RGB`, `NDVI`), `400–2450 nm` 200-band spectrum plot, Top-K class probability bars, 13-model leaderboard with `16×16` confusion matrix heatmap, and agronomic/drift tools.
4. **Containerization, Kubernetes & CI/CD:**
   - Hardened non-root `Dockerfile`, `frontend/Dockerfile` (Nginx), `docker-compose.yml` (FastAPI + React + Streamlit + Prometheus), Kubernetes manifests (`deploy/k8s/` including `frontend-deployment.yaml` and `frontend-service.yaml`), and GitHub Actions (`.github/workflows/ci.yml`).

---

## 2. Exploratory Decision Support, Edge & Digital Twin Prototypes (`scripts/`)

| Module Script | Prototype Focus | Key Experimental Artifacts | Notes on Scope |
| :--- | :--- | :--- | :--- |
| `scripts/decision_support_xai.py` | Spectral feature attribution, EIL (`0.563` DSI), VRA prescription heuristics | `vra_prescription_summary.json`, `economic_impact_analysis.csv` | Uses parameterized EIL/cost assumptions over auxiliary DSI |
| `scripts/edge_optimization_mission_planning.py` | Dynamic INT8 quantization, SNR stress tests, Boustrophedon UAV pathing | `edge_quantization_benchmark.json`, `uav_mission_waypoints.json` | Synthetic SNR noise & local pixel-grid flight path simulation |
| `scripts/digital_twin_multiscale_fusion.py` | Spectral resampling (`Satellite2HyperNet`), RUE yield simulation, scouting rank | `spectral_super_resolution_metrics.json`, `yield_loss_simulation_summary.json` | Band-integrated AVIRIS proxy for Sentinel-2; simulated yield economics |
| `scripts/multitemporal_forecasting_mlops.py` | GDD/VPD logistic-suppression trajectory & PSI drift audit | `multitemporal_forecast_trajectories.json`, `sensor_drift_governance_metrics.json` | PSI audit operates on live/baseline Indian Pines spectra; forecast is parameterized |

---

## 3. Verification & Operational Quality Gates

- **Automated Test Suite (`tests/`):** Covers data audit, leakage-free preprocessing/features, classical baselines, PyTorch CNN/3D-CNN/Transformer roundtrips, model selection, `TerraSpectraPredictor` parity, FastAPI endpoints & malformed-input rejection, CLI commands, and Docker/K8s/CI manifests.
- **Static Checks & Frontend Build:** Verified via `flake8` (`0` syntax/undefined errors) and `npm --prefix frontend run build` (`tsc -b && vite build`).
