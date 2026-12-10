# TerraSpectra: Hyperspectral Crop Classification & Spectral Stress Analytics

## Overview

TerraSpectra is an end-to-end hyperspectral remote sensing and machine learning platform built around the **AVIRIS Indian Pines** (`145×145×200`, 16 crop/land-cover classes) and **AVIRIS Salinas Valley** (`512×217×204`, 16 crop/weed/phenology classes) benchmarks.

The platform pairs a leakage-free training/evaluation pipeline (`src/terraspectra/`) with a production **FastAPI** inference microservice (`app/api.py`), a **React + Vite** interactive analytics dashboard (`frontend/`), a unified CLI (`scripts/cli.py`), and containerized deployment manifests.

> **Scientific Scope & Dataset Integrity:**
> - Supervised ML/DL classification models are trained and evaluated strictly on **real 16-class AVIRIS Indian Pines crop and land-cover labels** under **3-way Disjoint Parcel + Spatial Sub-block splitting** (preventing spatial autocorrelation leakage).
> - Neither AVIRIS Indian Pines (single-date June 1992) nor Salinas Valley (single-date October 1998) contains verified pathogen/disease ground-truth labels, multi-temporal observations, geospatial CRS, or paired Sentinel-2 imagery.
> - Narrowband biophysical vegetation indices (`NDVI`, `NDRE`, `PRI`, `PSRI`, `WBI`, `NDWI`, `MCARI`, `SAVI`, `REIP`) are computed as **auxiliary spectral stress indicators**, and the DSI/VRA/epidemic trajectory endpoints are **exploratory parameterized simulations**.

## Verified Model Benchmark Highlights (Indian Pines, 13 Saved Models)

| Model | Paradigm | Single-Spectrum | Val Macro-F1 | Disjoint Test Macro-F1 | Disjoint Test OA | Random Split Macro-F1 (Leaky) | Latency / Sample |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Unweighted)** *(Selected)* | Classical ML | Yes | 0.4955 | **0.5056** | **0.4141** | 0.8730 | 0.0532 ms |
| **Extra Trees (Balanced)** *(Fallback)* | Classical ML | Yes | 0.5424 | 0.4899 | 0.4069 | 0.8764 | 0.0746 ms |
| **Random Forest (Balanced)** | Classical ML | Yes | 0.5477 | 0.4635 | 0.3835 | 0.8707 | 0.0827 ms |
| **SVM-RBF (Balanced)** | Classical ML | Yes | 0.5061 | 0.4482 | 0.3406 | 0.8726 | 0.7093 ms |
| **Spectral 1D-CNN (Unweighted)** | 1D/2D CNN | Yes | 0.4861 | 0.4191 | 0.3575 | 0.7867 | 0.0484 ms |
| **HybridSN 3D-2D (Weighted)** | 3D-CNN / Hybrid | 9×9 Patch | 0.5738 | 0.3839 | 0.2524 | 0.9995 | 0.2464 ms |
| **Spatial 2D-CNN (Weighted)** | 1D/2D CNN | 9×9 Patch | 0.6352 | 0.3802 | 0.2555 | 0.9981 | 0.2877 ms |
| **Spatial-Spectral 3D-CNN (Weighted)** | 3D-CNN | 9×9 Patch | 0.5232 | 0.3553 | 0.2381 | 0.9848 | 0.2437 ms |
| **SpectralFormer ViT (Weighted)** | Transformer | 9×9 Patch | 0.5456 | 0.3492 | 0.2489 | 0.9931 | 0.0782 ms |

*Key finding:* Random pixel splitting inflates Macro-F1 by `+0.30` to `+0.64` via spatial autocorrelation leakage. On unseen disjoint test parcels, `Random Forest (Unweighted)` achieves the strongest generalization (`0.5056` Macro-F1, `-0.0101` Val→Test gap) and is configured in [models/selected_model.json](file:///d:/TerraSpectra2026/models/selected_model.json).

## Architecture & Core Components

- **Leakage-Free Core Package (`src/terraspectra/`):**
  - [data_audit.py](file:///d:/TerraSpectra2026/src/terraspectra/data_audit.py): Tensor quality verification & per-class 8-connected parcel coverage audit.
  - [preprocessing.py](file:///d:/TerraSpectra2026/src/terraspectra/preprocessing.py): 3-way Disjoint Parcel + Spatial Sub-block splitting, radiometric scaling, and train-only `StandardScaler` / `PCA-30`.
  - [features.py](file:///d:/TerraSpectra2026/src/terraspectra/features.py): 10 narrowband biophysical/REIP features, Top-K band selection, and `SpectralFeaturePipeline`.
  - [baselines.py](file:///d:/TerraSpectra2026/src/terraspectra/baselines.py): Scikit-learn classical baselines training, evaluation, and persistence.
  - [models/](file:///d:/TerraSpectra2026/src/terraspectra/models/__init__.py): PyTorch `Spectral1DCNN`, `Spatial2DCNN`, `SpatialSpectral3DCNN`, `HybridSN`, and `SpectralFormer` with weighted `CrossEntropyLoss` and validation-only checkpointing.
  - [evaluation.py](file:///d:/TerraSpectra2026/src/terraspectra/evaluation.py): Unified 13-model generalization audit, 16-class confusion matrices, and selection manifest generation.
  - [inference.py](file:///d:/TerraSpectra2026/src/terraspectra/inference.py): `TerraSpectraPredictor` serving `.joblib` and `.pt` models with strict 200-band/bounds/NaN validation.
- **FastAPI Backend ([app/api.py](file:///d:/TerraSpectra2026/app/api.py)):**
  - `GET /health`, `GET /model/metadata`, `GET /dataset/overview`, `GET /dataset/scene-preview`, `GET /dataset/pixel-spectrum`, `GET /models/benchmarks`
  - `POST /predict/pixel`, `POST /predict/batch` (backed by `TerraSpectraPredictor` with HTTP `400`/`422` validation)
  - `POST /forecast/trajectory`, `POST /scouting/optimize`, `POST /governance/drift-audit`, `GET /metrics`
- **React + Vite Interactive Dashboard (`frontend/`):**
  - Overview & Dataset audit, interactive `145×145` Indian Pines scene canvas & 200-band (`400–2450 nm`) spectral inspector, Top-K probabilities, 13-model leaderboard & 16×16 confusion matrix heatmap, and agronomic/PSI drift tools.
  - Legacy Streamlit prototype remains available at [app/app.py](file:///d:/TerraSpectra2026/app/app.py).

## Quickstart

### 1. Run FastAPI Backend & React Frontend Locally

```bash
# Install Python dependencies
pip install -r requirements-dev.txt

# Start FastAPI backend (http://localhost:8000)
uvicorn app.api:app --host 0.0.0.0 --port 8000

# In a second terminal: start React + Vite dashboard (http://localhost:5173)
cd frontend
npm install
npm run dev
```

### 2. Unified CLI (`scripts/cli.py`)

```bash
python scripts/cli.py inspect --json
python scripts/cli.py diagnose -x 72 -y 72 --crop "Soybean-mintill"
python scripts/cli.py forecast --days 28 --intervention 14 --json
python scripts/cli.py drift-audit --drift-shift 0.05
python scripts/cli.py scout --limit 5 --json
```

### 3. Docker Compose (Full Stack)

```bash
docker compose up -d --build
# - React + Vite UI:     http://localhost:5173
# - FastAPI Microservice: http://localhost:8000 (Swagger: /docs)
# - Legacy Streamlit UI:  http://localhost:8501
# - Prometheus Telemetry: http://localhost:9090
```

### 4. Verification & Quality Gates

```bash
pytest tests/ -v --cov=src --cov=app --cov=scripts
flake8 src app scripts tests --count --select=E9,F63,F7,F82 --show-source --statistics
npm --prefix frontend run build
```
