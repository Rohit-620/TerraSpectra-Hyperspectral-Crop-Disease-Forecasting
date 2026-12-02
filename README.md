# TerraSpectra: Intelligent Crop Disease Detection & Forecasting

## Overview

TerraSpectra is an AI-driven agricultural remote sensing system leveraging hyperspectral imaging and machine learning to analyze crop health, identify disease conditions, and support precision intervention.

Unlike conventional RGB imaging, hyperspectral imaging captures narrow, contiguous spectral bands across the Visible, Near-Infrared (NIR), and Shortwave-Infrared (SWIR) domains, revealing biochemical shifts associated with crop stress and pathology.

## Key Research Objectives

- Characterize hyperspectral signatures of healthy and stressed crops across VIS-NIR-SWIR wavelengths.
- Extract diagnostic narrowband biophysical vegetation indices (NDVI, NDRE, PRI, PSRI, NDWI).
- Mitigate spatial autocorrelation leakage through spatial disjoint parcel partitioning.
- Develop and evaluate machine learning, deep learning, and transformer architectures.
- Index disease severity stages and simulate epidemiological spatiotemporal progression.
- Provide explainable decision support and variable-rate fungicide prescription.
- Optimize edge deployment via INT8 quantization and UAV mission planning.
- Implement multi-scale satellite-to-hyperspectral super-resolution within an agricultural digital twin.
- Deploy a production RESTful FastAPI microservice with MLOps sensor drift governance.

## Technical Architecture & Modules

| Module | Core Deliverables & Technical Scope | Documentation & Notebooks |
|---|---|---|
| **Data Ingestion & Sensor Profiling** | Sensor benchmarking (AVIRIS Indian Pines, Salinas Valley), radiometric calibration, atmospheric water absorption band removal. | [docs/dataset_documentation.md](file:///d:/TerraSpectra2026/docs/dataset_documentation.md)<br>[notebooks/dataset_exploration.ipynb](file:///d:/TerraSpectra2026/notebooks/dataset_exploration.ipynb) |
| **Structural Ingestion & Spatial Partitioning** | 3D tensor formatting, spectrometer calibration, patch extraction engine, spatial autocorrelation leakage audit, 39-parcel disjoint partitioning. | [docs/structural_inspection_patching.md](file:///d:/TerraSpectra2026/docs/structural_inspection_patching.md)<br>[notebooks/structural_inspection_patching.ipynb](file:///d:/TerraSpectra2026/notebooks/structural_inspection_patching.ipynb) |
| **Biophysical Indices & Classical Baselines** | Narrowband vegetation indices, Spectral Angle Mapper geometry, classical model benchmarking (RF, SVM, KNN), spatial generalization analysis. | [docs/spectral_indices_classical_baselines.md](file:///d:/TerraSpectra2026/docs/spectral_indices_classical_baselines.md)<br>[notebooks/spectral_indices_classical_baselines.ipynb](file:///d:/TerraSpectra2026/notebooks/spectral_indices_classical_baselines.ipynb) |
| **Spatial-Spectral Deep Learning** | 1D-CNN, 2D-CNN, 3D-CNN, and HybridSN architectures on reduced spectral components, full-scene thematic inference. | [docs/spatial_spectral_deep_learning.md](file:///d:/TerraSpectra2026/docs/spatial_spectral_deep_learning.md)<br>[notebooks/deep_learning_spatial_spectral.ipynb](file:///d:/TerraSpectra2026/notebooks/deep_learning_spatial_spectral.ipynb) |
| **Transformers & Self-Supervised Foundation** | SpectralFormer Vision Transformer, Hyperspectral Masked Autoencoders (HS-MAE), CORAL cross-scene domain adaptation. | [docs/transformers_self_supervised_learning.md](file:///d:/TerraSpectra2026/docs/transformers_self_supervised_learning.md)<br>[notebooks/transformers_self_supervised_learning.ipynb](file:///d:/TerraSpectra2026/notebooks/transformers_self_supervised_learning.ipynb) |
| **Pathology Staging & Epidemiological Modeling** | Biophysical Composite Disease Severity Index (DSI), pre-visual stress detection, 2D reaction-diffusion epidemic forecasting. | [docs/crop_disease_detection_forecasting.md](file:///d:/TerraSpectra2026/docs/crop_disease_detection_forecasting.md)<br>[notebooks/crop_disease_detection_forecasting.ipynb](file:///d:/TerraSpectra2026/notebooks/crop_disease_detection_forecasting.ipynb) |
| **Explainable AI & Variable-Rate Prescription** | Integrated Gradients, TreeSHAP spectral attribution, Economic Injury Level modeling, Variable-Rate Application (VRA) prescription. | [docs/decision_support_xai_deployment.md](file:///d:/TerraSpectra2026/docs/decision_support_xai_deployment.md)<br>[notebooks/decision_support_xai_deployment.ipynb](file:///d:/TerraSpectra2026/notebooks/decision_support_xai_deployment.ipynb) |
| **Edge Optimization & Drone Mission Planning** | Dynamic INT8 quantization, sensor noise robustness testing, Boustrophedon autonomous UAV flight path generation, GeoJSON export. | [docs/edge_optimization_mission_planning.md](file:///d:/TerraSpectra2026/docs/edge_optimization_mission_planning.md)<br>[notebooks/edge_optimization_mission_planning.ipynb](file:///d:/TerraSpectra2026/notebooks/edge_optimization_mission_planning.ipynb) |
| **Digital Twin & Multiscale Fusion** | Satellite-to-hyperspectral super-resolution (Satellite2HyperNet), Radiation-Use Efficiency crop yield loss modeling, conformal scouting route optimization, Streamlit dashboard. | [docs/digital_twin_multiscale_fusion.md](file:///d:/TerraSpectra2026/docs/digital_twin_multiscale_fusion.md)<br>[notebooks/digital_twin_multiscale_fusion.ipynb](file:///d:/TerraSpectra2026/notebooks/digital_twin_multiscale_fusion.ipynb) |
| **Production Microservice & MLOps Governance** | Phenology-coupled progression modeling, asynchronous RESTful FastAPI microservice, Population Stability Index (PSI) drift monitoring. | [docs/multitemporal_forecasting_mlops.md](file:///d:/TerraSpectra2026/docs/multitemporal_forecasting_mlops.md)<br>[notebooks/multitemporal_forecasting_mlops.ipynb](file:///d:/TerraSpectra2026/notebooks/multitemporal_forecasting_mlops.ipynb) |
| **Production Containerization & Orchestration** | Hardened multi-stage Docker containerization, multi-service Docker Compose, Kubernetes cloud/edge manifests (HPA), Prometheus observability, and GitHub Actions CI/CD automation. | [docs/production_deployment_release.md](file:///d:/TerraSpectra2026/docs/production_deployment_release.md) |

## Technical Stack

- **Language:** Python
- **Scientific Computing:** NumPy, SciPy, Pandas
- **Machine Learning & Deep Learning:** Scikit-learn, PyTorch
- **Image & Spectral Processing:** OpenCV, Spectral Python
- **Visualization:** Matplotlib, Seaborn
- **Application Services:** FastAPI, Streamlit, Uvicorn

## Project Structure

```
TerraSpectra2026/
├── .github/
│   └── workflows/
│       └── ci.yml
├── app/
│   ├── api.py
│   └── app.py
├── data/
│   ├── processed/
│   └── raw/
├── deploy/
│   ├── k8s/
│   │   ├── api-deployment.yaml
│   │   ├── api-service.yaml
│   │   ├── configmap.yaml
│   │   ├── digital-twin-deployment.yaml
│   │   ├── digital-twin-service.yaml
│   │   ├── hpa.yaml
│   │   └── namespace.yaml
│   └── prometheus/
│       └── prometheus.yml
├── docs/
│   ├── PROJECT_AUDIT.md
│   ├── PROJECT_PROGRESS.md
│   ├── REMAINING_15_DAY_PLAN.md
│   ├── crop_disease_detection_forecasting.md
│   ├── dataset_documentation.md
│   ├── decision_support_xai_deployment.md
│   ├── digital_twin_multiscale_fusion.md
│   ├── edge_optimization_mission_planning.md
│   ├── multitemporal_forecasting_mlops.md
│   ├── production_deployment_release.md
│   ├── spatial_spectral_deep_learning.md
│   ├── spectral_indices_classical_baselines.md
│   ├── structural_inspection_patching.md
│   └── transformers_self_supervised_learning.md
├── models/
├── notebooks/
│   ├── crop_disease_detection_forecasting.ipynb
│   ├── dataset_exploration.ipynb
│   ├── decision_support_xai_deployment.ipynb
│   ├── deep_learning_spatial_spectral.ipynb
│   ├── digital_twin_multiscale_fusion.ipynb
│   ├── edge_optimization_mission_planning.ipynb
│   ├── multitemporal_forecasting_mlops.ipynb
│   ├── spectral_indices_classical_baselines.ipynb
│   ├── structural_inspection_patching.ipynb
│   └── transformers_self_supervised_learning.ipynb
├── reports/
│   ├── capstone_research_writeup.md
│   ├── deep_learning_pathology_report.md
│   ├── edge_deployment_digital_twin_report.md
│   ├── exploratory_data_analysis.md
│   └── figures/
├── scripts/
│   ├── cli.py
│   ├── crop_disease_detection_forecasting.py
│   ├── dataset_verification.py
│   ├── decision_support_xai.py
│   ├── deep_learning_spatial_spectral.py
│   ├── digital_twin_multiscale_fusion.py
│   ├── download_data.py
│   ├── edge_optimization_mission_planning.py
│   ├── multitemporal_forecasting_mlops.py
│   ├── spectral_indices_classical_baselines.py
│   ├── structural_inspection_patching.py
│   └── transformers_mae_transfer.py
├── src/
│   └── terraspectra/
├── tests/
│   ├── conftest.py
│   ├── test_api.py
│   ├── test_cli.py
│   ├── test_deployment.py
│   └── test_pipeline.py
├── .dockerignore
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

## Quickstart & Production Operations

### 1. Unified Command-Line Interface (`terraspectra-cli`)

```bash
# Sensor Radiometry & Cube Inspection
python scripts/cli.py inspect --json

# Hyperspectral Pixel Pathology Diagnosis & VRA Prescription
python scripts/cli.py diagnose -x 72 -y 72 --crop "Soybean-mintill"

# Epidemic Multi-Temporal Disease Progression Simulation
python scripts/cli.py forecast --days 28 --intervention 14 --json

# Spectrometer Optical Drift Audit via PSI
python scripts/cli.py drift-audit --drift-shift 0.05

# Autonomous Drone Scouting Waypoint Ranking
python scripts/cli.py scout --limit 5 --json
```

### 2. Multi-Container Orchestration (Docker Compose)

```bash
# Build and deploy FastAPI, Streamlit Digital Twin, and Prometheus
docker compose up -d --build

# Service endpoints:
# - FastAPI Microservice: http://localhost:8000 (Docs: http://localhost:8000/docs)
# - Streamlit Digital Twin: http://localhost:8501
# - Prometheus Telemetry: http://localhost:9090
```

### 3. Verification Test Suite

```bash
pytest tests/ -v
```
