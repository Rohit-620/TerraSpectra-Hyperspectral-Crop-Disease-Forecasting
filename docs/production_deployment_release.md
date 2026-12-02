# TerraSpectra — Production Deployment & Cloud/Edge Orchestration Guide

**Module:** Production Containerization, CI/CD Pipeline & Orchestration (Milestone 11)  
**Author:** Rohit Sahu (ML Engineering & Hyperspectral Remote Sensing Lead)  
**Date:** November 30, 2026  

---

## 1. Overview & Architectural Scope

Milestone 11 bridges the gap between scientific machine learning models and industrial remote sensing operations. It packages the entire TerraSpectra stack into production-grade containerized microservices, autonomous CLI tools, Kubernetes cloud configurations, and automated CI/CD pipelines.

```
                    +------------------------------------+
                    |  Sentinel-2 / Drone Hyperspectral  |
                    +-----------------+------------------+
                                      |
                                      v
                    +------------------------------------+
                    |    TerraSpectra CLI / Edge Box     |
                    | (scripts/cli.py - Sub-20us / px)   |
                    +-----------------+------------------+
                                      |
            +-------------------------+-------------------------+
            |                                                   |
            v                                                   v
+-----------------------+                           +-----------------------+
|  FastAPI Microservice |                           | Streamlit Digital     |
| (app/api.py :8000)    | <-----------------------> | Twin (app/app.py :8501)|
+-----------+-----------+                           +-----------------------+
            |
            v
+-----------------------+
| Prometheus Telemetry  |
| (:9090 /metrics)      |
+-----------------------+
```

---

## 2. Containerization with Docker & Docker Compose

### 2.1. Multi-Stage Hardened Dockerfile
The production `Dockerfile` enforces security best practices:
- **Base Image:** Minimal `python:3.13-slim` image to reduce attack surface and container footprint.
- **Unprivileged User:** Executes under `appuser:appgroup` (UID 10001) rather than root.
- **Embedded Healthchecks:** Probes `http://localhost:8000/health` with a 30-second interval.
- **Multi-Port Support:** Exposes port `8000` (FastAPI REST service) and port `8501` (Streamlit Digital Twin).

### 2.2. Multi-Service Composition (`docker-compose.yml`)
To orchestrate the complete platform locally or on a field server:

```bash
# Launch FastAPI, Streamlit Digital Twin, and Prometheus
docker compose up -d --build

# Verify running services
docker compose ps

# View real-time logs
docker compose logs -f terraspectra-api
```

Services exposed:
- **FastAPI REST API:** `http://localhost:8000` (Docs: `http://localhost:8000/docs`)
- **Digital Twin UI:** `http://localhost:8501`
- **Prometheus Metrics:** `http://localhost:9090`

---

## 3. Kubernetes Cloud & Edge Deployment (`deploy/k8s/`)

For enterprise scale and multi-tenant agricultural deployments, Kubernetes manifests provide high availability and dynamic scaling:

```bash
# Apply all Kubernetes manifests to the cluster
kubectl apply -f deploy/k8s/namespace.yaml
kubectl apply -f deploy/k8s/configmap.yaml
kubectl apply -f deploy/k8s/api-deployment.yaml
kubectl apply -f deploy/k8s/api-service.yaml
kubectl apply -f deploy/k8s/digital-twin-deployment.yaml
kubectl apply -f deploy/k8s/digital-twin-service.yaml
kubectl apply -f deploy/k8s/hpa.yaml
```

Key Kubernetes capabilities:
- **Zero-Downtime Rolling Updates:** `maxSurge: 1`, `maxUnavailable: 0` ensures uninterrupted drone telemetry streaming during updates.
- **Horizontal Pod Autoscaling (HPA):** Dynamically scales API pods from 2 to 10 instances based on 75% target CPU utilization.
- **Prometheus Auto-Scraping:** Configured with `prometheus.io/scrape: "true"` annotations.

---

## 4. Unified CLI Orchestrator (`scripts/cli.py`)

The unified CLI provides a scriptable interface for field laptops, ground control stations, and drone payloads without requiring an active browser:

```bash
# Inspect raw sensor cubes and wavelength files
python scripts/cli.py inspect --json

# Diagnose crop pathology at specific field coordinates
python scripts/cli.py diagnose -x 72 -y 72 --crop "Soybean-mintill"

# Simulate disease progression trajectory with GDD and intervention
python scripts/cli.py forecast --days 28 --intervention 14 --json

# Audit sensor optic calibration drift using Population Stability Index (PSI)
python scripts/cli.py drift-audit --drift-shift 0.05

# Export top priority drone scouting checkpoints
python scripts/cli.py scout --limit 5 --json
```

---

## 5. Automated CI/CD Pipeline (`.github/workflows/ci.yml`)

The GitHub Actions pipeline enforces quality gates on every push and pull request:
1. **Lint Job:** Executes `flake8` to enforce PEP 8 style standards and verify code syntax.
2. **Test & Coverage Job:** Runs `pytest` across all unit, pipeline, CLI, and deployment test suites, reporting statement coverage.
3. **Container Build Job:** Builds the production Docker image to guarantee container reproducibility.
