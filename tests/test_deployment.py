"""Tests verifying production deployment specifications, manifests, and Docker artifacts."""

import os
import yaml

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
K8S_DIR = os.path.join(BASE_DIR, "deploy", "k8s")
PROM_DIR = os.path.join(BASE_DIR, "deploy", "prometheus")


def test_requirements_files_exist():
    req_path = os.path.join(BASE_DIR, "requirements.txt")
    dev_req_path = os.path.join(BASE_DIR, "requirements-dev.txt")
    assert os.path.exists(req_path), "requirements.txt is missing"
    assert os.path.exists(dev_req_path), "requirements-dev.txt is missing"

    with open(req_path, "r", encoding="utf-8") as f:
        content = f.read()
    for pkg in ["fastapi", "torch", "scikit-learn", "spectral", "streamlit", "prometheus-client"]:
        assert pkg in content, f"Expected package {pkg} in requirements.txt"


def test_dockerfile_configuration():
    dockerfile_path = os.path.join(BASE_DIR, "Dockerfile")
    assert os.path.exists(dockerfile_path), "Dockerfile is missing"

    with open(dockerfile_path, "r", encoding="utf-8") as f:
        content = f.read()

    assert "FROM python:3.13-slim" in content
    assert "COPY src/ /workspace/src/" in content
    assert "COPY models/ /workspace/models/" in content
    assert "useradd" in content and "appuser" in content, "Non-root user must be configured"
    assert "USER appuser" in content
    assert "EXPOSE 8000" in content
    assert "EXPOSE 8501" in content
    assert "HEALTHCHECK" in content


def test_docker_compose_configuration():
    compose_path = os.path.join(BASE_DIR, "docker-compose.yml")
    assert os.path.exists(compose_path), "docker-compose.yml is missing"

    with open(compose_path, "r", encoding="utf-8") as f:
        compose_data = yaml.safe_load(f)

    assert "services" in compose_data
    services = compose_data["services"]
    assert "terraspectra-api" in services
    assert "terraspectra-frontend" in services
    assert "terraspectra-digital-twin" in services
    assert "terraspectra-prometheus" in services

    # Verify ports
    assert "8000:8000" in services["terraspectra-api"]["ports"]
    assert "5173:80" in services["terraspectra-frontend"]["ports"]
    assert "8501:8501" in services["terraspectra-digital-twin"]["ports"]
    assert "9090:9090" in services["terraspectra-prometheus"]["ports"]


def test_prometheus_configuration():
    prom_path = os.path.join(PROM_DIR, "prometheus.yml")
    assert os.path.exists(prom_path), "Prometheus configuration is missing"

    with open(prom_path, "r", encoding="utf-8") as f:
        prom_data = yaml.safe_load(f)

    assert "scrape_configs" in prom_data
    job_names = [j["job_name"] for j in prom_data["scrape_configs"]]
    assert "terraspectra-api" in job_names


def test_kubernetes_manifests():
    expected_manifests = [
        "namespace.yaml",
        "configmap.yaml",
        "api-deployment.yaml",
        "api-service.yaml",
        "frontend-deployment.yaml",
        "frontend-service.yaml",
        "digital-twin-deployment.yaml",
        "digital-twin-service.yaml",
        "hpa.yaml"
    ]

    for fname in expected_manifests:
        path = os.path.join(K8S_DIR, fname)
        assert os.path.exists(path), f"Missing Kubernetes manifest: {fname}"

        with open(path, "r", encoding="utf-8") as f:
            docs = list(yaml.safe_load_all(f))
            assert len(docs) > 0, f"Manifest {fname} could not be parsed as YAML"
            for doc in docs:
                assert "apiVersion" in doc
                assert "kind" in doc


def test_ci_workflow():
    ci_path = os.path.join(BASE_DIR, ".github", "workflows", "ci.yml")
    assert os.path.exists(ci_path), "GitHub Actions CI workflow is missing"

    with open(ci_path, "r", encoding="utf-8") as f:
        ci_data = yaml.safe_load(f)

    assert "jobs" in ci_data
    assert "lint" in ci_data["jobs"]
    assert "test" in ci_data["jobs"]
    assert "frontend-build" in ci_data["jobs"]
    assert "docker-build" in ci_data["jobs"]
