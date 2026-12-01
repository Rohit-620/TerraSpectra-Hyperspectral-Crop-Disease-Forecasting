import pytest
from fastapi.testclient import TestClient
from app.api import app, load_server_cache

client = TestClient(app)

def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "service" in data

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["version"] == "10.0.0"
    assert "models_loaded" in data

def test_model_metadata_endpoint():
    response = client.get("/model/metadata")
    assert response.status_code == 200
    data = response.json()
    assert data["spectral_channels"] == 200
    assert len(data["supported_classes"]) == 17

def test_predict_single_pixel():
    fake_refl = [0.15] * 200
    response = client.post("/predict/pixel", json={"reflectance": fake_refl, "crop_type": "Soybean-mintill"})
    assert response.status_code == 200
    data = response.json()
    assert "predicted_stage_id" in data
    assert "disease_severity_index" in data
    assert 0.0 <= data["disease_severity_index"] <= 1.0
    assert data["safety_audit_passed"] is True

def test_predict_batch_pixels():
    pixels = [{"id": i, "reflectance": [0.2] * 200} for i in range(3)]
    response = client.post("/predict/batch", json={"pixels": pixels, "crop_type": "Corn-mintill"})
    assert response.status_code == 200
    data = response.json()
    assert data["total_pixels_processed"] == 3
    assert len(data["results"]) == 3

def test_forecast_trajectory():
    payload = {
        "initial_dsi": 0.25,
        "days_ahead": 28,
        "intervention_day": 7,
        "daily_gdd": 12.5,
        "mean_vpd_kpa": 1.6,
        "crop_type": "Soybean"
    }
    response = client.post("/forecast/trajectory", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["intervention_applied"] is True
    assert len(data["forecasted_dsi"]) > 0

def test_scouting_optimize():
    response = client.post("/scouting/optimize?max_checkpoints=3")
    assert response.status_code == 200
    data = response.json()
    assert data["total_parcels_prioritized"] <= 3

def test_drift_audit():
    sampled = [[0.18] * 200 for _ in range(6)]
    response = client.post("/governance/drift-audit", json={"sampled_reflectance": sampled})
    assert response.status_code == 200
    data = response.json()
    assert "mean_psi" in data
    assert "governance_status" in data

def test_metrics_endpoint():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "terraspectra" in response.text
