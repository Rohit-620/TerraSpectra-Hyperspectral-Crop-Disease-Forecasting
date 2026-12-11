"""Comprehensive FastAPI backend, validation, and model-inference integration tests."""

from __future__ import annotations

import json
import os
import tempfile

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

import app.api as api_module
from terraspectra.features import SpectralFeaturePipeline
from terraspectra.inference import TerraSpectraPredictor
from terraspectra.preprocessing import get_indian_pines_wavelengths

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture
def api_client_with_predictor():
    """
    Provide a TestClient guaranteed to have a real TerraSpectraPredictor loaded
    (using project artifacts when present, or a real synthetic RF bundle in CI).
    """
    api_module.load_server_cache(force_reload=True)
    if api_module.DATA_CACHE.get("predictor") is not None:
        yield TestClient(api_module.app)
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        rng = np.random.default_rng(7)
        wl = get_indian_pines_wavelengths()
        X_tr = rng.uniform(0.05, 0.50, size=(30, 200)).astype(np.float32)
        y_tr = np.repeat(np.array([1, 2, 11], dtype=np.int64), 10)
        X_tr[:10, 15:30] += 0.25
        X_tr[10:20, 70:85] += 0.25
        X_tr[20:, 120:135] += 0.25

        pipe = SpectralFeaturePipeline(mode="raw_plus_indices", wavelengths=wl, random_state=42)
        Z_tr = pipe.fit_transform(X_tr, y_tr)
        clf = RandomForestClassifier(n_estimators=10, random_state=42)
        clf.fit(Z_tr, y_tr)

        base_dir = os.path.join(tmpdir, "models", "baselines")
        os.makedirs(base_dir, exist_ok=True)
        pipe.save(os.path.join(base_dir, "feature_pipeline.joblib"))
        joblib.dump(clf, os.path.join(base_dir, "rf_ci.joblib"))

        manifest = {
            "dataset": "Synthetic-CI-200",
            "split_name": "disjoint_parcel_3way",
            "class_ids": [1, 2, 11],
            "class_names": {"1": "Alfalfa", "2": "Corn-notill", "11": "Soybean-mintill"},
            "selected_model": {
                "model_key": "rf_ci",
                "display_name": "Random Forest (CI)",
                "paradigm": "Classical ML",
                "model_source": "baselines",
                "artifact_dir": "models/baselines",
                "artifact_filename": "rf_ci.joblib",
                "preprocessor_filename": "feature_pipeline.joblib",
                "single_spectrum_compatible": True,
                "input_type": "raw_plus_indices",
                "patch_size": None,
                "val_metrics": {"macro_f1": 0.85},
                "test_metrics": {"macro_f1": 0.82},
            },
            "selection_rationale": "CI synthetic predictor",
        }
        sel_path = os.path.join(tmpdir, "models", "selected_model.json")
        with open(sel_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f)

        predictor = TerraSpectraPredictor(selected_model_path=sel_path, base_dir=tmpdir)
        cube = rng.uniform(0.05, 0.45, size=(12, 12, 200)).astype(np.float32)
        gt = np.ones((12, 12), dtype=np.int32)

        api_module.DATA_CACHE["predictor"] = predictor
        api_module.DATA_CACHE["predictors_by_key"] = {predictor.model_key: predictor}
        api_module.DATA_CACHE["cube_refl"] = cube
        api_module.DATA_CACHE["gt"] = gt
        api_module.DATA_CACHE["shape"] = (12, 12, 200)
        api_module.DATA_CACHE["baseline_mean_spectrum"] = np.mean(cube, axis=(0, 1))
        api_module.DATA_CACHE.pop("model_error", None)

        yield TestClient(api_module.app)

    api_module.load_server_cache(force_reload=True)


def test_root_endpoint(api_client_with_predictor: TestClient):
    response = api_client_with_predictor.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "service" in data


def test_health_endpoint(api_client_with_predictor: TestClient):
    response = api_client_with_predictor.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["version"] == "10.0.0"
    assert data["predictor_loaded"] is True
    assert len(data["models_loaded"]) >= 1
    assert data["active_model_key"] is not None


def test_health_degraded_when_predictor_missing():
    api_module.load_server_cache(force_reload=True)
    orig_pred = api_module.DATA_CACHE.get("predictor")
    orig_by_key = api_module.DATA_CACHE.get("predictors_by_key", {})
    try:
        api_module.DATA_CACHE["predictor"] = None
        api_module.DATA_CACHE["predictors_by_key"] = {}
        api_module.DATA_CACHE["model_error"] = "Missing test weight"
        client = TestClient(api_module.app)

        h = client.get("/health")
        assert h.status_code == 200
        hdata = h.json()
        assert hdata["status"] == "degraded"
        assert hdata["predictor_loaded"] is False
        assert hdata["models_loaded"] == []

        p = client.post("/predict/pixel", json={"reflectance": [0.15] * 200})
        assert p.status_code == 503
    finally:
        api_module.DATA_CACHE["predictor"] = orig_pred
        api_module.DATA_CACHE["predictors_by_key"] = orig_by_key
        api_module.DATA_CACHE.pop("model_error", None)


def test_model_metadata_and_benchmarks_endpoints(api_client_with_predictor: TestClient):
    meta_resp = api_client_with_predictor.get("/model/metadata")
    assert meta_resp.status_code == 200
    meta = meta_resp.json()
    assert meta["spectral_channels"] == 200
    assert len(meta["supported_classes"]) == 17
    assert len(meta["scientific_limitations"]) >= 2

    ds_resp = api_client_with_predictor.get("/dataset/overview")
    assert ds_resp.status_code == 200
    assert len(ds_resp.json()["wavelengths_nm"]) == 200

    bm_resp = api_client_with_predictor.get("/models/benchmarks")
    assert bm_resp.status_code == 200
    bm = bm_resp.json()
    assert bm["selected_model_key"] == "random_forest_unweighted"
    assert len(bm["leaderboard"]) == 13
    assert bm["inspected_model_detail"] is not None

    bm_bad = api_client_with_predictor.get("/models/benchmarks?model_key=nonexistent")
    assert bm_bad.status_code == 404


def test_predict_single_pixel_and_parity(api_client_with_predictor: TestClient):
    fake_refl = [0.15] * 200
    response = api_client_with_predictor.post(
        "/predict/pixel",
        json={"reflectance": fake_refl, "crop_type": "Soybean-mintill", "top_k": 3},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["predicted_class_id"] >= 1
    assert isinstance(data["predicted_class_name"], str)
    assert 0.0 <= data["confidence"] <= 1.0
    assert len(data["top_k_predictions"]) == 3
    assert "biophysical_indices" in data
    assert "stress_indicator_summary" in data
    assert 0.0 <= data["disease_severity_index"] <= 1.0
    assert data["safety_audit_passed"] is True

    # Parity check directly against TerraSpectraPredictor
    predictor = api_module.DATA_CACHE["predictor"]
    direct = predictor.predict_pixel(fake_refl, top_k=3)
    assert data["predicted_class_id"] == direct["predicted_class_id"]
    assert data["confidence"] == pytest.approx(direct["confidence"], abs=1e-5)

    # Coordinate inference + DN auto-scale
    coord_resp = api_client_with_predictor.post("/predict/pixel", json={"pixel_coord": [5, 5], "top_k": 5})
    assert coord_resp.status_code == 200
    coord_data = coord_resp.json()
    assert coord_data["ground_truth_class_id"] is not None

    dn_resp = api_client_with_predictor.post(
        "/predict/pixel",
        json={"reflectance": [1500.0] * 200, "input_unit": "auto"},
    )
    assert dn_resp.status_code == 200
    assert dn_resp.json()["input_unit_resolved"] == "dn_scaled"
    assert dn_resp.json()["predicted_class_id"] == data["predicted_class_id"]


def test_predict_pixel_validation_errors(api_client_with_predictor: TestClient):
    # Empty payload (neither reflectance nor pixel_coord)
    r_empty = api_client_with_predictor.post("/predict/pixel", json={})
    assert r_empty.status_code == 422

    # Wrong band count
    r_short = api_client_with_predictor.post("/predict/pixel", json={"reflectance": [0.2] * 199})
    assert r_short.status_code == 422
    r_long = api_client_with_predictor.post("/predict/pixel", json={"reflectance": [0.2] * 201})
    assert r_long.status_code == 422

    # Out-of-range reflectance
    r_neg = api_client_with_predictor.post("/predict/pixel", json={"reflectance": [-0.05] * 200})
    assert r_neg.status_code == 422
    r_high = api_client_with_predictor.post("/predict/pixel", json={"reflectance": [1.5] * 200})
    assert r_high.status_code == 422

    # Out-of-bounds scene coordinates
    r_oob = api_client_with_predictor.post("/predict/pixel", json={"pixel_coord": [999, 5]})
    assert r_oob.status_code == 400


def test_predict_batch_pixels_and_validation(api_client_with_predictor: TestClient):
    pixels = [{"id": i, "reflectance": [0.2] * 200} for i in range(3)]
    response = api_client_with_predictor.post("/predict/batch", json={"pixels": pixels, "crop_type": "Corn-mintill"})
    assert response.status_code == 200
    data = response.json()
    assert data["total_pixels_processed"] == 3
    assert len(data["results"]) == 3
    assert "predicted_class_id" in data["results"][0]
    assert "class_distribution" in data

    # Empty batch rejected
    r_empty = api_client_with_predictor.post("/predict/batch", json={"pixels": []})
    assert r_empty.status_code == 400

    # Batch item missing both reflectance and coord rejected
    r_missing = api_client_with_predictor.post("/predict/batch", json={"pixels": [{"id": 1}]})
    assert r_missing.status_code == 422

    # Batch item with invalid band count rejected
    r_bad_len = api_client_with_predictor.post(
        "/predict/batch", json={"pixels": [{"id": 1, "reflectance": [0.2] * 100}]}
    )
    assert r_bad_len.status_code == 422


def test_forecast_trajectory(api_client_with_predictor: TestClient):
    payload = {
        "initial_dsi": 0.25,
        "days_ahead": 28,
        "intervention_day": 7,
        "daily_gdd": 12.5,
        "mean_vpd_kpa": 1.6,
        "crop_type": "Soybean",
    }
    response = api_client_with_predictor.post("/forecast/trajectory", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["intervention_applied"] is True
    assert len(data["forecasted_dsi"]) > 0


def test_scouting_optimize(api_client_with_predictor: TestClient):
    response = api_client_with_predictor.post("/scouting/optimize?max_checkpoints=3")
    assert response.status_code == 200
    data = response.json()
    assert data["total_parcels_prioritized"] <= 3


def test_drift_audit_and_validation(api_client_with_predictor: TestClient):
    sampled = [[0.18] * 200 for _ in range(6)]
    response = api_client_with_predictor.post("/governance/drift-audit", json={"sampled_reflectance": sampled})
    assert response.status_code == 200
    data = response.json()
    assert "mean_psi" in data
    assert "governance_status" in data

    # Too few spectra
    r_few = api_client_with_predictor.post(
        "/governance/drift-audit", json={"sampled_reflectance": [[0.18] * 200] * 3}
    )
    assert r_few.status_code == 400

    # Wrong band dimension
    r_bad_dim = api_client_with_predictor.post(
        "/governance/drift-audit", json={"sampled_reflectance": [[0.18] * 150] * 6}
    )
    assert r_bad_dim.status_code == 422


def test_metrics_endpoint(api_client_with_predictor: TestClient):
    response = api_client_with_predictor.get("/metrics")
    assert response.status_code == 200
    assert "terraspectra" in response.text


def test_real_indian_pines_api_inference():
    """Verify real project Random Forest model + scene pixel inference when local artifacts exist."""
    sel_path = os.path.join(BASE_DIR, "models", "selected_model.json")
    best_joblib = os.path.join(BASE_DIR, "models", "baselines", "random_forest_unweighted.joblib")
    raw_mat = os.path.join(BASE_DIR, "data", "raw", "Indian_pines_corrected.mat")
    if not (os.path.exists(sel_path) and os.path.exists(best_joblib) and os.path.exists(raw_mat)):
        pytest.skip("Real local artifacts or raw dataset not present.")

    api_module.load_server_cache(force_reload=True)
    client = TestClient(api_module.app)

    preview = client.get("/dataset/scene-preview").json()
    assert preview["available"] is True
    sx, sy = preview["sample_coords_by_class"]["11"]  # Soybean-mintill

    spec_res = client.get(f"/dataset/pixel-spectrum?x={sx}&y={sy}")
    assert spec_res.status_code == 200
    assert spec_res.json()["ground_truth_class_name"] == "Soybean-mintill"

    bad_spec_res = client.get("/dataset/pixel-spectrum?x=999&y=10")
    assert bad_spec_res.status_code == 400

    pred_res = client.post("/predict/pixel", json={"pixel_coord": [sx, sy], "top_k": 5})
    assert pred_res.status_code == 200
    pred = pred_res.json()
    assert pred["model_key"] == "random_forest_unweighted"
    assert pred["ground_truth_class_name"] == "Soybean-mintill"

    # Spatial patch model must be rejected cleanly on /predict/pixel
    bad_model = client.post(
        "/predict/pixel",
        json={"pixel_coord": [sx, sy], "model_key": "spatial_2dcnn_balanced"},
    )
    assert bad_model.status_code == 400
