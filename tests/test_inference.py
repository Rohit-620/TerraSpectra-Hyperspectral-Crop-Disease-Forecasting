"""Unit and training-inference parity tests for TerraSpectraPredictor."""

import json
import os
import tempfile

import joblib
import numpy as np
import pytest
import torch
from sklearn.ensemble import RandomForestClassifier

from terraspectra.baselines import load_baseline_bundle
from terraspectra.features import BIOPHYSICAL_FEATURE_NAMES, SpectralFeaturePipeline
from terraspectra.inference import TerraSpectraPredictor
from terraspectra.models import Spectral1DCNN, load_cnn_bundle
from terraspectra.preprocessing import SpectralPreprocessor, get_indian_pines_wavelengths, load_indian_pines

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _build_synthetic_workspace(tmpdir: str):
    rng = np.random.default_rng(99)
    wl = get_indian_pines_wavelengths()
    X_tr = rng.uniform(0.05, 0.55, size=(60, 200)).astype(np.float32)
    y_tr = np.repeat(np.array([1, 2, 3], dtype=np.int64), 20)
    X_tr[:20, 10:25] += 0.30
    X_tr[20:40, 60:75] += 0.30
    X_tr[40:, 120:135] += 0.30

    pipe = SpectralFeaturePipeline(mode="raw_plus_indices", wavelengths=wl, random_state=42)
    Z_tr = pipe.fit_transform(X_tr, y_tr)
    clf = RandomForestClassifier(n_estimators=20, random_state=42)
    clf.fit(Z_tr, y_tr)

    base_dir = os.path.join(tmpdir, "models", "baselines")
    os.makedirs(base_dir, exist_ok=True)
    pipe.save(os.path.join(base_dir, "feature_pipeline.joblib"))
    joblib.dump(clf, os.path.join(base_dir, "rf_synth.joblib"))

    # Also persist a 1D-CNN model as fallback
    prep_1d = SpectralPreprocessor(use_scaler=True, pca_components=None, random_state=42).fit(X_tr)
    cnn_dir = os.path.join(tmpdir, "models", "cnn")
    os.makedirs(cnn_dir, exist_ok=True)
    prep_1d.save(os.path.join(cnn_dir, "prep_1d.joblib"))
    cnn = Spectral1DCNN(in_bands=200, num_classes=3, dropout=0.1)
    cnn.eval()
    torch.save(
        {
            "architecture": "Spectral1DCNN",
            "model_kwargs": {"in_bands": 200, "num_classes": 3, "dropout": 0.1},
            "class_ids": [1, 2, 3],
            "state_dict": cnn.state_dict(),
        },
        os.path.join(cnn_dir, "cnn_1d.pt"),
    )

    manifest = {
        "dataset": "Synthetic-200",
        "split_name": "disjoint_parcel_3way",
        "class_ids": [1, 2, 3],
        "class_names": {"1": "Alfalfa", "2": "Corn-notill", "3": "Corn-mintill"},
        "selected_model": {
            "model_key": "rf_synth",
            "display_name": "Random Forest (Synthetic)",
            "paradigm": "Classical ML",
            "model_source": "baselines",
            "artifact_dir": "models/baselines",
            "artifact_filename": "rf_synth.joblib",
            "preprocessor_filename": "feature_pipeline.joblib",
            "single_spectrum_compatible": True,
            "input_type": "raw_plus_indices",
            "patch_size": None,
            "val_metrics": {"macro_f1": 0.9},
            "test_metrics": {"macro_f1": 0.9},
        },
        "fallback_model": {
            "model_key": "cnn_1d",
            "display_name": "Spectral 1D-CNN (Synthetic)",
            "paradigm": "1D/2D CNN",
            "model_source": "cnn",
            "artifact_dir": "models/cnn",
            "artifact_filename": "cnn_1d.pt",
            "preprocessor_filename": "prep_1d.joblib",
            "single_spectrum_compatible": True,
            "input_type": "spectral_1d",
            "patch_size": None,
            "val_metrics": {"macro_f1": 0.5},
            "test_metrics": {"macro_f1": 0.5},
        },
        "selection_rationale": "Synthetic test manifest",
    }
    sel_path = os.path.join(tmpdir, "models", "selected_model.json")
    with open(sel_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f)

    return sel_path, clf, pipe, cnn, prep_1d, X_tr


def test_predictor_synthetic_parity_and_validation():
    with tempfile.TemporaryDirectory() as tmpdir:
        sel_path, clf, pipe, cnn, prep_1d, X_tr = _build_synthetic_workspace(tmpdir)
        predictor = TerraSpectraPredictor(selected_model_path=sel_path, base_dir=tmpdir)

        # Single pixel parity against raw pipeline + classifier
        sample = X_tr[5]
        res = predictor.predict_pixel(sample, top_k=3)
        expected_probs = clf.predict_proba(pipe.transform(sample.reshape(1, -1)))[0]
        expected_cid = int(clf.classes_[int(np.argmax(expected_probs))])
        assert res["predicted_class_id"] == expected_cid
        assert res["confidence"] == pytest.approx(float(np.max(expected_probs)), abs=1e-5)
        assert len(res["top_k_predictions"]) == 3
        assert set(res["biophysical_indices"].keys()) == set(BIOPHYSICAL_FEATURE_NAMES)
        assert "not establish confirmed pathogen" in res["stress_indicator_summary"]["scientific_scope_note"]

        # Batch parity
        batch_res = predictor.predict_batch(X_tr[:6], top_k=2)
        assert batch_res["total_samples"] == 6
        assert len(batch_res["predictions"]) == 6
        assert batch_res["predictions"][5]["predicted_class_id"] == expected_cid

        # DN auto-scaling vs strict reflectance bounds
        dn_spec = sample * 10000.0
        with pytest.raises(ValueError, match="reflectance"):
            predictor.predict_pixel(dn_spec, input_unit="reflectance")
        dn_res = predictor.predict_pixel(dn_spec, input_unit="auto")
        assert dn_res["input_unit_resolved"] == "dn_scaled"
        assert dn_res["predicted_class_id"] == expected_cid

        # Invalid input edge cases
        for bad in (
            [],
            np.zeros(199, dtype=np.float32),
            np.zeros(201, dtype=np.float32),
            np.full(200, np.nan, dtype=np.float32),
            np.full(200, np.inf, dtype=np.float32),
            np.full(200, -0.1, dtype=np.float32),
            np.full(200, 1.5, dtype=np.float32),
        ):
            with pytest.raises(ValueError):
                predictor.predict_pixel(bad)

        # Scene coordinate prediction + bounds check
        cube = np.stack([X_tr[:9].reshape(3, 3, 200)], axis=0)[0]
        coord_res = predictor.predict_scene_coordinate(cube, row=1, col=2, top_k=2)
        assert coord_res["coordinate"] == {"row": 1, "col": 2}
        with pytest.raises(ValueError, match="out of bounds"):
            predictor.predict_scene_coordinate(cube, row=5, col=0)

        # PyTorch 1D-CNN fallback model parity
        cnn_pred = TerraSpectraPredictor(selected_model_path=sel_path, base_dir=tmpdir, use_fallback=True)
        res_cnn = cnn_pred.predict_pixel(sample, top_k=3)
        with torch.no_grad():
            z = torch.from_numpy(prep_1d.transform(sample.reshape(1, -1)))
            probs_cnn = torch.softmax(cnn(z), dim=1).numpy()[0]
        assert res_cnn["confidence"] == pytest.approx(float(np.max(probs_cnn)), abs=1e-5)

        meta = predictor.get_metadata()
        assert meta["spectral_channels"] == 200
        assert meta["model_key"] == "rf_synth"


def test_predictor_real_indian_pines_test_parcel_parity():
    sel_path = os.path.join(BASE_DIR, "models", "selected_model.json")
    raw_mat = os.path.join(BASE_DIR, "data", "raw", "Indian_pines_corrected.mat")
    splits_npz = os.path.join(BASE_DIR, "models", "preprocessing", "disjoint_parcel_splits.npz")
    best_joblib = os.path.join(BASE_DIR, "models", "baselines", "random_forest_unweighted.joblib")

    if not (os.path.exists(sel_path) and os.path.exists(raw_mat) and os.path.exists(best_joblib)):
        pytest.skip("Real raw dataset or gitignored local model artifacts not present.")

    predictor = TerraSpectraPredictor.from_project_root(BASE_DIR)
    cube_refl, gt, _ = load_indian_pines(
        os.path.join(BASE_DIR, "data", "raw"),
        proc_dir=os.path.join(BASE_DIR, "data", "processed"),
    )
    z = np.load(splits_npz)
    test_mask = z["test_mask"].astype(bool)
    test_coords = np.argwhere(test_mask)[:20]
    X_test_sample = cube_refl[test_coords[:, 0], test_coords[:, 1], :]

    # Compare TerraSpectraPredictor against raw saved baseline bundle
    clf, feat_pipe, _ = load_baseline_bundle(
        os.path.join(BASE_DIR, "models", "baselines"),
        model_key=predictor.model_key,
    )
    raw_probs = clf.predict_proba(feat_pipe.transform(X_test_sample))
    raw_preds = [int(clf.classes_[int(np.argmax(row))]) for row in raw_probs]

    batch_out = predictor.predict_batch(X_test_sample, top_k=5)
    assert batch_out["total_samples"] == 20
    pred_ids = [item["predicted_class_id"] for item in batch_out["predictions"]]
    assert pred_ids == raw_preds

    # Single-pixel and scene-coordinate parity check on held-out test pixel
    r0, c0 = int(test_coords[0, 0]), int(test_coords[0, 1])
    coord_out = predictor.predict_scene_coordinate(cube_refl, row=r0, col=c0, top_k=5)
    assert coord_out["predicted_class_id"] == raw_preds[0]
    assert coord_out["confidence"] == pytest.approx(float(np.max(raw_probs[0])), abs=1e-5)

    # Verify PyTorch CNN loading parity via TerraSpectraPredictor too
    cnn_pt = os.path.join(BASE_DIR, "models", "cnn", "spectral_1dcnn_balanced.pt")
    if os.path.exists(cnn_pt):
        cnn_predictor = TerraSpectraPredictor.from_project_root(
            BASE_DIR, model_key="spectral_1dcnn_balanced"
        )
        m_cnn, p_cnn, _, _ = load_cnn_bundle(
            os.path.join(BASE_DIR, "models", "cnn"), model_key="spectral_1dcnn_balanced"
        )
        with torch.no_grad():
            expected_p = torch.softmax(
                m_cnn(torch.from_numpy(p_cnn.transform(X_test_sample[:1]))), dim=1
            ).numpy()[0]
        cnn_out = cnn_predictor.predict_pixel(X_test_sample[0], top_k=3)
        assert cnn_out["predicted_class_id"] == int(np.argmax(expected_p)) + 1
        assert cnn_out["confidence"] == pytest.approx(float(np.max(expected_p)), abs=1e-5)
