"""Unit and artifact verification tests for the baseline ML module."""

import json
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from terraspectra.baselines import (
    build_baseline_classifiers,
    compute_classification_metrics,
    load_baseline_bundle,
    save_baseline_artifacts,
    train_and_evaluate_baselines,
)
from terraspectra.preprocessing import get_indian_pines_wavelengths

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_build_baseline_classifiers_config():
    models = build_baseline_classifiers(random_state=42, include_unweighted_rf=True)
    expected_keys = {
        "random_forest_balanced",
        "random_forest_unweighted",
        "extra_trees_balanced",
        "svm_rbf_balanced",
        "logistic_regression_balanced",
        "knn_distance",
    }
    assert set(models.keys()) == expected_keys
    assert models["random_forest_balanced"].class_weight == "balanced"
    assert models["random_forest_unweighted"].class_weight is None
    assert models["extra_trees_balanced"].class_weight == "balanced"
    assert models["svm_rbf_balanced"].probability is True
    assert models["svm_rbf_balanced"].class_weight == "balanced"
    assert models["logistic_regression_balanced"].class_weight == "balanced"


def test_compute_classification_metrics_exact_values():
    y_true = np.array([1, 1, 2, 2, 3, 3])
    y_pred = np.array([1, 2, 2, 2, 3, 3])
    names = {1: "ClassA", 2: "ClassB", 3: "ClassC"}
    metrics = compute_classification_metrics(y_true, y_pred, class_ids=[1, 2, 3], class_names=names)

    assert metrics["overall_accuracy_oa"] == pytest.approx(5 / 6, abs=1e-4)
    assert metrics["evaluated_classes_count"] == 3
    assert set(metrics["per_class_metrics"].keys()) == {"ClassA", "ClassB", "ClassC"}
    assert metrics["per_class_metrics"]["ClassA"]["recall"] == 0.5
    assert metrics["per_class_metrics"]["ClassC"]["f1_score"] == 1.0
    assert np.array(metrics["confusion_matrix"]).shape == (3, 3)


def test_train_save_and_load_baseline_bundle_roundtrip():
    rng = np.random.default_rng(123)
    wavelengths = get_indian_pines_wavelengths()

    # Create synthetic imbalanced 4-class spectral dataset (200 bands)
    counts = {1: 60, 2: 35, 3: 20, 4: 10}
    X_list, y_list = [], []
    for cid, n in counts.items():
        base_spec = rng.uniform(0.05, 0.45, size=(n, 200)).astype(np.float32)
        start_col = cid * 20
        base_spec[:, start_col:start_col + 10] += 0.25
        X_list.append(base_spec)
        y_list.append(np.full(n, cid, dtype=np.int64))

    X_all = np.vstack(X_list)
    y_all = np.concatenate(y_list)
    perm = rng.permutation(len(y_all))
    X_all, y_all = X_all[perm], y_all[perm]

    split_data = {
        "X_train": X_all[:75],
        "y_train": y_all[:75],
        "X_val": X_all[75:100],
        "y_val": y_all[75:100],
        "X_test": X_all[100:],
        "y_test": y_all[100:],
    }

    small_classifiers = {
        "random_forest_balanced": build_baseline_classifiers(42)["random_forest_balanced"],
        "logistic_regression_balanced": build_baseline_classifiers(42)["logistic_regression_balanced"],
    }

    out = train_and_evaluate_baselines(
        split_data=split_data,
        wavelengths=wavelengths,
        feature_mode="raw_plus_indices",
        classifiers=small_classifiers,
        class_ids=[1, 2, 3, 4],
        class_names={1: "C1", 2: "C2", 3: "C3", 4: "C4"},
        random_state=42,
    )
    assert out["best_val_model_key"] in small_classifiers

    with tempfile.TemporaryDirectory() as tmpdir:
        meta_path = save_baseline_artifacts(out, tmpdir, split_name="synthetic_3way", dataset_name="Synthetic")
        assert os.path.exists(meta_path)

        clf, pipe, meta = load_baseline_bundle(tmpdir)
        assert meta["best_val_model_key"] == out["best_val_model_key"]

        Z_test = pipe.transform(split_data["X_test"])
        preds_loaded = clf.predict(Z_test)
        preds_orig = out["fitted_models"][out["best_val_model_key"]].predict(
            out["feature_pipeline"].transform(split_data["X_test"])
        )
        assert np.array_equal(preds_loaded, preds_orig)

        probs = clf.predict_proba(Z_test)
        assert probs.shape[0] == len(split_data["X_test"])
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_baseline_artifacts_exist_and_valid():
    csv_path = os.path.join(BASE_DIR, "data", "processed", "baseline_ml_benchmark.csv")
    json_path = os.path.join(BASE_DIR, "data", "processed", "baseline_ml_benchmark.json")
    meta_path = os.path.join(BASE_DIR, "models", "baselines", "baselines_metadata.json")
    fig_path = os.path.join(BASE_DIR, "reports", "figures", "baseline_ml_benchmark.png")

    for p in (csv_path, json_path, meta_path, fig_path):
        assert os.path.exists(p), f"Missing baseline artifact: {p}"

    df = pd.read_csv(csv_path)
    assert set(df["split_regime"].unique()) == {"disjoint_parcel", "random_stratified"}
    assert len(df[df["split_regime"] == "disjoint_parcel"]) >= 5

    with open(json_path, "r", encoding="utf-8") as f:
        bench = json.load(f)
    assert len(bench["class_ids"]) == 16
    best_key = bench["best_disjoint_val_model_key"]
    assert best_key in bench["disjoint_parcel"]
    cm = np.array(bench["disjoint_parcel"][best_key]["test"]["confusion_matrix"])
    assert cm.shape == (16, 16)

    # Verify persisted .joblib bundle if present locally (gitignored in CI)
    pipe_path = os.path.join(BASE_DIR, "models", "baselines", "feature_pipeline.joblib")
    if os.path.exists(pipe_path):
        clf, pipe, meta = load_baseline_bundle(os.path.join(BASE_DIR, "models", "baselines"))
        dummy_spec = np.full((2, 200), 0.25, dtype=np.float32)
        Z = pipe.transform(dummy_spec)
        preds = clf.predict(Z)
        probs = clf.predict_proba(Z)
        assert preds.shape == (2,)
        assert probs.shape == (2, 16)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
