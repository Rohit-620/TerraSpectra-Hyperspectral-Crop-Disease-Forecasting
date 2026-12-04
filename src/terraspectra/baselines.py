"""Leakage-free baseline machine learning training, evaluation, and persistence."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import joblib
import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from terraspectra.data_audit import INDIAN_PINES_CLASSES
from terraspectra.features import SpectralFeaturePipeline

BASELINE_DISPLAY_NAMES: Dict[str, str] = {
    "random_forest_balanced": "Random Forest (Balanced)",
    "random_forest_unweighted": "Random Forest (Unweighted)",
    "extra_trees_balanced": "Extra Trees (Balanced)",
    "svm_rbf_balanced": "SVM-RBF (Balanced)",
    "logistic_regression_balanced": "Logistic Regression (Balanced)",
    "knn_distance": "KNN (k=5, Distance)",
}


def build_baseline_classifiers(
    random_state: int = 42,
    include_unweighted_rf: bool = True,
) -> Dict[str, BaseEstimator]:
    """Build baseline scikit-learn classifiers with class-imbalance handling."""
    models: Dict[str, BaseEstimator] = {
        "random_forest_balanced": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        ),
        "extra_trees_balanced": ExtraTreesClassifier(
            n_estimators=200,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        ),
        "svm_rbf_balanced": SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=random_state,
        ),
        "logistic_regression_balanced": LogisticRegression(
            C=1.0,
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "knn_distance": KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
            n_jobs=-1,
        ),
    }
    if include_unweighted_rf:
        models["random_forest_unweighted"] = RandomForestClassifier(
            n_estimators=200,
            class_weight=None,
            n_jobs=-1,
            random_state=random_state,
        )
    return models


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_ids: Sequence[int],
    class_names: Optional[Mapping[int, str]] = None,
) -> Dict[str, Any]:
    """Compute OA, AA, Kappa, Macro/Weighted-F1, per-class metrics, and confusion matrix."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    labels = [int(c) for c in class_ids]
    name_map = class_names if class_names is not None else INDIAN_PINES_CLASSES

    oa = float(accuracy_score(y_t, y_p))
    aa = float(recall_score(y_t, y_p, labels=labels, average="macro", zero_division=0))
    kappa = float(cohen_kappa_score(y_t, y_p, labels=labels))
    macro_f1 = float(f1_score(y_t, y_p, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_t, y_p, labels=labels, average="weighted", zero_division=0))

    target_names = [name_map.get(cid, f"Class_{cid}") for cid in labels]
    report = classification_report(
        y_t,
        y_p,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    per_class: Dict[str, Dict[str, float | int]] = {}
    for cid, cname in zip(labels, target_names):
        entry = report.get(cname, {})
        per_class[cname] = {
            "class_id": cid,
            "precision": round(float(entry.get("precision", 0.0)), 4),
            "recall": round(float(entry.get("recall", 0.0)), 4),
            "f1_score": round(float(entry.get("f1-score", 0.0)), 4),
            "support": int(entry.get("support", 0)),
        }

    cm = confusion_matrix(y_t, y_p, labels=labels)
    return {
        "overall_accuracy_oa": round(oa, 4),
        "average_accuracy_aa": round(aa, 4),
        "cohens_kappa": round(kappa, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "evaluated_classes_count": int(len(np.unique(y_t))),
        "per_class_metrics": per_class,
        "confusion_matrix": cm.tolist(),
    }


def _evaluate_split(
    clf: BaseEstimator,
    X_feat: np.ndarray,
    y_true: np.ndarray,
    class_ids: Sequence[int],
    class_names: Optional[Mapping[int, str]],
) -> Dict[str, Any]:
    """Run prediction on one split, measure latency, and compute metrics."""
    t0 = time.perf_counter()
    preds = clf.predict(X_feat)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    metrics = compute_classification_metrics(y_true, preds, class_ids, class_names)
    metrics["inference_ms_per_sample"] = round(elapsed_ms / max(len(y_true), 1), 4)
    return metrics


def train_and_evaluate_baselines(
    split_data: Mapping[str, np.ndarray],
    wavelengths: np.ndarray,
    feature_mode: str = "raw_plus_indices",
    classifiers: Optional[Mapping[str, BaseEstimator]] = None,
    class_ids: Optional[Sequence[int]] = None,
    class_names: Optional[Mapping[int, str]] = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Fit a SpectralFeaturePipeline strictly on X_train/y_train, train each baseline
    classifier on the transformed training features, and evaluate on train/val/test.
    """
    X_train = np.asarray(split_data["X_train"], dtype=np.float32)
    y_train = np.asarray(split_data["y_train"], dtype=np.int64)
    X_val = np.asarray(split_data["X_val"], dtype=np.float32)
    y_val = np.asarray(split_data["y_val"], dtype=np.int64)
    X_test = np.asarray(split_data["X_test"], dtype=np.float32)
    y_test = np.asarray(split_data["y_test"], dtype=np.int64)

    resolved_class_ids = (
        [int(c) for c in class_ids]
        if class_ids is not None
        else sorted(int(c) for c in np.unique(np.concatenate([y_train, y_val, y_test])))
    )
    resolved_names = class_names if class_names is not None else INDIAN_PINES_CLASSES

    feature_pipeline = SpectralFeaturePipeline(
        mode=feature_mode,
        wavelengths=wavelengths,
        random_state=random_state,
    )
    t_pipe0 = time.perf_counter()
    X_tr_feat = feature_pipeline.fit_transform(X_train, y_train)
    pipe_fit_sec = time.perf_counter() - t_pipe0
    X_va_feat = feature_pipeline.transform(X_val)
    X_te_feat = feature_pipeline.transform(X_test)

    clf_map = classifiers if classifiers is not None else build_baseline_classifiers(random_state=random_state)
    fitted_models: Dict[str, BaseEstimator] = {}
    results: Dict[str, Dict[str, Any]] = {}

    for model_key, template_clf in clf_map.items():
        clf = clone(template_clf)
        t_fit0 = time.perf_counter()
        clf.fit(X_tr_feat, y_train)
        fit_sec = time.perf_counter() - t_fit0

        fitted_models[model_key] = clf
        results[model_key] = {
            "model_key": model_key,
            "display_name": BASELINE_DISPLAY_NAMES.get(model_key, model_key),
            "estimator_class": clf.__class__.__name__,
            "params": {
                k: v
                for k, v in clf.get_params().items()
                if isinstance(v, (int, float, str, bool)) or v is None
            },
            "fit_time_seconds": round(fit_sec, 4),
            "train": _evaluate_split(clf, X_tr_feat, y_train, resolved_class_ids, resolved_names),
            "val": _evaluate_split(clf, X_va_feat, y_val, resolved_class_ids, resolved_names),
            "test": _evaluate_split(clf, X_te_feat, y_test, resolved_class_ids, resolved_names),
        }

    best_val_key = max(
        results.keys(),
        key=lambda k: (results[k]["val"]["macro_f1"], results[k]["val"]["overall_accuracy_oa"]),
    )

    return {
        "feature_mode": feature_mode,
        "feature_fit_seconds": round(pipe_fit_sec, 4),
        "feature_pipeline": feature_pipeline,
        "feature_pipeline_config": feature_pipeline.to_config_dict(),
        "class_ids": resolved_class_ids,
        "class_names": {str(cid): resolved_names.get(cid, f"Class_{cid}") for cid in resolved_class_ids},
        "fitted_models": fitted_models,
        "results": results,
        "best_val_model_key": best_val_key,
    }


def save_baseline_artifacts(
    run_output: Mapping[str, Any],
    output_dir: str,
    split_name: str = "disjoint_parcel_3way",
    dataset_name: str = "Indian Pines Corrected (145x145x200)",
) -> str:
    """Persist fitted feature pipeline, trained baseline models (.joblib), and metadata JSON."""
    os.makedirs(output_dir, exist_ok=True)

    pipeline_filename = "feature_pipeline.joblib"
    pipeline_path = os.path.join(output_dir, pipeline_filename)
    run_output["feature_pipeline"].save(pipeline_path)

    model_entries: Dict[str, Dict[str, Any]] = {}
    for model_key, clf in run_output["fitted_models"].items():
        model_filename = f"{model_key}.joblib"
        model_path = os.path.join(output_dir, model_filename)
        joblib.dump(clf, model_path)

        res = run_output["results"][model_key]
        model_entries[model_key] = {
            "display_name": res["display_name"],
            "estimator_class": res["estimator_class"],
            "artifact_filename": model_filename,
            "params": res["params"],
            "fit_time_seconds": res["fit_time_seconds"],
            "val_metrics": {
                k: res["val"][k]
                for k in (
                    "overall_accuracy_oa",
                    "average_accuracy_aa",
                    "cohens_kappa",
                    "macro_f1",
                    "weighted_f1",
                    "inference_ms_per_sample",
                )
            },
            "test_metrics": {
                k: res["test"][k]
                for k in (
                    "overall_accuracy_oa",
                    "average_accuracy_aa",
                    "cohens_kappa",
                    "macro_f1",
                    "weighted_f1",
                    "inference_ms_per_sample",
                )
            },
        }

    metadata = {
        "dataset": dataset_name,
        "split_name": split_name,
        "feature_pipeline_filename": pipeline_filename,
        "feature_pipeline_config": run_output["feature_pipeline_config"],
        "class_ids": run_output["class_ids"],
        "class_names": run_output["class_names"],
        "best_val_model_key": run_output["best_val_model_key"],
        "models": model_entries,
    }
    metadata_path = os.path.join(output_dir, "baselines_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return metadata_path


def load_baseline_bundle(
    output_dir: str,
    model_key: Optional[str] = None,
) -> Tuple[BaseEstimator, SpectralFeaturePipeline, Dict[str, Any]]:
    """Load persisted baseline classifier, fitted feature pipeline, and metadata JSON."""
    metadata_path = os.path.join(output_dir, "baselines_metadata.json")
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    resolved_key = model_key if model_key is not None else metadata["best_val_model_key"]
    if resolved_key not in metadata["models"]:
        raise KeyError(f"Model key '{resolved_key}' not found in {metadata_path}.")

    pipeline_path = os.path.join(output_dir, metadata["feature_pipeline_filename"])
    model_path = os.path.join(output_dir, metadata["models"][resolved_key]["artifact_filename"])

    feature_pipeline = SpectralFeaturePipeline.load(pipeline_path)
    clf = joblib.load(model_path)
    return clf, feature_pipeline, metadata
