"""Unit and artifact verification tests for unified evaluation and model selection."""

import json
import os
import tempfile

import numpy as np
import pandas as pd

from terraspectra.evaluation import (
    save_evaluation_outputs,
    select_production_model,
)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _dummy_split_metrics(oa: float, aa: float, kappa: float, macro_f1: float) -> dict:
    return {
        "overall_accuracy_oa": oa,
        "average_accuracy_aa": aa,
        "cohens_kappa": kappa,
        "macro_f1": macro_f1,
        "weighted_f1": oa,
        "evaluated_classes_count": 3,
        "inference_ms_per_sample": 0.12,
        "per_class_metrics": {
            "Alfalfa": {"class_id": 1, "precision": macro_f1, "recall": aa, "f1_score": macro_f1, "support": 9},
            "Grass-pasture-mowed": {
                "class_id": 7,
                "precision": macro_f1,
                "recall": aa,
                "f1_score": macro_f1,
                "support": 6,
            },
            "Oats": {"class_id": 9, "precision": macro_f1, "recall": aa, "f1_score": macro_f1, "support": 4},
        },
        "confusion_matrix": [[5, 2, 2], [1, 4, 1], [0, 1, 3]],
    }


def _dummy_record(
    key: str,
    name: str,
    paradigm: str,
    source: str,
    pixel_compat: bool,
    val_f1: float,
    test_oa: float,
    test_f1: float,
) -> dict:
    return {
        "model_key": key,
        "display_name": name,
        "paradigm": paradigm,
        "model_source": source,
        "artifact_dir": f"models/{source}",
        "artifact_filename": f"{key}.joblib",
        "preprocessor_filename": "prep.joblib",
        "single_spectrum_compatible": pixel_compat,
        "input_type": "raw_plus_indices" if pixel_compat else "spatial_patch_2d",
        "patch_size": None if pixel_compat else 9,
        "train": _dummy_split_metrics(0.95, 0.95, 0.94, 0.95),
        "val": _dummy_split_metrics(val_f1, val_f1, val_f1 - 0.05, val_f1),
        "test": _dummy_split_metrics(test_oa, test_f1, test_oa - 0.06, test_f1),
        "random_reference": {"random_test_oa": 0.92, "random_test_macro_f1": 0.91},
        "minority_test_mean_f1": test_f1,
        "train_to_test_f1_gap": round(0.95 - test_f1, 4),
        "val_to_test_f1_gap": round(val_f1 - test_f1, 4),
        "random_to_disjoint_f1_leakage_gap": round(0.91 - test_f1, 4),
        "random_to_disjoint_oa_leakage_gap": round(0.92 - test_oa, 4),
        "top_test_confusions": [],
    }


def test_select_production_model_and_save_roundtrip():
    eval_output = {
        "dataset": "Synthetic",
        "split_name": "disjoint_parcel_3way",
        "class_ids": [1, 7, 9],
        "class_names": {"1": "Alfalfa", "7": "Grass-pasture-mowed", "9": "Oats"},
        "models": {
            "rf_unweighted": _dummy_record(
                "rf_unweighted", "RF Unweighted", "Classical ML", "baselines", True, 0.50, 0.42, 0.51
            ),
            "et_balanced": _dummy_record(
                "et_balanced", "ET Balanced", "Classical ML", "baselines", True, 0.54, 0.40, 0.49
            ),
            "spectral_1dcnn_balanced": _dummy_record(
                "spectral_1dcnn_balanced", "1D-CNN Balanced", "1D/2D CNN", "cnn", True, 0.45, 0.35, 0.40
            ),
            "hybridsn_balanced": _dummy_record(
                "hybridsn_balanced", "HybridSN", "3D-CNN / Transformer", "dl", False, 0.65, 0.25, 0.38
            ),
        },
    }

    manifest = select_production_model(eval_output)
    assert manifest["selected_model"]["model_key"] == "rf_unweighted"
    assert manifest["fallback_model"]["model_key"] == "et_balanced"
    assert manifest["best_dl_spectral_model"]["model_key"] == "spectral_1dcnn_balanced"
    assert manifest["best_dl_spatial_model"]["model_key"] == "hybridsn_balanced"
    assert manifest["evaluated_models_count"] == 4
    assert "rf_unweighted" in manifest["selection_rationale"]

    with tempfile.TemporaryDirectory() as tmpdir:
        paths = save_evaluation_outputs(
            eval_output=eval_output,
            manifest=manifest,
            proc_dir=tmpdir,
            selected_model_path=os.path.join(tmpdir, "selected_model.json"),
        )
        for p in paths.values():
            assert os.path.exists(p)
        df = pd.read_csv(paths["csv"])
        assert len(df) == 4
        with open(paths["selected_model"], "r", encoding="utf-8") as f:
            sel = json.load(f)
        assert sel["selected_model"]["model_key"] == "rf_unweighted"


def test_evaluation_artifacts_exist_and_valid():
    sel_path = os.path.join(BASE_DIR, "models", "selected_model.json")
    csv_path = os.path.join(BASE_DIR, "data", "processed", "unified_model_evaluation.csv")
    json_path = os.path.join(BASE_DIR, "data", "processed", "unified_model_evaluation.json")
    fig_audit = os.path.join(BASE_DIR, "reports", "figures", "unified_model_generalization_audit.png")
    fig_cm = os.path.join(BASE_DIR, "reports", "figures", "selected_model_confusion_matrix.png")

    for p in (sel_path, csv_path, json_path, fig_audit, fig_cm):
        assert os.path.exists(p), f"Missing evaluation artifact: {p}"

    df = pd.read_csv(csv_path)
    assert len(df) == 13
    assert set(df["paradigm"].unique()) == {"Classical ML", "1D/2D CNN", "3D-CNN / Transformer"}

    with open(sel_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["evaluated_models_count"] == 13
    assert len(manifest["class_ids"]) == 16
    assert manifest["selected_model"]["single_spectrum_compatible"] is True
    assert manifest["fallback_model"]["single_spectrum_compatible"] is True

    with open(json_path, "r", encoding="utf-8") as f:
        unified = json.load(f)
    sel_key = manifest["selected_model"]["model_key"]
    assert sel_key in unified["models"]
    cm = np.array(unified["models"][sel_key]["test"]["confusion_matrix"])
    assert cm.shape == (16, 16)
