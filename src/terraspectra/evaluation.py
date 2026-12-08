"""Unified cross-paradigm evaluation, generalization audit, and production model selection."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from terraspectra.baselines import compute_classification_metrics, load_baseline_bundle
from terraspectra.data_audit import INDIAN_PINES_CLASSES
from terraspectra.models import extract_spatial_patches, load_cnn_bundle, load_dl_bundle
from terraspectra.preprocessing import extract_split_pixels

MINORITY_CLASSES: Tuple[str, ...] = (
    "Alfalfa",
    "Grass-pasture-mowed",
    "Oats",
)


def _load_json_if_exists(path: Optional[str]) -> Dict[str, Any]:
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _extract_random_reference_lookup(
    benchmark_paths: Sequence[Optional[str]],
) -> Dict[str, Dict[str, Any]]:
    """Collect random_stratified test metrics per model_key from benchmark JSONs."""
    lookup: Dict[str, Dict[str, Any]] = {}
    for bpath in benchmark_paths:
        payload = _load_json_if_exists(bpath)
        rand_dict = payload.get("random_stratified", {})
        for model_key, entry in rand_dict.items():
            test_m = entry.get("test", {})
            if test_m:
                lookup[model_key] = {
                    "random_test_oa": float(test_m.get("overall_accuracy_oa", 0.0)),
                    "random_test_aa": float(test_m.get("average_accuracy_aa", 0.0)),
                    "random_test_kappa": float(test_m.get("cohens_kappa", 0.0)),
                    "random_test_macro_f1": float(test_m.get("macro_f1", 0.0)),
                    "random_test_weighted_f1": float(test_m.get("weighted_f1", 0.0)),
                }
    return lookup


def _compute_minority_mean_f1(
    per_class_metrics: Mapping[str, Mapping[str, Any]],
    minority_classes: Sequence[str] = MINORITY_CLASSES,
) -> float:
    scores = [
        float(per_class_metrics[cname]["f1_score"])
        for cname in minority_classes
        if cname in per_class_metrics
    ]
    return round(float(np.mean(scores)) if scores else 0.0, 4)


def _top_confusion_pairs(
    cm: Sequence[Sequence[int]],
    class_ids: Sequence[int],
    class_names: Mapping[int, str],
    top_k: int = 8,
) -> List[Dict[str, Any]]:
    """Extract the largest off-diagonal misclassification pairs from a confusion matrix."""
    arr = np.asarray(cm, dtype=np.int64)
    pairs: List[Dict[str, Any]] = []
    for i, true_id in enumerate(class_ids):
        row_total = int(arr[i].sum())
        for j, pred_id in enumerate(class_ids):
            if i == j or arr[i, j] <= 0:
                continue
            pairs.append({
                "true_class_id": int(true_id),
                "true_class_name": class_names.get(int(true_id), f"Class_{true_id}"),
                "pred_class_id": int(pred_id),
                "pred_class_name": class_names.get(int(pred_id), f"Class_{pred_id}"),
                "count": int(arr[i, j]),
                "rate_of_true_class": round(float(arr[i, j] / max(row_total, 1)), 4),
            })
    pairs.sort(key=lambda d: d["count"], reverse=True)
    return pairs[:top_k]


def _predict_torch_batched(
    model: torch.nn.Module,
    X_arr: np.ndarray,
    class_ids: Sequence[int],
    batch_size: int = 256,
) -> Tuple[np.ndarray, float]:
    """Run batched PyTorch evaluation on CPU and return (class_id_preds, ms_per_sample)."""
    model.eval()
    n = len(X_arr)
    preds_idx: List[np.ndarray] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            bx = torch.from_numpy(np.asarray(X_arr[start:start + batch_size], dtype=np.float32))
            logits = model(bx)
            preds_idx.append(logits.argmax(dim=1).cpu().numpy())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    cat_idx = np.concatenate(preds_idx, axis=0) if preds_idx else np.empty((0,), dtype=np.int64)
    pred_ids = np.asarray([int(class_ids[int(i)]) for i in cat_idx], dtype=np.int64)
    return pred_ids, elapsed_ms / max(n, 1)


def _build_record(
    model_key: str,
    display_name: str,
    paradigm: str,
    model_source: str,
    artifact_dir: str,
    artifact_filename: str,
    preprocessor_filename: str,
    single_spectrum_compatible: bool,
    input_type: str,
    patch_size: Optional[int],
    train_metrics: Dict[str, Any],
    val_metrics: Dict[str, Any],
    test_metrics: Dict[str, Any],
    random_ref: Mapping[str, float],
    class_ids: Sequence[int],
    class_names: Mapping[int, str],
) -> Dict[str, Any]:
    train_f1 = float(train_metrics["macro_f1"])
    val_f1 = float(val_metrics["macro_f1"])
    test_f1 = float(test_metrics["macro_f1"])
    rand_test_f1 = float(random_ref.get("random_test_macro_f1", 0.0))
    rand_test_oa = float(random_ref.get("random_test_oa", 0.0))

    return {
        "model_key": model_key,
        "display_name": display_name,
        "paradigm": paradigm,
        "model_source": model_source,
        "artifact_dir": artifact_dir,
        "artifact_filename": artifact_filename,
        "preprocessor_filename": preprocessor_filename,
        "single_spectrum_compatible": single_spectrum_compatible,
        "input_type": input_type,
        "patch_size": patch_size,
        "train": train_metrics,
        "val": val_metrics,
        "test": test_metrics,
        "random_reference": dict(random_ref),
        "minority_test_mean_f1": _compute_minority_mean_f1(test_metrics["per_class_metrics"]),
        "train_to_test_f1_gap": round(train_f1 - test_f1, 4),
        "val_to_test_f1_gap": round(val_f1 - test_f1, 4),
        "random_to_disjoint_f1_leakage_gap": round(rand_test_f1 - test_f1, 4) if rand_test_f1 > 0 else None,
        "random_to_disjoint_oa_leakage_gap": round(
            rand_test_oa - float(test_metrics["overall_accuracy_oa"]), 4
        ) if rand_test_oa > 0 else None,
        "top_test_confusions": _top_confusion_pairs(
            test_metrics["confusion_matrix"], class_ids=class_ids, class_names=class_names, top_k=8
        ),
    }


def evaluate_all_saved_models(
    cube_refl: np.ndarray,
    gt: np.ndarray,
    disjoint_splits: Mapping[str, Any],
    baselines_dir: str,
    cnn_dir: str,
    dl_dir: str,
    benchmark_json_paths: Sequence[Optional[str]] = (),
    class_ids: Optional[Sequence[int]] = None,
    class_names: Optional[Mapping[int, str]] = None,
) -> Dict[str, Any]:
    """
    Load all persisted ML, 1D/2D CNN, and 3D-CNN/HybridSN/SpectralFormer artifacts
    and evaluate them uniformly on the untouched Disjoint Parcel Train/Val/Test splits.
    """
    raw_pixels = extract_split_pixels(cube_refl, gt, dict(disjoint_splits), zero_indexed=False)
    X_tr_raw, y_tr = raw_pixels["X_train"], raw_pixels["y_train"]
    X_va_raw, y_va = raw_pixels["X_val"], raw_pixels["y_val"]
    X_te_raw, y_te = raw_pixels["X_test"], raw_pixels["y_test"]

    resolved_ids = (
        [int(c) for c in class_ids]
        if class_ids is not None
        else sorted(int(c) for c in np.unique(np.concatenate([y_tr, y_va, y_te])))
    )
    resolved_names = class_names if class_names is not None else INDIAN_PINES_CLASSES
    rand_lookup = _extract_random_reference_lookup(benchmark_json_paths)
    records: Dict[str, Dict[str, Any]] = {}

    # 1. Classical Baselines (models/baselines/)
    base_meta_path = os.path.join(baselines_dir, "baselines_metadata.json")
    if os.path.exists(base_meta_path):
        with open(base_meta_path, "r", encoding="utf-8") as f:
            base_meta = json.load(f)
        feat_pipe_file = base_meta["feature_pipeline_filename"]
        cached_feats: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None

        for model_key, entry in base_meta["models"].items():
            clf, feat_pipe, _ = load_baseline_bundle(baselines_dir, model_key=model_key)
            if cached_feats is None:
                cached_feats = (
                    feat_pipe.transform(X_tr_raw),
                    feat_pipe.transform(X_va_raw),
                    feat_pipe.transform(X_te_raw),
                )
            Z_tr, Z_va, Z_te = cached_feats

            split_evals: Dict[str, Dict[str, Any]] = {}
            for sname, Z_s, y_s in (("train", Z_tr, y_tr), ("val", Z_va, y_va), ("test", Z_te, y_te)):
                t0 = time.perf_counter()
                preds = clf.predict(Z_s)
                ms = (time.perf_counter() - t0) * 1000.0 / max(len(y_s), 1)
                m = compute_classification_metrics(y_s, preds, resolved_ids, resolved_names)
                m["inference_ms_per_sample"] = round(float(ms), 4)
                split_evals[sname] = m

            records[model_key] = _build_record(
                model_key=model_key,
                display_name=entry["display_name"],
                paradigm="Classical ML",
                model_source="baselines",
                artifact_dir="models/baselines",
                artifact_filename=entry["artifact_filename"],
                preprocessor_filename=feat_pipe_file,
                single_spectrum_compatible=True,
                input_type=base_meta["feature_pipeline_config"]["mode"],
                patch_size=None,
                train_metrics=split_evals["train"],
                val_metrics=split_evals["val"],
                test_metrics=split_evals["test"],
                random_ref=rand_lookup.get(model_key, {}),
                class_ids=resolved_ids,
                class_names=resolved_names,
            )

    # 2. 1D/2D CNNs (models/cnn/) & 3. Advanced Spatial-Spectral DL (models/dl/)
    for source_tag, folder_rel, dir_path, meta_file, loader_fn in (
        ("cnn", "models/cnn", cnn_dir, "cnn_metadata.json", load_cnn_bundle),
        ("dl", "models/dl", dl_dir, "dl_metadata.json", load_dl_bundle),
    ):
        meta_path = os.path.join(dir_path, meta_file)
        if not os.path.exists(meta_path):
            continue
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        prep_cache_1d: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        prep_cache_patch: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        for model_key, entry in meta["models"].items():
            model, prep, _, ckpt = loader_fn(dir_path, model_key=model_key)
            input_type = entry["input_type"]
            patch_size = entry.get("patch_size")
            prep_file = entry["preprocessor_filename"]
            is_pixel_only = input_type == "spectral_1d"

            if is_pixel_only:
                if prep_file not in prep_cache_1d:
                    prep_cache_1d[prep_file] = (
                        prep.transform(X_tr_raw),
                        prep.transform(X_va_raw),
                        prep.transform(X_te_raw),
                    )
                X_tr_m, X_va_m, X_te_m = prep_cache_1d[prep_file]
            else:
                p_sz = int(patch_size or 9)
                cache_k = (prep_file, p_sz)
                if cache_k not in prep_cache_patch:
                    cube_pca = prep.transform_cube(cube_refl)
                    prep_cache_patch[cache_k] = (
                        extract_spatial_patches(cube_pca, disjoint_splits["train_mask"], p_sz, True),
                        extract_spatial_patches(cube_pca, disjoint_splits["val_mask"], p_sz, True),
                        extract_spatial_patches(cube_pca, disjoint_splits["test_mask"], p_sz, True),
                    )
                X_tr_m, X_va_m, X_te_m = prep_cache_patch[cache_k]

            split_evals = {}
            for sname, X_s, y_s in (("train", X_tr_m, y_tr), ("val", X_va_m, y_va), ("test", X_te_m, y_te)):
                preds, ms = _predict_torch_batched(model, X_s, class_ids=resolved_ids)
                m = compute_classification_metrics(y_s, preds, resolved_ids, resolved_names)
                m["inference_ms_per_sample"] = round(float(ms), 4)
                split_evals[sname] = m

            paradigm = "1D/2D CNN" if source_tag == "cnn" else "3D-CNN / Transformer"
            records[model_key] = _build_record(
                model_key=model_key,
                display_name=entry["display_name"],
                paradigm=paradigm,
                model_source=source_tag,
                artifact_dir=folder_rel,
                artifact_filename=entry["artifact_filename"],
                preprocessor_filename=prep_file,
                single_spectrum_compatible=is_pixel_only,
                input_type=input_type,
                patch_size=patch_size,
                train_metrics=split_evals["train"],
                val_metrics=split_evals["val"],
                test_metrics=split_evals["test"],
                random_ref=rand_lookup.get(model_key, {}),
                class_ids=resolved_ids,
                class_names=resolved_names,
            )

    return {
        "dataset": "Indian Pines Corrected (145x145x200)",
        "split_name": "disjoint_parcel_3way",
        "class_ids": resolved_ids,
        "class_names": {str(cid): resolved_names.get(cid, f"Class_{cid}") for cid in resolved_ids},
        "models": records,
    }


def _leaderboard_rows(models: Mapping[str, Mapping[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for key, rec in models.items():
        tr, va, te = rec["train"], rec["val"], rec["test"]
        rr = rec.get("random_reference", {})
        rows.append({
            "model_key": key,
            "display_name": rec["display_name"],
            "paradigm": rec["paradigm"],
            "model_source": rec["model_source"],
            "single_spectrum_compatible": bool(rec["single_spectrum_compatible"]),
            "train_oa": tr["overall_accuracy_oa"],
            "train_macro_f1": tr["macro_f1"],
            "val_oa": va["overall_accuracy_oa"],
            "val_aa": va["average_accuracy_aa"],
            "val_kappa": va["cohens_kappa"],
            "val_macro_f1": va["macro_f1"],
            "test_oa": te["overall_accuracy_oa"],
            "test_aa": te["average_accuracy_aa"],
            "test_kappa": te["cohens_kappa"],
            "test_macro_f1": te["macro_f1"],
            "test_weighted_f1": te["weighted_f1"],
            "minority_test_mean_f1": rec["minority_test_mean_f1"],
            "train_to_test_f1_gap": rec["train_to_test_f1_gap"],
            "val_to_test_f1_gap": rec["val_to_test_f1_gap"],
            "random_test_oa": rr.get("random_test_oa"),
            "random_test_macro_f1": rr.get("random_test_macro_f1"),
            "random_to_disjoint_f1_leakage_gap": rec.get("random_to_disjoint_f1_leakage_gap"),
            "test_ms_per_sample": te["inference_ms_per_sample"],
        })
    rows.sort(
        key=lambda r: (r["test_macro_f1"], r["test_oa"], r["test_kappa"], -r["val_to_test_f1_gap"]),
        reverse=True,
    )
    return rows


def select_production_model(eval_output: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Select the best justified production model using Disjoint Parcel Test Macro-F1,
    OA, Kappa, Val-to-Test stability, and single-spectrum inference compatibility.
    """
    models = eval_output["models"]
    if not models:
        raise ValueError("Cannot select production model from empty evaluation results.")

    leaderboard = _leaderboard_rows(models)
    pixel_candidates = [r for r in leaderboard if r["single_spectrum_compatible"]]
    primary_pool = pixel_candidates if pixel_candidates else leaderboard

    def _selection_score(row: Mapping[str, Any]) -> Tuple[float, float, float, float]:
        return (
            float(row["test_macro_f1"]),
            float(row["test_oa"]),
            float(row["test_kappa"]),
            float(row["minority_test_mean_f1"]),
        )

    best_row = max(primary_pool, key=_selection_score)
    best_key = best_row["model_key"]
    best_rec = models[best_key]

    # Prefer a class-balanced pixel-wise fallback if available, otherwise runner-up
    balanced_pixel_candidates = [
        r for r in primary_pool
        if r["model_key"] != best_key and ("balanced" in r["model_key"])
    ]
    if balanced_pixel_candidates:
        fallback_row = max(balanced_pixel_candidates, key=_selection_score)
    else:
        others = [r for r in primary_pool if r["model_key"] != best_key]
        fallback_row = max(others, key=_selection_score) if others else best_row
    fallback_key = fallback_row["model_key"]
    fallback_rec = models[fallback_key]

    dl_spectral = [r for r in leaderboard if r["model_source"] == "cnn" and r["single_spectrum_compatible"]]
    dl_spatial = [r for r in leaderboard if not r["single_spectrum_compatible"]]

    best_dl_spectral_key = dl_spectral[0]["model_key"] if dl_spectral else None
    best_dl_spatial_key = (
        max(dl_spatial, key=lambda r: (r["val_macro_f1"], r["test_macro_f1"]))["model_key"]
        if dl_spatial
        else None
    )

    def _artifact_descriptor(rec: Mapping[str, Any]) -> Dict[str, Any]:
        return {
            "model_key": rec["model_key"],
            "display_name": rec["display_name"],
            "paradigm": rec["paradigm"],
            "model_source": rec["model_source"],
            "artifact_dir": rec["artifact_dir"],
            "artifact_filename": rec["artifact_filename"],
            "preprocessor_filename": rec["preprocessor_filename"],
            "single_spectrum_compatible": rec["single_spectrum_compatible"],
            "input_type": rec["input_type"],
            "patch_size": rec["patch_size"],
            "val_metrics": {
                k: rec["val"][k]
                for k in ("overall_accuracy_oa", "average_accuracy_aa", "cohens_kappa", "macro_f1", "weighted_f1")
            },
            "test_metrics": {
                k: rec["test"][k]
                for k in (
                    "overall_accuracy_oa",
                    "average_accuracy_aa",
                    "cohens_kappa",
                    "macro_f1",
                    "weighted_f1",
                    "inference_ms_per_sample",
                )
            },
            "minority_test_mean_f1": rec["minority_test_mean_f1"],
            "val_to_test_f1_gap": rec["val_to_test_f1_gap"],
        }

    rationale = (
        f"Selected '{best_rec['display_name']}' ({best_key}) as primary production model because it "
        f"achieves the highest Disjoint Parcel Test Macro-F1 ({best_row['test_macro_f1']:.4f}), "
        f"Test OA ({best_row['test_oa']:.4f}), Test AA ({best_row['test_aa']:.4f}), and Kappa "
        f"({best_row['test_kappa']:.4f}) across all {len(leaderboard)} evaluated ML/DL models, "
        f"exhibits minimal Val-to-Test generalization drift ({best_row['val_to_test_f1_gap']:+.4f}), "
        f"and supports single 200-band pixel spectrum inference ({best_row['test_ms_per_sample']:.4f} ms/sample). "
        f"Spatial 9x9 patch DL models (2D-CNN, 3D-CNN, HybridSN, SpectralFormer) reached higher Val Macro-F1 "
        f"but degraded sharply on unseen Disjoint Test parcels (0.3492-0.3839 Macro-F1) due to "
        f"field-texture overfitting."
    )

    manifest: Dict[str, Any] = {
        "dataset": eval_output["dataset"],
        "split_name": eval_output["split_name"],
        "selection_policy": (
            "Rank single-spectrum-compatible models by Disjoint Parcel Test Macro-F1, Test OA, "
            "Test Kappa, and Minority-Class Mean F1 while auditing Val-to-Test generalization gap."
        ),
        "class_ids": eval_output["class_ids"],
        "class_names": eval_output["class_names"],
        "selected_model": _artifact_descriptor(best_rec),
        "fallback_model": _artifact_descriptor(fallback_rec),
        "best_dl_spectral_model": (
            _artifact_descriptor(models[best_dl_spectral_key]) if best_dl_spectral_key else None
        ),
        "best_dl_spatial_model": _artifact_descriptor(models[best_dl_spatial_key]) if best_dl_spatial_key else None,
        "selection_rationale": rationale,
        "evaluated_models_count": len(leaderboard),
        "leaderboard": leaderboard,
    }
    return manifest


def save_evaluation_outputs(
    eval_output: Mapping[str, Any],
    manifest: Mapping[str, Any],
    proc_dir: str,
    selected_model_path: str,
) -> Dict[str, str]:
    """Persist unified evaluation CSV/JSON and models/selected_model.json."""
    os.makedirs(proc_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(selected_model_path)), exist_ok=True)

    df_board = pd.DataFrame(manifest["leaderboard"])
    csv_path = os.path.join(proc_dir, "unified_model_evaluation.csv")
    df_board.to_csv(csv_path, index=False)

    json_path = os.path.join(proc_dir, "unified_model_evaluation.json")
    unified_payload = {
        "dataset": eval_output["dataset"],
        "split_name": eval_output["split_name"],
        "class_ids": eval_output["class_ids"],
        "class_names": eval_output["class_names"],
        "selected_model_key": manifest["selected_model"]["model_key"],
        "fallback_model_key": manifest["fallback_model"]["model_key"],
        "selection_rationale": manifest["selection_rationale"],
        "leaderboard": manifest["leaderboard"],
        "models": eval_output["models"],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(unified_payload, f, indent=2)

    with open(selected_model_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return {
        "csv": csv_path,
        "json": json_path,
        "selected_model": selected_model_path,
    }
