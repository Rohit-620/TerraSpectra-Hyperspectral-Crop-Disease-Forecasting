"""Reusable, model-backed hyperspectral inference pipeline."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import joblib
import numpy as np
import torch

from terraspectra.data_audit import INDIAN_PINES_CLASSES
from terraspectra.features import BIOPHYSICAL_FEATURE_NAMES, SpectralFeaturePipeline, compute_biophysical_indices
from terraspectra.models import MODEL_REGISTRY, extract_single_patch
from terraspectra.preprocessing import SpectralPreprocessor, get_indian_pines_wavelengths, scale_reflectance

InputUnit = Literal["reflectance", "dn", "auto"]


def _resolve_artifact_path(base_dir: str, rel_or_abs: str) -> str:
    if os.path.isabs(rel_or_abs):
        return rel_or_abs
    return os.path.join(base_dir, rel_or_abs)


def _summarize_spectral_stress(indices: Mapping[str, float]) -> Dict[str, Any]:
    """
    Derive an interpretable canopy vigor & spectral stress indicator summary
    strictly from narrowband biophysical vegetation indices (auxiliary only).
    """
    ndvi = float(indices["NDVI"])
    ndre = float(indices["NDRE"])
    psri = float(indices["PSRI"])
    ndwi = float(indices["NDWI"])

    if ndvi < 0.20:
        vigor_band = "Low Canopy / Sparse Vegetation"
    elif ndre >= 0.30 and psri <= 0.05:
        vigor_band = "High Canopy Chlorophyll & Vigor"
    elif psri > 0.12 or ndre < 0.18:
        vigor_band = "Elevated Spectral Stress / Senescence Signal"
    else:
        vigor_band = "Moderate Canopy Vigor"

    water_status = "Low Canopy Water Signal" if ndwi < 0.0 else "Nominal Canopy Water Signal"
    return {
        "canopy_vigor_indicator": vigor_band,
        "canopy_water_indicator": water_status,
        "scientific_scope_note": (
            "Auxiliary narrowband biophysical spectral indicators only; single-date "
            "AVIRIS spectra do not establish confirmed pathogen or disease causality."
        ),
    }


class TerraSpectraPredictor:
    """
    Production inference engine loading ``models/selected_model.json``,
    the exact training-time preprocessing pipeline, and trained model weights.
    """

    def __init__(
        self,
        selected_model_path: str,
        base_dir: Optional[str] = None,
        model_key: Optional[str] = None,
        use_fallback: bool = False,
        proc_dir: Optional[str] = None,
        device: str = "cpu",
    ) -> None:
        if not os.path.exists(selected_model_path):
            raise FileNotFoundError(f"Selection manifest not found: {selected_model_path}")

        with open(selected_model_path, "r", encoding="utf-8") as f:
            self.manifest: Dict[str, Any] = json.load(f)

        self.selected_model_path = os.path.abspath(selected_model_path)
        if base_dir is not None:
            self.base_dir = os.path.abspath(base_dir)
        else:
            # Default: parent of models/ when manifest lives at <root>/models/selected_model.json
            manifest_dir = os.path.dirname(self.selected_model_path)
            self.base_dir = (
                os.path.dirname(manifest_dir)
                if os.path.basename(manifest_dir) == "models"
                else manifest_dir
            )

        resolved_proc_dir = proc_dir if proc_dir is not None else os.path.join(self.base_dir, "data", "processed")
        self.wavelengths: np.ndarray = get_indian_pines_wavelengths(
            proc_dir=resolved_proc_dir if os.path.isdir(resolved_proc_dir) else None
        )
        self.expected_bands: int = int(len(self.wavelengths))
        self.device = torch.device(device)

        self.class_ids: List[int] = [int(c) for c in self.manifest.get("class_ids", sorted(INDIAN_PINES_CLASSES))]
        raw_names = self.manifest.get("class_names", {})
        self.class_names: Dict[int, str] = {
            cid: str(raw_names.get(str(cid), INDIAN_PINES_CLASSES.get(cid, f"Class_{cid}")))
            for cid in self.class_ids
        }

        self.model_entry = self._resolve_model_entry(model_key=model_key, use_fallback=use_fallback)
        self.model_key: str = str(self.model_entry["model_key"])
        self.model_display_name: str = str(self.model_entry["display_name"])
        self.model_source: str = str(self.model_entry["model_source"])
        self.input_type: str = str(self.model_entry["input_type"])
        self.single_spectrum_compatible: bool = bool(self.model_entry.get("single_spectrum_compatible", True))
        self.patch_size: Optional[int] = (
            int(self.model_entry["patch_size"]) if self.model_entry.get("patch_size") is not None else None
        )

        artifact_dir = _resolve_artifact_path(self.base_dir, self.model_entry["artifact_dir"])
        self.model_path = os.path.join(artifact_dir, self.model_entry["artifact_filename"])
        self.preprocessor_path = os.path.join(artifact_dir, self.model_entry["preprocessor_filename"])

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model artifact not found: {self.model_path}")
        if not os.path.exists(self.preprocessor_path):
            raise FileNotFoundError(f"Preprocessor artifact not found: {self.preprocessor_path}")

        self.sklearn_model: Any = None
        self.feature_pipeline: Optional[SpectralFeaturePipeline] = None
        self.torch_model: Optional[torch.nn.Module] = None
        self.spectral_preprocessor: Optional[SpectralPreprocessor] = None
        self.torch_class_ids: List[int] = list(self.class_ids)

        if self.model_source == "baselines":
            self.feature_pipeline = SpectralFeaturePipeline.load(self.preprocessor_path)
            self.sklearn_model = joblib.load(self.model_path)
        else:
            checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
            arch_name = checkpoint["architecture"]
            if arch_name not in MODEL_REGISTRY:
                raise KeyError(f"Unsupported model architecture '{arch_name}'.")
            self.torch_model = MODEL_REGISTRY[arch_name](**checkpoint["model_kwargs"])
            self.torch_model.load_state_dict(checkpoint["state_dict"])
            self.torch_model.to(self.device)
            self.torch_model.eval()
            self.torch_class_ids = [int(c) for c in checkpoint.get("class_ids", self.class_ids)]
            self.spectral_preprocessor = SpectralPreprocessor.load(self.preprocessor_path)

    @classmethod
    def from_project_root(
        cls,
        project_root: str,
        model_key: Optional[str] = None,
        use_fallback: bool = False,
        device: str = "cpu",
    ) -> "TerraSpectraPredictor":
        """Convenience constructor pointing at ``<project_root>/models/selected_model.json``."""
        manifest_path = os.path.join(project_root, "models", "selected_model.json")
        return cls(
            selected_model_path=manifest_path,
            base_dir=project_root,
            model_key=model_key,
            use_fallback=use_fallback,
            proc_dir=os.path.join(project_root, "data", "processed"),
            device=device,
        )

    def _resolve_model_entry(
        self,
        model_key: Optional[str],
        use_fallback: bool,
    ) -> Dict[str, Any]:
        if use_fallback and model_key is None:
            fb = self.manifest.get("fallback_model")
            if not fb:
                raise KeyError("Fallback model is not configured in selected_model.json.")
            return dict(fb)

        if model_key is None:
            sel = self.manifest.get("selected_model")
            if not sel:
                raise KeyError("selected_model missing in selected_model.json.")
            return dict(sel)

        for slot in ("selected_model", "fallback_model", "best_dl_spectral_model", "best_dl_spatial_model"):
            entry = self.manifest.get(slot)
            if isinstance(entry, dict) and entry.get("model_key") == model_key:
                return dict(entry)

        # Fallback: check unified evaluation JSON or sibling metadata if user asked for any benchmarked key
        eval_json_path = os.path.join(self.base_dir, "data", "processed", "unified_model_evaluation.json")
        if os.path.exists(eval_json_path):
            with open(eval_json_path, "r", encoding="utf-8") as f:
                unified = json.load(f)
            if model_key in unified.get("models", {}):
                return dict(unified["models"][model_key])

        raise KeyError(f"Requested model_key '{model_key}' not found in manifest or unified evaluation.")

    def validate_and_prepare_spectra(
        self,
        spectra: Any,
        input_unit: InputUnit = "reflectance",
    ) -> Tuple[np.ndarray, str]:
        """
        Validate 1D ``(200,)`` or 2D ``(N, 200)`` spectral input and return
        ``(reflectance_2d_float32, resolved_unit)``.
        """
        if spectra is None:
            raise ValueError("Input spectra cannot be None.")

        try:
            arr = np.asarray(spectra, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Input spectra must be numeric: {exc}") from exc

        if arr.size == 0:
            raise ValueError("Input spectra payload cannot be empty.")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim != 2:
            raise ValueError(f"Expected 1D (B,) or 2D (N, B) spectra, got shape {arr.shape}.")

        if arr.shape[1] != self.expected_bands:
            raise ValueError(
                f"Expected {self.expected_bands} spectral bands, got {arr.shape[1]}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Input spectra contain NaN or Inf values.")

        min_val = float(np.min(arr))
        max_val = float(np.max(arr))

        if input_unit == "reflectance":
            if min_val < 0.0 or max_val > 1.0:
                raise ValueError(
                    f"Calibrated reflectance values must lie within [0.0, 1.0]; "
                    f"got range [{min_val:.4f}, {max_val:.4f}]."
                )
            return arr.astype(np.float32), "reflectance"

        if input_unit == "dn":
            if min_val < 0.0 or max_val > 10000.0:
                raise ValueError(
                    f"Raw DN values must lie within [0.0, 10000.0]; "
                    f"got range [{min_val:.4f}, {max_val:.4f}]."
                )
            return scale_reflectance(arr, dn_scale=10000.0, clip_range=(0.0, 1.0)), "dn_scaled"

        if input_unit == "auto":
            if 0.0 <= min_val and max_val <= 1.0:
                return arr.astype(np.float32), "reflectance"
            if 0.0 <= min_val and max_val <= 10000.0:
                return scale_reflectance(arr, dn_scale=10000.0, clip_range=(0.0, 1.0)), "dn_scaled"
            raise ValueError(
                f"Input values [{min_val:.4f}, {max_val:.4f}] lie outside valid "
                f"reflectance [0, 1] and DN [0, 10000] bounds."
            )

        raise ValueError(f"Unsupported input_unit '{input_unit}'. Choose 'reflectance', 'dn', or 'auto'.")

    def _predict_probabilities_pixelwise(self, refl_2d: np.ndarray) -> Tuple[np.ndarray, List[int]]:
        """Run model probability inference on validated (N, 200) reflectance spectra."""
        if not self.single_spectrum_compatible:
            raise ValueError(
                f"Model '{self.model_key}' ({self.input_type}) requires a {self.patch_size}x"
                f"{self.patch_size} spatial cube patch; use predict_scene_coordinate()."
            )

        if self.model_source == "baselines":
            assert self.feature_pipeline is not None and self.sklearn_model is not None
            features = self.feature_pipeline.transform(refl_2d)
            if hasattr(self.sklearn_model, "predict_proba"):
                probs = np.asarray(self.sklearn_model.predict_proba(features), dtype=np.float64)
                model_classes = [int(c) for c in self.sklearn_model.classes_]
            else:
                preds = np.asarray(self.sklearn_model.predict(features), dtype=np.int64)
                model_classes = list(self.class_ids)
                probs = np.zeros((len(refl_2d), len(model_classes)), dtype=np.float64)
                cls_to_pos = {cid: idx for idx, cid in enumerate(model_classes)}
                for row_i, cid in enumerate(preds):
                    probs[row_i, cls_to_pos[int(cid)]] = 1.0
            return probs, model_classes

        assert self.torch_model is not None and self.spectral_preprocessor is not None
        scaled = self.spectral_preprocessor.transform(refl_2d)
        with torch.no_grad():
            logits = self.torch_model(torch.from_numpy(scaled).to(self.device))
            probs = torch.softmax(logits, dim=1).cpu().numpy().astype(np.float64)
        return probs, list(self.torch_class_ids)

    def _predict_probabilities_patch(
        self,
        cube_refl: np.ndarray,
        row: int,
        col: int,
    ) -> Tuple[np.ndarray, List[int]]:
        """Run spatial-patch PyTorch inference centered at (row, col) of cube_refl."""
        assert self.torch_model is not None and self.spectral_preprocessor is not None
        p_sz = int(self.patch_size or 9)
        cube_pca = self.spectral_preprocessor.transform_cube(cube_refl)
        patch = extract_single_patch(cube_pca, row=row, col=col, patch_size=p_sz, channels_first=True)
        with torch.no_grad():
            logits = self.torch_model(torch.from_numpy(patch).to(self.device))
            probs = torch.softmax(logits, dim=1).cpu().numpy().astype(np.float64)
        return probs, list(self.torch_class_ids)

    def _rank_probabilities(
        self,
        prob_row: np.ndarray,
        prob_class_ids: Sequence[int],
        top_k: int,
    ) -> Tuple[int, str, float, List[Dict[str, Any]]]:
        """Rank class probabilities with deterministic tie-breaking matching np.argmax."""
        k = max(1, min(int(top_k), len(prob_class_ids)))
        order = np.argsort(-prob_row, kind="stable")
        best_pos = int(order[0])
        best_cid = int(prob_class_ids[best_pos])
        best_name = self.class_names.get(best_cid, f"Class_{best_cid}")
        best_prob = float(prob_row[best_pos])

        top_preds = [
            {
                "class_id": int(prob_class_ids[int(idx)]),
                "class_name": self.class_names.get(
                    int(prob_class_ids[int(idx)]), f"Class_{prob_class_ids[int(idx)]}"
                ),
                "probability": round(float(prob_row[int(idx)]), 6),
            }
            for idx in order[:k]
        ]
        return best_cid, best_name, best_prob, top_preds

    def _format_single_result(
        self,
        prob_row: np.ndarray,
        prob_class_ids: Sequence[int],
        refl_1d: np.ndarray,
        resolved_unit: str,
        top_k: int,
        latency_ms: float,
    ) -> Dict[str, Any]:
        best_cid, best_name, best_prob, top_preds = self._rank_probabilities(
            prob_row, prob_class_ids, top_k=top_k
        )
        indices = compute_biophysical_indices(refl_1d, self.wavelengths)
        rounded_indices = {name: round(float(indices[name]), 6) for name in BIOPHYSICAL_FEATURE_NAMES}
        stress_summary = _summarize_spectral_stress(rounded_indices)

        return {
            "predicted_class_id": best_cid,
            "predicted_class_name": best_name,
            "confidence": round(best_prob, 6),
            "top_k_predictions": top_preds,
            "biophysical_indices": rounded_indices,
            "stress_indicator_summary": stress_summary,
            "model_key": self.model_key,
            "model_display_name": self.model_display_name,
            "input_unit_resolved": resolved_unit,
            "inference_latency_ms": round(float(latency_ms), 4),
        }

    def predict_pixel(
        self,
        spectrum: Any,
        top_k: int = 5,
        input_unit: InputUnit = "reflectance",
    ) -> Dict[str, Any]:
        """Predict crop/land-cover class and auxiliary spectral indices for one 200-band spectrum."""
        t0 = time.perf_counter()
        refl_2d, resolved_unit = self.validate_and_prepare_spectra(spectrum, input_unit=input_unit)
        if refl_2d.shape[0] != 1:
            raise ValueError(
                f"predict_pixel expects a single spectrum (1, {self.expected_bands}); "
                f"got {refl_2d.shape[0]} samples. Use predict_batch() instead."
            )
        probs, prob_class_ids = self._predict_probabilities_pixelwise(refl_2d)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return self._format_single_result(
            prob_row=probs[0],
            prob_class_ids=prob_class_ids,
            refl_1d=refl_2d[0],
            resolved_unit=resolved_unit,
            top_k=top_k,
            latency_ms=latency_ms,
        )

    def predict_batch(
        self,
        spectra: Any,
        top_k: int = 5,
        input_unit: InputUnit = "reflectance",
    ) -> Dict[str, Any]:
        """Run batched inference on (N, 200) spectra and return per-sample + aggregate summary."""
        t0 = time.perf_counter()
        refl_2d, resolved_unit = self.validate_and_prepare_spectra(spectra, input_unit=input_unit)
        probs, prob_class_ids = self._predict_probabilities_pixelwise(refl_2d)
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_sample_ms = total_ms / max(len(refl_2d), 1)

        # Vectorized biophysical index computation across the entire batch
        batch_indices = compute_biophysical_indices(refl_2d, self.wavelengths)
        results: List[Dict[str, Any]] = []
        class_counts: Dict[str, int] = {}

        for i in range(len(refl_2d)):
            best_cid, best_name, best_prob, top_preds = self._rank_probabilities(
                probs[i], prob_class_ids, top_k=top_k
            )
            class_counts[best_name] = class_counts.get(best_name, 0) + 1
            row_indices = {
                name: round(float(batch_indices[name][i]), 6)
                for name in BIOPHYSICAL_FEATURE_NAMES
            }
            results.append({
                "index": i,
                "predicted_class_id": best_cid,
                "predicted_class_name": best_name,
                "confidence": round(best_prob, 6),
                "top_k_predictions": top_preds,
                "biophysical_indices": row_indices,
                "stress_indicator_summary": _summarize_spectral_stress(row_indices),
            })

        return {
            "total_samples": len(refl_2d),
            "model_key": self.model_key,
            "model_display_name": self.model_display_name,
            "input_unit_resolved": resolved_unit,
            "class_distribution": class_counts,
            "total_latency_ms": round(float(total_ms), 4),
            "mean_latency_ms_per_sample": round(float(per_sample_ms), 4),
            "predictions": results,
        }

    def predict_scene_coordinate(
        self,
        cube_refl: np.ndarray,
        row: int,
        col: int,
        top_k: int = 5,
        input_unit: InputUnit = "reflectance",
    ) -> Dict[str, Any]:
        """Predict crop class and biophysical indices for pixel (row, col) in a 3D hyperspectral cube."""
        cube_arr = np.asarray(cube_refl, dtype=np.float32)
        if cube_arr.ndim != 3:
            raise ValueError(f"Expected 3D cube (H, W, {self.expected_bands}), got shape {cube_arr.shape}.")
        H, W, B = cube_arr.shape
        if B != self.expected_bands:
            raise ValueError(f"Expected {self.expected_bands} bands in cube, got {B}.")
        if not (0 <= int(row) < H and 0 <= int(col) < W):
            raise ValueError(
                f"Coordinates ({row}, {col}) out of bounds for scene dimensions ({H}, {W})."
            )

        t0 = time.perf_counter()
        if self.single_spectrum_compatible:
            refl_2d, resolved_unit = self.validate_and_prepare_spectra(
                cube_arr[int(row), int(col), :], input_unit=input_unit
            )
            probs, prob_class_ids = self._predict_probabilities_pixelwise(refl_2d)
            refl_1d = refl_2d[0]
        else:
            # Validate target spectrum bounds and scale cube if DN was supplied
            refl_2d, resolved_unit = self.validate_and_prepare_spectra(
                cube_arr[int(row), int(col), :], input_unit=input_unit
            )
            work_cube = (
                scale_reflectance(cube_arr, dn_scale=10000.0, clip_range=(0.0, 1.0))
                if resolved_unit == "dn_scaled"
                else cube_arr
            )
            probs, prob_class_ids = self._predict_probabilities_patch(work_cube, int(row), int(col))
            refl_1d = refl_2d[0]

        latency_ms = (time.perf_counter() - t0) * 1000.0
        result = self._format_single_result(
            prob_row=probs[0],
            prob_class_ids=prob_class_ids,
            refl_1d=refl_1d,
            resolved_unit=resolved_unit,
            top_k=top_k,
            latency_ms=latency_ms,
        )
        result["coordinate"] = {"row": int(row), "col": int(col)}
        return result

    def get_metadata(self) -> Dict[str, Any]:
        """Return honest model metadata, verified benchmark metrics, and scientific scope."""
        return {
            "dataset": self.manifest.get("dataset", "Indian Pines Corrected (145x145x200)"),
            "split_name": self.manifest.get("split_name", "disjoint_parcel_3way"),
            "model_key": self.model_key,
            "display_name": self.model_display_name,
            "paradigm": self.model_entry.get("paradigm"),
            "model_source": self.model_source,
            "input_type": self.input_type,
            "single_spectrum_compatible": self.single_spectrum_compatible,
            "patch_size": self.patch_size,
            "spectral_channels": self.expected_bands,
            "spectral_range_nm": [
                round(float(self.wavelengths[0]), 2),
                round(float(self.wavelengths[-1]), 2),
            ],
            "class_ids": self.class_ids,
            "class_names": {str(k): v for k, v in self.class_names.items()},
            "biophysical_indices": list(BIOPHYSICAL_FEATURE_NAMES),
            "val_metrics": self.model_entry.get("val_metrics", {}),
            "test_metrics": self.model_entry.get("test_metrics", {}),
            "selection_rationale": self.manifest.get("selection_rationale", ""),
            "scientific_limitations": [
                (
                    "Indian Pines is a single-date AVIRIS scene (June 12, 1992, 145x145, 20m GSD) "
                    "with 16 land-cover/crop classes."
                ),
                (
                    "Dataset contains no pathogen/disease ground-truth labels, multi-temporal dates, "
                    "or real Sentinel-2 imagery."
                ),
                (
                    "Biophysical indices (NDVI, NDRE, PRI, PSRI, WBI, NDWI, MCARI, SAVI, REIP) "
                    "are auxiliary spectral stress indicators."
                ),
            ],
        }
