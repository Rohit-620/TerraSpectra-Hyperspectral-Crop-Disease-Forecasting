"""Reusable TerraSpectra hyperspectral analysis and inference package."""

from terraspectra.baselines import (
    BASELINE_DISPLAY_NAMES,
    build_baseline_classifiers,
    compute_classification_metrics,
    load_baseline_bundle,
    save_baseline_artifacts,
    train_and_evaluate_baselines,
)
from terraspectra.features import (
    BIOPHYSICAL_FEATURE_NAMES,
    BiophysicalIndexTransformer,
    SpectralFeaturePipeline,
    TopKBandSelector,
    compute_biophysical_indices,
)
from terraspectra.preprocessing import (
    SpectralPreprocessor,
    build_disjoint_parcel_splits,
    build_random_splits,
    extract_split_pixels,
    get_indian_pines_wavelengths,
    load_indian_pines,
    scale_reflectance,
)

__version__ = "0.2.0"

__all__ = [
    "BASELINE_DISPLAY_NAMES",
    "BIOPHYSICAL_FEATURE_NAMES",
    "BiophysicalIndexTransformer",
    "SpectralFeaturePipeline",
    "SpectralPreprocessor",
    "TopKBandSelector",
    "build_baseline_classifiers",
    "build_disjoint_parcel_splits",
    "build_random_splits",
    "compute_biophysical_indices",
    "compute_classification_metrics",
    "extract_split_pixels",
    "get_indian_pines_wavelengths",
    "load_baseline_bundle",
    "load_indian_pines",
    "save_baseline_artifacts",
    "scale_reflectance",
    "train_and_evaluate_baselines",
]
