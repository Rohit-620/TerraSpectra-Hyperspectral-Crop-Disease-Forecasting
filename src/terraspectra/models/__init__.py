"""PyTorch spatial-spectral neural network models and training utilities."""

from terraspectra.models.cnn import (
    Spatial2DCNN,
    Spectral1DCNN,
    compute_balanced_class_weights,
    extract_single_patch,
    extract_spatial_patches,
)
from terraspectra.models.spatial_spectral import (
    HybridSN,
    SpatialSpectral3DCNN,
    SpectralFormer,
)
from terraspectra.models.trainer import (
    CNN_DISPLAY_NAMES,
    DL_DISPLAY_NAMES,
    MODEL_REGISTRY,
    load_cnn_bundle,
    load_dl_bundle,
    load_torch_bundle,
    save_cnn_artifacts,
    save_dl_artifacts,
    save_torch_artifacts,
    train_and_evaluate_cnn_suite,
    train_and_evaluate_dl_suite,
    train_torch_classifier,
)

__all__ = [
    "CNN_DISPLAY_NAMES",
    "DL_DISPLAY_NAMES",
    "HybridSN",
    "MODEL_REGISTRY",
    "Spatial2DCNN",
    "SpatialSpectral3DCNN",
    "Spectral1DCNN",
    "SpectralFormer",
    "compute_balanced_class_weights",
    "extract_single_patch",
    "extract_spatial_patches",
    "load_cnn_bundle",
    "load_dl_bundle",
    "load_torch_bundle",
    "save_cnn_artifacts",
    "save_dl_artifacts",
    "save_torch_artifacts",
    "train_and_evaluate_cnn_suite",
    "train_and_evaluate_dl_suite",
    "train_torch_classifier",
]
