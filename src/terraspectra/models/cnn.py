"""Modular 1D and 2D PyTorch CNN architectures and spatial patch utilities."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn


class Spectral1DCNN(nn.Module):
    """
    1D Spectral CNN for pixel-wise hyperspectral classification.

    Accepts ``(batch_size, in_bands)`` or ``(batch_size, 1, in_bands)`` and learns
    local absorption bands, spectral slopes, and red-edge inflections without
    spatial context (1x1 spatial receptive field).
    """

    def __init__(
        self,
        in_bands: int = 200,
        num_classes: int = 16,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        if in_bands < 8:
            raise ValueError(f"in_bands must be >= 8, got {in_bands}.")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}.")

        self.in_bands = int(in_bands)
        self.num_classes = int(num_classes)
        self.dropout = float(dropout)

        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(4),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout),
            nn.Linear(128, self.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        elif x.ndim != 3:
            raise ValueError(f"Expected 2D or 3D tensor for Spectral1DCNN, got shape {tuple(x.shape)}.")
        feat = self.features(x)
        feat = feat.flatten(start_dim=1)
        return self.classifier(feat)


class Spatial2DCNN(nn.Module):
    """
    2D Spatial CNN for PCA-reduced hyperspectral image patches.

    Accepts ``(batch_size, in_channels, H, W)`` (NCHW) or
    ``(batch_size, H, W, in_channels)`` (NHWC) and extracts 2D spatial texture
    and local field-boundary context.
    """

    def __init__(
        self,
        in_channels: int = 30,
        num_classes: int = 16,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}.")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}.")

        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.dropout = float(dropout)

        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout),
            nn.Linear(128, self.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected 4D tensor for Spatial2DCNN, got shape {tuple(x.shape)}.")
        if x.shape[-1] == self.in_channels and x.shape[1] != self.in_channels:
            x = x.permute(0, 3, 1, 2).contiguous()
        feat = self.features(x)
        feat = feat.flatten(start_dim=1)
        return self.classifier(feat)


def extract_spatial_patches(
    cube_features: np.ndarray,
    mask: np.ndarray,
    patch_size: int = 9,
    channels_first: bool = True,
) -> np.ndarray:
    """
    Extract centered spatial patches for every ``True`` coordinate in ``mask``.

    Parameters
    ----------
    cube_features:
        Transformed spatial-spectral cube of shape ``(H, W, C)``.
    mask:
        Boolean spatial mask of shape ``(H, W)`` selecting target pixel centers.
    patch_size:
        Odd spatial window size (default ``9`` -> 9x9 patch).
    channels_first:
        If ``True``, return ``(N, C, patch_size, patch_size)`` (PyTorch NCHW);
        otherwise return ``(N, patch_size, patch_size, C)`` (NHWC).
    """
    cube_arr = np.asarray(cube_features, dtype=np.float32)
    mask_arr = np.asarray(mask, dtype=bool)

    if cube_arr.ndim != 3:
        raise ValueError(f"Expected 3D cube (H, W, C), got shape {cube_arr.shape}.")
    if mask_arr.shape != cube_arr.shape[:2]:
        raise ValueError(
            f"Mask shape {mask_arr.shape} does not match cube spatial shape {cube_arr.shape[:2]}."
        )
    if patch_size < 1 or patch_size % 2 == 0:
        raise ValueError(f"patch_size must be a positive odd integer, got {patch_size}.")

    coords = np.argwhere(mask_arr)
    channels = cube_arr.shape[2]
    if len(coords) == 0:
        empty_shape: Tuple[int, ...] = (
            (0, channels, patch_size, patch_size)
            if channels_first
            else (0, patch_size, patch_size, channels)
        )
        return np.empty(empty_shape, dtype=np.float32)

    margin = patch_size // 2
    padded = np.pad(
        cube_arr,
        ((margin, margin), (margin, margin), (0, 0)),
        mode="reflect",
    )

    patches = np.empty((len(coords), patch_size, patch_size, channels), dtype=np.float32)
    for idx, (r, c) in enumerate(coords):
        patches[idx] = padded[r:r + patch_size, c:c + patch_size, :]

    if channels_first:
        return np.transpose(patches, (0, 3, 1, 2)).copy()
    return patches


def extract_single_patch(
    cube_features: np.ndarray,
    row: int,
    col: int,
    patch_size: int = 9,
    channels_first: bool = True,
) -> np.ndarray:
    """Extract a single ``(1, C, P, P)`` or ``(1, P, P, C)`` patch centered at ``(row, col)``."""
    cube_arr = np.asarray(cube_features, dtype=np.float32)
    if cube_arr.ndim != 3:
        raise ValueError(f"Expected 3D cube (H, W, C), got shape {cube_arr.shape}.")
    H, W, _ = cube_arr.shape
    if not (0 <= row < H and 0 <= col < W):
        raise ValueError(f"Coordinates ({row}, {col}) out of bounds for cube ({H}, {W}).")
    mask = np.zeros((H, W), dtype=bool)
    mask[row, col] = True
    return extract_spatial_patches(
        cube_arr, mask, patch_size=patch_size, channels_first=channels_first
    )


def compute_balanced_class_weights(
    y_train_zero_indexed: np.ndarray,
    num_classes: int,
    mode: str = "balanced",
) -> np.ndarray:
    """
    Compute per-class loss weights strictly from zero-indexed training labels.

    Modes:
    - ``"none"``: uniform weights of 1.0.
    - ``"balanced"``: inverse class frequency ``N / (K * n_c)``, normalized to mean 1.0.
    - ``"sqrt_balanced"``: dampened ``sqrt(N / (K * n_c))``, normalized to mean 1.0.
    """
    if mode == "none":
        return np.ones(num_classes, dtype=np.float32)

    y = np.asarray(y_train_zero_indexed, dtype=np.int64)
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    present = counts > 0
    weights = np.ones(num_classes, dtype=np.float64)

    if np.any(present):
        n_total = float(len(y))
        n_present = float(np.sum(present))
        raw = np.ones(num_classes, dtype=np.float64)
        raw[present] = n_total / (n_present * counts[present])
        if mode == "sqrt_balanced":
            raw[present] = np.sqrt(raw[present])
        elif mode != "balanced":
            raise ValueError(f"Unsupported class weight mode '{mode}'.")
        # Normalize present class weights to mean 1.0 for stable LR scaling
        weights[present] = raw[present] / np.mean(raw[present])

    return weights.astype(np.float32)
