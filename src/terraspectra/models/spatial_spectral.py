"""Advanced spatial-spectral 3D-CNN, HybridSN, and SpectralFormer architectures."""

from __future__ import annotations

from typing import List, Tuple, Union

import torch
import torch.nn as nn


def _to_volumetric_5d(x: torch.Tensor, expected_bands: int) -> torch.Tensor:
    """Normalize (B, C, H, W), (B, H, W, C), or (B, 1, C, H, W) into (B, 1, C, H, W)."""
    if x.ndim == 5:
        return x
    if x.ndim == 4:
        if x.shape[1] == expected_bands:
            return x.unsqueeze(1)
        if x.shape[-1] == expected_bands:
            return x.permute(0, 3, 1, 2).contiguous().unsqueeze(1)
        raise ValueError(
            f"Cannot infer spectral axis of size {expected_bands} from 4D shape {tuple(x.shape)}."
        )
    raise ValueError(f"Expected 4D or 5D tensor, got shape {tuple(x.shape)}.")


class SpatialSpectral3DCNN(nn.Module):
    """
    3D Spatial-Spectral Volumetric CNN.

    Accepts ``(B, 1, D, H, W)``, ``(B, D, H, W)`` (NCHW), or ``(B, H, W, D)`` (NHWC)
    with ``D >= 13`` and ``H, W >= 7`` and jointly convolves across spatial
    coordinates and PCA spectral depth.
    """

    def __init__(
        self,
        in_channels: int = 1,
        spectral_bands: int = 30,
        num_classes: int = 16,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        if spectral_bands < 13:
            raise ValueError(f"spectral_bands must be >= 13, got {spectral_bands}.")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}.")

        self.in_channels = int(in_channels)
        self.spectral_bands = int(spectral_bands)
        self.num_classes = int(num_classes)
        self.dropout = float(dropout)

        self.conv1 = nn.Sequential(
            nn.Conv3d(self.in_channels, 8, kernel_size=(5, 3, 3), padding=0),
            nn.BatchNorm3d(8),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv3d(8, 16, kernel_size=(5, 3, 3), padding=0),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size=(5, 3, 3), padding=0),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(32, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout),
            nn.Linear(128, self.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_5d = _to_volumetric_5d(x, self.spectral_bands)
        f1 = self.conv1(x_5d)
        f2 = self.conv2(f1)
        f3 = self.conv3(f2)
        pooled = self.pool(f3).flatten(start_dim=1)
        return self.classifier(pooled)


class HybridSN(nn.Module):
    """
    HybridSN: Hybrid 3D-2D Spatial-Spectral Convolutional Network (Roy et al., IEEE GRSL 2020).

    Applies 3 stacked 3D convolutions followed by a 2D spatial convolution after
    folding spectral depth into channels. Accepts ``(B, 1, D, H, W)``,
    ``(B, D, H, W)``, or ``(B, H, W, D)`` with ``D >= 13`` and ``H, W >= 9``.
    """

    def __init__(
        self,
        in_channels: int = 1,
        spectral_bands: int = 30,
        num_classes: int = 16,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        if spectral_bands < 13:
            raise ValueError(f"spectral_bands must be >= 13, got {spectral_bands}.")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}.")

        self.in_channels = int(in_channels)
        self.spectral_bands = int(spectral_bands)
        self.num_classes = int(num_classes)
        self.dropout = float(dropout)

        self.conv3d_1 = nn.Sequential(
            nn.Conv3d(self.in_channels, 8, kernel_size=(7, 3, 3), stride=1, padding=0),
            nn.BatchNorm3d(8),
            nn.ReLU(inplace=True),
        )
        self.conv3d_2 = nn.Sequential(
            nn.Conv3d(8, 16, kernel_size=(5, 3, 3), stride=1, padding=0),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
        )
        self.conv3d_3 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size=(3, 3, 3), stride=1, padding=0),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
        )

        # Three unpadded 3D convs reduce spectral depth by (6 + 4 + 2) = 12
        d_after_3d = self.spectral_bands - 12
        self.conv2d = nn.Sequential(
            nn.Conv2d(32 * d_after_3d, 64, kernel_size=(3, 3), stride=1, padding=0),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout),
            nn.Linear(128, self.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_5d = _to_volumetric_5d(x, self.spectral_bands)
        f1 = self.conv3d_1(x_5d)
        f2 = self.conv3d_2(f1)
        f3 = self.conv3d_3(f2)
        b, c, d, h, w = f3.shape
        f3_2d = f3.reshape(b, c * d, h, w)
        f4 = self.conv2d(f3_2d).flatten(start_dim=1)
        return self.classifier(f4)


class SpectralFormer(nn.Module):
    """
    Patch-based Spectral-Spatial Vision Transformer (adapted from Hong et al., IEEE TGRS 2021).

    Accepts ``(B, C, H, W)`` (NCHW), ``(B, H, W, C)`` (NHWC), or ``(B, H*W, C)``
    where ``H = W = patch_size`` and ``C = in_channels``. Embeds non-overlapping
    ``patchlet_size x patchlet_size`` spatial-spectral tokens, prepends a learnable
    ``[CLS]`` token, and applies pre-norm multi-head self-attention.
    """

    def __init__(
        self,
        in_channels: int = 30,
        patch_size: int = 9,
        patchlet_size: int = 3,
        embed_dim: int = 64,
        num_layers: int = 3,
        num_heads: int = 4,
        num_classes: int = 16,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}.")
        if patch_size < 1 or patchlet_size < 1 or patch_size % patchlet_size != 0:
            raise ValueError(
                f"patchlet_size ({patchlet_size}) must divide patch_size ({patch_size})."
            )
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}.")

        self.in_channels = int(in_channels)
        self.patch_size = int(patch_size)
        self.patchlet_size = int(patchlet_size)
        grid = self.patch_size // self.patchlet_size
        self.num_tokens = int(grid * grid)
        self.embed_dim = int(embed_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.num_classes = int(num_classes)
        self.dropout = float(dropout)

        self.patch_embed = nn.Conv2d(
            self.in_channels,
            self.embed_dim,
            kernel_size=self.patchlet_size,
            stride=self.patchlet_size,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_tokens + 1, self.embed_dim) * 0.02)
        self.pos_drop = nn.Dropout(0.1)

        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "mha": nn.MultiheadAttention(
                    embed_dim=self.embed_dim,
                    num_heads=self.num_heads,
                    dropout=0.1,
                    batch_first=True,
                ),
                "norm1": nn.LayerNorm(self.embed_dim),
                "mlp": nn.Sequential(
                    nn.Linear(self.embed_dim, self.embed_dim * 2),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(self.embed_dim * 2, self.embed_dim),
                    nn.Dropout(0.1),
                ),
                "norm2": nn.LayerNorm(self.embed_dim),
            })
            for _ in range(self.num_layers)
        ])

        self.norm = nn.LayerNorm(self.embed_dim)
        self.head = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.embed_dim, self.num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.xavier_uniform_(self.patch_embed.weight.view(self.embed_dim, -1))
        for layer in self.layers:
            nn.init.xavier_uniform_(layer["mlp"][0].weight)
            nn.init.xavier_uniform_(layer["mlp"][3].weight)

    def _to_nchw(self, x: torch.Tensor) -> torch.Tensor:
        expected_hw = self.patch_size * self.patch_size
        if x.ndim == 3:
            if x.shape[1] != expected_hw or x.shape[2] != self.in_channels:
                raise ValueError(
                    f"Expected 3D token shape (B, {expected_hw}, {self.in_channels}), "
                    f"got {tuple(x.shape)}."
                )
            return x.transpose(1, 2).reshape(
                x.shape[0], self.in_channels, self.patch_size, self.patch_size
            )
        if x.ndim == 4:
            if x.shape[1] == self.in_channels and x.shape[2] == self.patch_size and x.shape[3] == self.patch_size:
                return x
            if x.shape[-1] == self.in_channels and x.shape[1] == self.patch_size and x.shape[2] == self.patch_size:
                return x.permute(0, 3, 1, 2).contiguous()
        raise ValueError(f"Unsupported input shape {tuple(x.shape)} for SpectralFormer.")

    def forward(
        self,
        x: torch.Tensor,
        return_attn: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        x_nchw = self._to_nchw(x)
        b = x_nchw.shape[0]
        tokens = self.patch_embed(x_nchw).flatten(2).transpose(1, 2)
        cls_tokens = self.cls_token.expand(b, -1, -1)
        x_seq = self.pos_drop(torch.cat([cls_tokens, tokens], dim=1) + self.pos_embed)

        attn_weights: List[torch.Tensor] = []
        for layer in self.layers:
            norm_x = layer["norm1"](x_seq)
            if return_attn:
                attn_out, attn_map = layer["mha"](
                    norm_x, norm_x, norm_x, need_weights=True, average_attn_weights=False
                )
                attn_weights.append(attn_map)
            else:
                attn_out, _ = layer["mha"](norm_x, norm_x, norm_x, need_weights=False)
            x_seq = x_seq + attn_out
            x_seq = x_seq + layer["mlp"](layer["norm2"](x_seq))

        x_norm = self.norm(x_seq)
        logits = self.head(x_norm[:, 0])
        if return_attn:
            return logits, attn_weights
        return logits
