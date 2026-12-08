"""Unit and artifact verification tests for 3D-CNN, HybridSN, and SpectralFormer."""

import json
import os
import tempfile

import numpy as np
import pandas as pd
import pytest
import torch

from terraspectra.models import (
    HybridSN,
    SpatialSpectral3DCNN,
    SpectralFormer,
    extract_single_patch,
    extract_spatial_patches,
    load_dl_bundle,
    save_dl_artifacts,
    train_and_evaluate_dl_suite,
)
from terraspectra.preprocessing import build_disjoint_parcel_splits

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_spatial_spectral_architectures_forward_shapes():
    x_5d = torch.randn(3, 1, 30, 9, 9)
    x_nchw = torch.randn(3, 30, 9, 9)
    x_nhwc = torch.randn(3, 9, 9, 30)
    x_tok = torch.randn(3, 81, 30)

    m3d = SpatialSpectral3DCNN(in_channels=1, spectral_bands=30, num_classes=16)
    assert m3d(x_5d).shape == (3, 16)
    assert m3d(x_nchw).shape == (3, 16)
    assert m3d(x_nhwc).shape == (3, 16)

    mhyb = HybridSN(in_channels=1, spectral_bands=30, num_classes=16)
    assert mhyb(x_5d).shape == (3, 16)
    assert mhyb(x_nchw).shape == (3, 16)
    assert mhyb(x_nhwc).shape == (3, 16)

    msf = SpectralFormer(
        in_channels=30,
        patch_size=9,
        patchlet_size=3,
        embed_dim=64,
        num_layers=3,
        num_heads=4,
        num_classes=16,
    )
    assert msf(x_nchw).shape == (3, 16)
    assert msf(x_nhwc).shape == (3, 16)
    logits, attns = msf(x_tok, return_attn=True)
    assert logits.shape == (3, 16)
    assert len(attns) == 3
    assert attns[0].shape == (3, 4, 10, 10)

    with pytest.raises(ValueError):
        SpatialSpectral3DCNN(spectral_bands=10, num_classes=16)
    with pytest.raises(ValueError):
        HybridSN(spectral_bands=10, num_classes=16)
    with pytest.raises(ValueError):
        msf(torch.randn(2, 10, 30))


def test_dl_suite_train_save_and_load_roundtrip():
    rng = np.random.default_rng(42)
    H, W, B = 18, 18, 20
    cube = rng.uniform(0.05, 0.35, size=(H, W, B)).astype(np.float32)
    gt = np.zeros((H, W), dtype=np.int32)

    gt[0:3, 0:4] = 1
    gt[0:3, 6:10] = 1
    gt[0:3, 12:16] = 1
    cube[gt == 1, 2:6] += 0.35

    gt[6:9, 0:4] = 2
    gt[6:9, 6:10] = 2
    gt[6:9, 12:16] = 2
    cube[gt == 2, 8:12] += 0.35

    gt[12:15, 0:12] = 3
    cube[gt == 3, 14:18] += 0.35

    splits = build_disjoint_parcel_splits(gt, 0.60, 0.20, 0.20, random_state=42)

    out = train_and_evaluate_dl_suite(
        cube_refl=cube,
        gt=gt,
        split_dict=splits,
        patch_size=9,
        pca_components=14,
        epochs=2,
        batch_size=16,
        lr=1e-3,
        include_unweighted=False,
        class_ids=[1, 2, 3],
        class_names={1: "C1", 2: "C2", 3: "C3"},
        random_state=42,
        device="cpu",
    )

    expected_keys = {
        "spatial_spectral_3dcnn_balanced",
        "hybridsn_balanced",
        "spectral_former_balanced",
    }
    assert set(out["trained_models"].keys()) == expected_keys
    assert out["best_val_model_key"] in expected_keys

    with tempfile.TemporaryDirectory() as tmpdir:
        meta_path = save_dl_artifacts(out, tmpdir, split_name="synthetic_3way", dataset_name="Synthetic")
        assert os.path.exists(meta_path)

        for key in expected_keys:
            loaded_m, loaded_prep, meta, _ = load_dl_bundle(tmpdir, model_key=key)
            cube_pca = loaded_prep.transform_cube(cube)
            patches = extract_spatial_patches(cube_pca, splits["test_mask"], patch_size=9, channels_first=True)
            with torch.no_grad():
                logits_loaded = loaded_m(torch.from_numpy(patches))
                logits_orig = out["trained_models"][key](torch.from_numpy(patches))
            assert torch.allclose(logits_loaded, logits_orig, atol=1e-6)
            assert meta["best_val_model_key"] == out["best_val_model_key"]


def test_dl_artifacts_exist_and_valid():
    csv_path = os.path.join(BASE_DIR, "data", "processed", "dl_benchmark.csv")
    json_path = os.path.join(BASE_DIR, "data", "processed", "dl_benchmark.json")
    meta_path = os.path.join(BASE_DIR, "models", "dl", "dl_metadata.json")
    fig_path = os.path.join(BASE_DIR, "reports", "figures", "dl_spatial_spectral_benchmark.png")

    for p in (csv_path, json_path, meta_path, fig_path):
        assert os.path.exists(p), f"Missing DL artifact: {p}"

    df = pd.read_csv(csv_path)
    assert set(df["split_regime"].unique()) == {"disjoint_parcel", "random_stratified"}
    assert len(df[df["split_regime"] == "disjoint_parcel"]) == 3

    with open(json_path, "r", encoding="utf-8") as f:
        bench = json.load(f)
    assert len(bench["class_ids"]) == 16
    best_key = bench["best_disjoint_val_model_key"]
    assert best_key in bench["disjoint_parcel"]
    cm = np.array(bench["disjoint_parcel"][best_key]["test"]["confusion_matrix"])
    assert cm.shape == (16, 16)

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    best_pt = os.path.join(BASE_DIR, "models", "dl", meta["models"][best_key]["artifact_filename"])
    if os.path.exists(best_pt):
        for key in ("spatial_spectral_3dcnn_balanced", "hybridsn_balanced", "spectral_former_balanced"):
            model, prep, _, _ = load_dl_bundle(os.path.join(BASE_DIR, "models", "dl"), model_key=key)
            cube_pca = prep.transform_cube(np.full((9, 9, 200), 0.25, dtype=np.float32))
            patch = extract_single_patch(cube_pca, 4, 4, patch_size=9, channels_first=True)
            with torch.no_grad():
                probs = torch.softmax(model(torch.from_numpy(patch)), dim=1).numpy()
            assert probs.shape == (1, 16)
            assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
