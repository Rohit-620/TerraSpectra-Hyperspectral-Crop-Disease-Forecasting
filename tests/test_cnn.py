"""Unit and artifact verification tests for 1D & 2D CNN models and training pipeline."""

import json
import os
import tempfile

import numpy as np
import pandas as pd
import pytest
import torch

from terraspectra.models import (
    Spatial2DCNN,
    Spectral1DCNN,
    compute_balanced_class_weights,
    extract_single_patch,
    extract_spatial_patches,
    load_cnn_bundle,
    save_cnn_artifacts,
    train_and_evaluate_cnn_suite,
)
from terraspectra.preprocessing import build_disjoint_parcel_splits

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_cnn_architectures_forward_shapes():
    m1 = Spectral1DCNN(in_bands=200, num_classes=16, dropout=0.3)
    x_2d = torch.randn(4, 200)
    x_3d = torch.randn(4, 1, 200)
    out_2d = m1(x_2d)
    out_3d = m1(x_3d)
    assert out_2d.shape == (4, 16)
    assert out_3d.shape == (4, 16)

    m2 = Spatial2DCNN(in_channels=30, num_classes=16, dropout=0.3)
    x_nchw = torch.randn(4, 30, 9, 9)
    x_nhwc = torch.randn(4, 9, 9, 30)
    assert m2(x_nchw).shape == (4, 16)
    assert m2(x_nhwc).shape == (4, 16)

    with pytest.raises(ValueError):
        Spectral1DCNN(in_bands=4, num_classes=16)
    with pytest.raises(ValueError):
        m1(torch.randn(2, 1, 1, 200))
    with pytest.raises(ValueError):
        m2(torch.randn(2, 30, 9))


def test_extract_spatial_patches_border_and_layout():
    rng = np.random.default_rng(7)
    cube = rng.uniform(0.0, 1.0, size=(10, 12, 6)).astype(np.float32)
    mask = np.zeros((10, 12), dtype=bool)
    mask[0, 0] = True
    mask[9, 11] = True

    patches_nchw = extract_spatial_patches(cube, mask, patch_size=5, channels_first=True)
    assert patches_nchw.shape == (2, 6, 5, 5)
    assert patches_nchw.dtype == np.float32
    # Center pixel of patch 0 must equal cube[0, 0]
    assert np.allclose(patches_nchw[0, :, 2, 2], cube[0, 0, :])
    assert np.allclose(patches_nchw[1, :, 2, 2], cube[9, 11, :])

    patches_nhwc = extract_spatial_patches(cube, mask, patch_size=5, channels_first=False)
    assert patches_nhwc.shape == (2, 5, 5, 6)

    single = extract_single_patch(cube, row=0, col=0, patch_size=5, channels_first=True)
    assert single.shape == (1, 6, 5, 5)
    assert np.allclose(single[0], patches_nchw[0])

    empty_mask = np.zeros((10, 12), dtype=bool)
    assert extract_spatial_patches(cube, empty_mask, patch_size=5).shape == (0, 6, 5, 5)


def test_compute_balanced_class_weights():
    y = np.array([0, 0, 0, 0, 1, 1, 2], dtype=np.int64)
    w_none = compute_balanced_class_weights(y, num_classes=3, mode="none")
    assert np.allclose(w_none, [1.0, 1.0, 1.0])

    w_bal = compute_balanced_class_weights(y, num_classes=3, mode="balanced")
    assert w_bal.shape == (3,)
    assert w_bal[2] > w_bal[1] > w_bal[0]
    assert np.isclose(np.mean(w_bal), 1.0, atol=1e-5)

    w_sqrt = compute_balanced_class_weights(y, num_classes=3, mode="sqrt_balanced")
    assert w_sqrt[2] > w_sqrt[1] > w_sqrt[0]
    assert (w_sqrt[2] / w_sqrt[0]) < (w_bal[2] / w_bal[0])


def test_cnn_suite_train_save_and_load_roundtrip():
    rng = np.random.default_rng(42)
    H, W, B = 18, 18, 20
    cube = rng.uniform(0.05, 0.35, size=(H, W, B)).astype(np.float32)
    gt = np.zeros((H, W), dtype=np.int32)

    # 3 classes in distinct parcels so disjoint_parcel split puts every class in train/val/test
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

    out = train_and_evaluate_cnn_suite(
        cube_refl=cube,
        gt=gt,
        split_dict=splits,
        patch_size=5,
        pca_components=6,
        epochs=3,
        batch_size=16,
        lr=1e-3,
        include_unweighted=False,
        class_ids=[1, 2, 3],
        class_names={1: "C1", 2: "C2", 3: "C3"},
        random_state=42,
        device="cpu",
    )

    assert set(out["trained_models"].keys()) == {"spectral_1dcnn_balanced", "spatial_2dcnn_balanced"}
    assert out["best_val_model_key"] in out["trained_models"]
    for key, res in out["results"].items():
        assert len(res["history"]["epoch"]) == 3
        assert 1 <= res["best_epoch"] <= 3
        assert np.array(res["test"]["confusion_matrix"]).shape == (3, 3)

    with tempfile.TemporaryDirectory() as tmpdir:
        meta_path = save_cnn_artifacts(out, tmpdir, split_name="synthetic_3way", dataset_name="Synthetic")
        assert os.path.exists(meta_path)

        # Verify 1D-CNN roundtrip parity
        m1, prep1, meta, ckpt1 = load_cnn_bundle(tmpdir, model_key="spectral_1dcnn_balanced")
        assert ckpt1["architecture"] == "Spectral1DCNN"
        x_sample_1d = prep1.transform(cube[splits["test_mask"]])
        with torch.no_grad():
            logits_loaded = m1(torch.from_numpy(x_sample_1d))
            logits_orig = out["trained_models"]["spectral_1dcnn_balanced"](torch.from_numpy(x_sample_1d))
        assert torch.allclose(logits_loaded, logits_orig, atol=1e-6)

        # Verify 2D-CNN roundtrip parity
        m2, prep2, _, ckpt2 = load_cnn_bundle(tmpdir, model_key="spatial_2dcnn_balanced")
        assert ckpt2["architecture"] == "Spatial2DCNN"
        cube_pca = prep2.transform_cube(cube)
        patches_te = extract_spatial_patches(cube_pca, splits["test_mask"], patch_size=5, channels_first=True)
        with torch.no_grad():
            logits2_loaded = m2(torch.from_numpy(patches_te))
            logits2_orig = out["trained_models"]["spatial_2dcnn_balanced"](torch.from_numpy(patches_te))
        assert torch.allclose(logits2_loaded, logits2_orig, atol=1e-6)
        assert meta["best_val_model_key"] == out["best_val_model_key"]


def test_cnn_artifacts_exist_and_valid():
    csv_path = os.path.join(BASE_DIR, "data", "processed", "cnn_benchmark.csv")
    json_path = os.path.join(BASE_DIR, "data", "processed", "cnn_benchmark.json")
    meta_path = os.path.join(BASE_DIR, "models", "cnn", "cnn_metadata.json")
    fig_path = os.path.join(BASE_DIR, "reports", "figures", "cnn_training_and_benchmark.png")

    for p in (csv_path, json_path, meta_path, fig_path):
        assert os.path.exists(p), f"Missing CNN artifact: {p}"

    df = pd.read_csv(csv_path)
    assert set(df["split_regime"].unique()) == {"disjoint_parcel", "random_stratified"}
    assert len(df[df["split_regime"] == "disjoint_parcel"]) == 4

    with open(json_path, "r", encoding="utf-8") as f:
        bench = json.load(f)
    assert len(bench["class_ids"]) == 16
    best_key = bench["best_disjoint_val_model_key"]
    assert best_key in bench["disjoint_parcel"]
    cm = np.array(bench["disjoint_parcel"][best_key]["test"]["confusion_matrix"])
    assert cm.shape == (16, 16)

    # Verify persisted .pt checkpoints & preprocessors if present locally (gitignored in CI)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    best_pt = os.path.join(BASE_DIR, "models", "cnn", meta["models"][best_key]["artifact_filename"])
    if os.path.exists(best_pt):
        m_1d, p_1d, _, _ = load_cnn_bundle(os.path.join(BASE_DIR, "models", "cnn"), "spectral_1dcnn_balanced")
        z_1d = p_1d.transform(np.full((2, 200), 0.25, dtype=np.float32))
        with torch.no_grad():
            probs_1d = torch.softmax(m_1d(torch.from_numpy(z_1d)), dim=1).numpy()
        assert probs_1d.shape == (2, 16)
        assert np.allclose(probs_1d.sum(axis=1), 1.0, atol=1e-5)

        m_2d, p_2d, _, _ = load_cnn_bundle(os.path.join(BASE_DIR, "models", "cnn"), "spatial_2dcnn_balanced")
        cube_pca = p_2d.transform_cube(np.full((9, 9, 200), 0.25, dtype=np.float32))
        patch = extract_single_patch(cube_pca, 4, 4, patch_size=9, channels_first=True)
        with torch.no_grad():
            probs_2d = torch.softmax(m_2d(torch.from_numpy(patch)), dim=1).numpy()
        assert probs_2d.shape == (1, 16)
        assert np.allclose(probs_2d.sum(axis=1), 1.0, atol=1e-5)
