"""Unit tests for leakage-free preprocessing, spatial splits, and biophysical features."""

import json
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from terraspectra.features import (
    BIOPHYSICAL_FEATURE_NAMES,
    BiophysicalIndexTransformer,
    REPRESENTATION_MODES,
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
    scale_reflectance,
)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_wavelengths_and_scale_reflectance():
    wl = get_indian_pines_wavelengths(os.path.join(BASE_DIR, "data", "processed"))
    assert len(wl) == 200
    assert np.all(np.diff(wl) > 0)
    assert wl[0] >= 400.0 and wl[-1] <= 2450.0

    raw = np.array([[0, 5000, 12000]], dtype=np.float32)
    refl = scale_reflectance(raw, dn_scale=10000.0)
    assert np.allclose(refl, [[0.0, 0.5, 1.0]])

    with pytest.raises(ValueError):
        scale_reflectance(np.array([0.2, np.nan]))


def test_disjoint_parcel_splits_cover_all_classes_without_overlap():
    gt = np.zeros((12, 12), dtype=np.int32)
    # Class 1: 4 separate parcels
    gt[0:2, 0:2] = 1
    gt[0:2, 4:6] = 1
    gt[4:6, 0:2] = 1
    gt[4:6, 4:6] = 1
    # Class 2: 2 separate parcels
    gt[7:9, 0:4] = 2
    gt[7:9, 6:8] = 2
    # Class 3: 1 single parcel
    gt[10:12, 0:9] = 3

    splits = build_disjoint_parcel_splits(gt, 0.6, 0.2, 0.2, random_state=42)
    tr, va, te = splits["train_mask"], splits["val_mask"], splits["test_mask"]

    assert not np.any(tr & va)
    assert not np.any(tr & te)
    assert not np.any(va & te)
    assert int((tr | va | te).sum()) == int((gt > 0).sum())

    for mask in (tr, va, te):
        assert set(np.unique(gt[mask])) == {1, 2, 3}

    rnd = build_random_splits(gt, 0.6, 0.2, 0.2, random_state=42)
    assert int(rnd["train_mask"].sum() + rnd["val_mask"].sum() + rnd["test_mask"].sum()) == int((gt > 0).sum())

    cube = np.ones((12, 12, 5), dtype=np.float32) * 0.2
    extracted = extract_split_pixels(cube, gt, splits, zero_indexed=True)
    assert extracted["y_train"].min() == 0
    assert extracted["y_test"].max() == 2


def test_spectral_preprocessor_leakage_free_and_cube_transform():
    rng = np.random.default_rng(7)
    X_train = rng.uniform(0.05, 0.5, size=(40, 20)).astype(np.float32)
    X_test_extreme = np.full((10, 20), 99.0, dtype=np.float32)

    prep = SpectralPreprocessor(use_scaler=True, pca_components=5, random_state=42)
    prep.fit(X_train)
    mean_before = prep.scaler_.mean_.copy()
    comps_before = prep.pca_.components_.copy()

    _ = prep.transform(X_test_extreme)
    assert np.allclose(prep.scaler_.mean_, mean_before)
    assert np.allclose(prep.pca_.components_, comps_before)

    cube = rng.uniform(0.05, 0.5, size=(4, 5, 20)).astype(np.float32)
    cube_pca = prep.transform_cube(cube)
    assert cube_pca.shape == (4, 5, 5)

    with tempfile.TemporaryDirectory() as tmpdir:
        p = os.path.join(tmpdir, "prep.joblib")
        prep.save(p)
        loaded = SpectralPreprocessor.load(p)
        assert np.allclose(loaded.transform(X_train), prep.transform(X_train))


def test_compute_biophysical_indices_shapes_and_bounds():
    wl = get_indian_pines_wavelengths()
    rng = np.random.default_rng(11)
    spec_1d = rng.uniform(0.05, 0.6, size=(200,)).astype(np.float32)
    spec_2d = rng.uniform(0.05, 0.6, size=(6, 200)).astype(np.float32)
    cube_3d = rng.uniform(0.05, 0.6, size=(3, 4, 200)).astype(np.float32)

    res_1d = compute_biophysical_indices(spec_1d, wl)
    assert set(res_1d.keys()) == set(BIOPHYSICAL_FEATURE_NAMES)
    assert isinstance(res_1d["NDVI"], float)
    assert 700.0 <= res_1d["REIP"] <= 740.0

    res_2d = compute_biophysical_indices(spec_2d, wl)
    assert res_2d["NDVI"].shape == (6,)

    res_3d = compute_biophysical_indices(cube_3d, wl)
    assert res_3d["NDVI"].shape == (3, 4)
    assert np.all(np.isfinite(res_3d["Max_RE_Deriv"]))

    bio_tf = BiophysicalIndexTransformer(wl).fit(spec_2d)
    mat = bio_tf.transform(spec_2d)
    assert mat.shape == (6, 10)


def test_topk_selector_and_feature_pipeline_modes():
    wl = get_indian_pines_wavelengths()
    rng = np.random.default_rng(99)
    X = rng.uniform(0.05, 0.7, size=(60, 200)).astype(np.float32)
    y = np.repeat([1, 2, 3], 20)
    # Give band 40 and 80 strong class signal
    X[:20, 40] += 0.25
    X[20:40, 80] += 0.25

    for method in ("mutual_info", "rf_importance", "hybrid"):
        sel = TopKBandSelector(k=15, method=method, wavelengths=wl, random_state=42)
        out = sel.fit_transform(X, y)
        assert out.shape == (60, 15)
        assert np.all(np.diff(sel.selected_indices_) > 0)

    expected_dims = {
        "raw_200": 200,
        "pca_30": 30,
        "topk_30": 15,
        "indices_10": 10,
        "topk_plus_indices": 25,
        "raw_plus_indices": 210,
    }
    for mode in REPRESENTATION_MODES:
        pipe = SpectralFeaturePipeline(
            mode=mode,
            wavelengths=wl,
            pca_components=30,
            top_k=15,
            band_selection_method="mutual_info",
        )
        Z = pipe.fit_transform(X, y)
        assert Z.shape == (60, expected_dims[mode])
        assert np.all(np.isfinite(Z))
        cfg = pipe.to_config_dict()
        assert cfg["mode"] == mode
        assert cfg["n_features_out"] == expected_dims[mode]


def test_feature_pipeline_artifacts_exist_and_valid():
    cfg_path = os.path.join(BASE_DIR, "data", "processed", "preprocessing_config.json")
    csv_path = os.path.join(BASE_DIR, "data", "processed", "feature_representation_comparison.csv")
    npz_path = os.path.join(BASE_DIR, "models", "preprocessing", "disjoint_parcel_splits.npz")
    fig_path = os.path.join(BASE_DIR, "reports", "figures", "feature_representation_comparison.png")

    for p in (cfg_path, csv_path, npz_path, fig_path):
        assert os.path.exists(p), f"Missing feature pipeline artifact: {p}"

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    summary = cfg["disjoint_parcel_split_summary"]
    assert summary["num_classes_in_train"] == 16
    assert summary["num_classes_in_val"] == 16
    assert summary["num_classes_in_test"] == 16
    assert summary["train_pixels"] + summary["val_pixels"] + summary["test_pixels"] == 10249

    df = pd.read_csv(csv_path)
    assert len(df) >= 6
    assert "val_macro_f1" in df.columns
