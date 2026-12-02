"""Unit tests for data quality and per-class parcel coverage audit."""

import os
import json
import numpy as np

from terraspectra.data_audit import inspect_tensor_quality, audit_per_class_parcels

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_inspect_tensor_quality_detects_negatives_and_zeros():
    arr = np.array([[[0, -5], [10, 20]]], dtype=np.int16)
    summary = inspect_tensor_quality(arr, "synthetic_test")
    assert summary["shape"] == [1, 2, 2]
    assert summary["nan_count"] == 0
    assert summary["inf_count"] == 0
    assert summary["negative_count"] == 1
    assert summary["zero_count"] == 1
    assert summary["negative_affected_band_count"] == 1


def test_audit_per_class_parcels_identifies_single_and_multi_parcels():
    gt = np.array([
        [1, 1, 0, 2, 2],
        [1, 1, 0, 0, 0],
        [0, 0, 2, 0, 2],
    ], dtype=np.uint8)
    class_map = {1: "SingleParcelCrop", 2: "MultiParcelCrop"}
    df = audit_per_class_parcels(gt, class_map, "TestScene")

    row_single = df[df["class_id"] == 1].iloc[0]
    row_multi = df[df["class_id"] == 2].iloc[0]

    assert row_single["parcels_8conn"] == 1
    assert "Single-parcel" in row_single["split_feasibility"]
    assert row_multi["parcels_8conn"] == 3
    assert row_multi["split_feasibility"] == "3-way Disjoint Parcel Split"


def test_audit_artifacts_exist():
    json_path = os.path.join(BASE_DIR, "data", "processed", "data_quality_audit.json")
    csv_path = os.path.join(BASE_DIR, "data", "processed", "indian_pines_parcel_audit.csv")
    fig_path = os.path.join(BASE_DIR, "reports", "figures", "data_quality_and_parcel_coverage.png")

    assert os.path.exists(json_path)
    assert os.path.exists(csv_path)
    assert os.path.exists(fig_path)

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["indian_pines_summary"]["num_classes"] == 16
    assert data["salinas_summary"]["num_classes"] == 16
