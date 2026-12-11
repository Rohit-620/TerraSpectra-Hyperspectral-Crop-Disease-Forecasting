"""Tests for the unified TerraSpectra CLI."""

import os
import sys
import pytest

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from scripts.cli import (
    cmd_inspect,
    cmd_diagnose,
    cmd_forecast,
    cmd_drift_audit,
    cmd_scout
)


class DummyArgs:
    def __init__(self, **kwargs):
        self.json = False
        for k, v in kwargs.items():
            setattr(self, k, v)


def test_cli_inspect():
    args = DummyArgs(json=True)
    res = cmd_inspect(args)
    assert isinstance(res, dict)
    assert "indian_pines_corrected_present" in res
    assert isinstance(res["indian_pines_corrected_present"], bool)
    assert res["wavelengths_csv_present"] is True
    if res["indian_pines_corrected_present"]:
        assert res["shape"] == [145, 145, 200]
        assert res["total_voxels"] == 4205000


def test_cli_diagnose():
    args = DummyArgs(x=72, y=72, crop="Soybean-mintill", json=True)
    res = cmd_diagnose(args)
    assert res is not None
    assert "disease_severity_index" in res
    assert 0.0 <= res["disease_severity_index"] <= 1.0
    assert res["stage_id"] in [0, 1, 2, 3]
    assert "conformal_95_ci" in res
    assert 0.0 <= res["vra_spray_dosage_lha"] <= 3.0
    if res.get("data_source") == "indian_pines_raw" and "model_key" in res:
        assert res["predicted_class_id"] >= 1
        assert isinstance(res["predicted_class_name"], str)
        assert 0.0 <= res["confidence"] <= 1.0


def test_cli_forecast():
    args = DummyArgs(
        initial_dsi=0.25,
        days=28,
        intervention=14,
        gdd=12.5,
        vpd=1.6,
        json=True
    )
    res = cmd_forecast(args)
    assert res is not None
    assert res["days_simulated"] == [0, 7, 14, 21, 28]
    assert len(res["dsi_progression"]) == 5
    assert res["intervention_effective"] is True
    assert res["final_dsi"] <= res["initial_dsi"]


def test_cli_drift_audit():
    args = DummyArgs(drift_shift=0.0, json=True)
    res = cmd_drift_audit(args)
    assert res is not None
    assert res["sensor_status"] == "STABLE"
    assert res["recalibration_required"] is False
    assert res["mean_psi"] < 0.10


def test_cli_drift_audit_alert():
    args = DummyArgs(drift_shift=0.20, json=True)
    res = cmd_drift_audit(args)
    assert res is not None
    assert res["recalibration_required"] is True


def test_cli_scout():
    args = DummyArgs(limit=3, json=True)
    res = cmd_scout(args)
    assert res is not None
    assert res["total_prioritized"] <= 3
    assert len(res["checkpoints"]) <= 3
    assert res["checkpoints"][0]["rank"] == 1
