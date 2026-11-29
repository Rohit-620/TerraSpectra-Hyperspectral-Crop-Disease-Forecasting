import os
import json
import numpy as np
import pandas as pd
from app.api import compute_spectral_indices_vector, compute_composite_dsi_from_indices
from scripts.multitemporal_forecasting_mlops import simulate_multitemporal_progression

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")

def test_processed_data_files_exist():
    expected_files = [
        "indian_pines_wavelengths.csv",
        "patch_extraction_metadata.json",
        "spectral_calibration_details.csv",
        "structural_inspection_summary.json",
        "band_importance_ranking.csv",
        "model_benchmark_results.json",
        "vegetation_indices_summary.csv",
        "dl_benchmark_results.json",
        "transformer_benchmark_results.json",
        "disease_severity_summary.json",
        "grand_project_benchmark.csv",
        "grand_project_benchmark.json",
        "edge_quantization_benchmark.json",
        "digital_twin_telemetry.json",
        "spectral_super_resolution_metrics.csv",
        "uncertainty_risk_profile.csv",
        "yield_loss_simulation_summary.csv",
        "capstone_grand_summary.json"
    ]
    for filename in expected_files:
        path = os.path.join(PROC_DIR, filename)
        assert os.path.exists(path), f"Missing data file: {filename}"

def test_figures_exist():
    expected_figures = [
        "hyperspectral_cube_preview.png",
        "sensor_comparison.png",
        "spatial_patch_extraction.png",
        "spectral_cube_slicing.png",
        "vegetation_indices_spatial_maps.png",
        "deep_learning_benchmark_cliff.png",
        "transformer_vs_cnn_benchmark.png",
        "disease_classification_benchmark.png",
        "grand_benchmark_synthesis.png",
        "autonomous_uav_mission_trajectory.png",
        "digital_twin_dashboard_and_architecture.png",
        "capstone_synthesis_and_roi.png"
    ]
    for fig in expected_figures:
        path = os.path.join(FIG_DIR, fig)
        assert os.path.exists(path), f"Missing figure: {fig}"

def test_spectral_indices_computation():
    wavelengths = np.linspace(400.0, 2400.0, 200)
    spec = np.full(200, 0.25, dtype=np.float32)
    indices = compute_spectral_indices_vector(spec, wavelengths)
    assert "NDVI" in indices
    assert "NDRE" in indices
    assert "PRI" in indices
    assert "NDWI" in indices
    assert -1.0 <= indices["NDVI"] <= 1.0

def test_composite_dsi_computation():
    indices = {"NDVI": 0.45, "NDRE": 0.25, "PRI": -0.02, "PSRI": 0.05, "NDWI": 0.10, "SAVI": 0.35}
    dsi, stage_id, ci_95, dosage = compute_composite_dsi_from_indices(indices)
    assert 0.0 <= dsi <= 1.0
    assert stage_id in [0, 1, 2, 3]
    assert len(ci_95) == 2
    assert ci_95[0] <= dsi <= ci_95[1]
    assert 0.0 <= dosage <= 3.0

def test_epidemic_simulation():
    days = np.array([0, 7, 14, 21, 28])
    traj = simulate_multitemporal_progression(0.20, days, 12.5, 1.5, intervention_day=14)
    assert len(traj) == len(days)
    assert traj[0] == 0.20
    assert all(0.0 <= val <= 1.0 for val in traj)

def test_grand_project_benchmark_schema():
    csv_path = os.path.join(PROC_DIR, "grand_project_benchmark.csv")
    df = pd.read_csv(csv_path)
    assert "module" in df.columns
    assert "day" not in df.columns
    assert not any("Day" in str(val) for val in df["module"])
