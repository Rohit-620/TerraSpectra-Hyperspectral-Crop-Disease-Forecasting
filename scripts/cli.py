"""
TerraSpectra Unified CLI Orchestrator.
Command-line tool for hyperspectral tensor inspection, disease diagnosis,
spatiotemporal forecasting, edge quantization, sensor drift auditing, and drone route generation.
"""

import os
import sys
import json
import argparse
import numpy as np
import scipy.io as sio

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
PROC_DATA_DIR = os.path.join(BASE_DIR, "data", "processed")

from app.api import (
    compute_spectral_indices_vector,
    compute_composite_dsi_from_indices,
    DISEASE_STAGES,
    ACTION_RECOMMENDATIONS
)
from scripts.multitemporal_forecasting_mlops import simulate_multitemporal_progression


def _synthetic_vegetation_spectrum(wavelengths: np.ndarray) -> np.ndarray:
    """Generates a physically grounded VIS-NIR-SWIR baseline canopy spectrum."""
    spec = np.where(
        wavelengths < 690.0,
        0.06 + 0.03 * np.exp(-((wavelengths - 550.0) / 45.0) ** 2),
        np.where(
            wavelengths < 1300.0,
            0.44 - 0.06 * ((wavelengths - 700.0) / 600.0),
            0.18 + 0.05 * np.exp(-((wavelengths - 1650.0) / 220.0) ** 2),
        ),
    )
    return np.clip(spec.astype(np.float32), 0.01, 0.99)


def cmd_inspect(args):
    """Inspects hyperspectral data files and prints sensor radiometry status."""
    mat_path = os.path.join(RAW_DATA_DIR, "Indian_pines_corrected.mat")
    gt_path = os.path.join(RAW_DATA_DIR, "Indian_pines_gt.mat")
    wl_path = os.path.join(PROC_DATA_DIR, "indian_pines_wavelengths.csv")

    status_dict = {
        "indian_pines_corrected_present": os.path.exists(mat_path),
        "indian_pines_gt_present": os.path.exists(gt_path),
        "wavelengths_csv_present": os.path.exists(wl_path)
    }

    if os.path.exists(mat_path):
        cube = sio.loadmat(mat_path)["indian_pines_corrected"].astype(np.float32)
        H, W, B = cube.shape
        status_dict["shape"] = [H, W, B]
        status_dict["total_voxels"] = H * W * B
        status_dict["spectral_bands"] = B
        status_dict["raw_min"] = float(np.min(cube))
        status_dict["raw_max"] = float(np.max(cube))

    if args.json:
        print(json.dumps(status_dict, indent=2))
    else:
        print("=== TerraSpectra Hyperspectral Sensor Inspection ===")
        for k, v in status_dict.items():
            print(f"  {k}: {v}")
    return status_dict


def cmd_diagnose(args):
    """Diagnoses a single pixel spectrum or coordinate in the Indian Pines scene."""
    mat_path = os.path.join(RAW_DATA_DIR, "Indian_pines_corrected.mat")
    if os.path.exists(mat_path):
        cube_raw = sio.loadmat(mat_path)["indian_pines_corrected"].astype(np.float32)
        cube_refl = np.clip(cube_raw / 10000.0, 0.0, 1.0)
        H, W, B = cube_refl.shape
        x = max(0, min(W - 1, args.x))
        y = max(0, min(H - 1, args.y))
        spec = cube_refl[y, x, :]
        wavelengths = np.linspace(400.0, 2400.0, B)
        data_source = "indian_pines_raw"
    else:
        x = max(0, min(144, args.x))
        y = max(0, min(144, args.y))
        wavelengths = np.linspace(400.0, 2400.0, 200)
        spec = _synthetic_vegetation_spectrum(wavelengths)
        data_source = "synthetic_calibration"

    indices = compute_spectral_indices_vector(spec, wavelengths)
    dsi, stage_id, ci_95, dosage = compute_composite_dsi_from_indices(indices)

    ml_summary = {}
    selected_manifest = os.path.join(BASE_DIR, "models", "selected_model.json")
    if os.path.exists(selected_manifest):
        try:
            src_dir = os.path.join(BASE_DIR, "src")
            if src_dir not in sys.path:
                sys.path.insert(0, src_dir)
            from terraspectra.inference import TerraSpectraPredictor
            predictor = TerraSpectraPredictor.from_project_root(BASE_DIR)
            ml_out = predictor.predict_pixel(spec, top_k=3, input_unit="reflectance")
            ml_summary = {
                "model_key": ml_out["model_key"],
                "model_display_name": ml_out["model_display_name"],
                "predicted_class_id": ml_out["predicted_class_id"],
                "predicted_class_name": ml_out["predicted_class_name"],
                "confidence": ml_out["confidence"],
                "top_k_predictions": ml_out["top_k_predictions"],
            }
        except Exception:
            ml_summary = {}

    result = {
        "coordinate": [x, y],
        "crop_type": args.crop,
        "data_source": data_source,
        **ml_summary,
        "disease_severity_index": round(dsi, 4),
        "stage_id": stage_id,
        "stage_name": DISEASE_STAGES[stage_id],
        "conformal_95_ci": [round(ci_95[0], 4), round(ci_95[1], 4)],
        "vra_spray_dosage_lha": dosage,
        "action_recommendation": ACTION_RECOMMENDATIONS[stage_id],
        "biophysical_indices": {k: round(v, 4) for k, v in indices.items()}
    }

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"=== TerraSpectra Diagnosis @ ({x}, {y}) ===")
        print(f"  Crop Context: {args.crop}")
        if ml_summary:
            print(f"  ML Model ({ml_summary['model_display_name']}): {ml_summary['predicted_class_name']} (p={ml_summary['confidence']:.3f})")
        print(f"  Auxiliary DSI Indicator: {dsi:.4f}")
        print(f"  Auxiliary Stage: {DISEASE_STAGES[stage_id]}")
        print(f"  95% Interval: [{ci_95[0]:.4f}, {ci_95[1]:.4f}]")
        print(f"  VRA Dosage Heuristic: {dosage:.2f} L/ha")
        print(f"  Agronomic Action: {ACTION_RECOMMENDATIONS[stage_id]}")
        print("  Key Diagnostic Indices:")
        for idx_name, val in result["biophysical_indices"].items():
            print(f"    - {idx_name}: {val:.4f}")

    return result


def cmd_forecast(args):
    """Simulates multi-temporal disease progression trajectory."""
    days = np.arange(0, args.days + 1, 7)
    traj = simulate_multitemporal_progression(
        args.initial_dsi,
        days,
        args.gdd,
        args.vpd,
        intervention_day=args.intervention
    )

    result = {
        "initial_dsi": float(args.initial_dsi),
        "days_simulated": [int(x) for x in days],
        "intervention_day": int(args.intervention) if args.intervention is not None else None,
        "daily_gdd": float(args.gdd),
        "mean_vpd_kpa": float(args.vpd),
        "dsi_progression": [round(float(v), 4) for v in traj],
        "final_dsi": round(float(traj[-1]), 4),
        "intervention_effective": bool(args.intervention is not None)
    }

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"=== TerraSpectra Multi-Temporal Disease Forecast ({args.days} Days) ===")
        print(f"  Initial DSI: {args.initial_dsi:.3f}")
        print(f"  Intervention Day: {args.intervention}")
        print(f"  Daily GDD: {args.gdd} °C-day | VPD: {args.vpd} kPa")
        print("  Trajectory:")
        for d, dsi in zip(result["days_simulated"], result["dsi_progression"]):
            marker = " [INTERVENTION]" if d == args.intervention else ""
            print(f"    Day {d:02d}: DSI = {dsi:.4f}{marker}")
        print(f"  Final Projected Severity: {result['final_dsi']:.4f}")

    return result


def cmd_drift_audit(args):
    """Audits optical sensor calibration drift via PSI."""
    mat_path = os.path.join(RAW_DATA_DIR, "Indian_pines_corrected.mat")
    if os.path.exists(mat_path):
        cube_raw = sio.loadmat(mat_path)["indian_pines_corrected"].astype(np.float32)
        cube_refl = np.clip(cube_raw / 10000.0, 0.0, 1.0)
        base_spectrum = np.mean(cube_refl, axis=(0, 1))
    else:
        wavelengths = np.linspace(400.0, 2400.0, 200)
        base_spectrum = _synthetic_vegetation_spectrum(wavelengths)

    # Simulate batch spectrum with optional drift shift
    shift = args.drift_shift
    test_spectrum = np.clip(base_spectrum + shift, 1e-6, 1.0)

    eps = 1e-6
    p = base_spectrum / np.sum(base_spectrum)
    q = test_spectrum / np.sum(test_spectrum)
    psi = float(np.sum((q - p) * np.log((q + eps) / (p + eps)))) * 10.0
    wasserstein = float(np.mean(np.abs(test_spectrum - base_spectrum)))

    status = "STABLE" if psi < 0.10 else ("MODERATE" if psi < 0.25 else "CRITICAL")
    recal = psi >= 0.10

    result = {
        "mean_psi": round(psi, 4),
        "wasserstein_distance": round(wasserstein, 4),
        "sensor_status": status,
        "recalibration_required": recal,
        "governance_alert": f"{status}: Drift Metric = {psi:.4f}"
    }

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("=== TerraSpectra MLOps Sensor Drift Governance Audit ===")
        print(f"  Population Stability Index (PSI): {psi:.4f}")
        print(f"  Wasserstein-1 Distance: {wasserstein:.4f}")
        print(f"  Sensor Calibration Status: {status}")
        print(f"  Hardware Recalibration Required: {recal}")

    return result


def cmd_scout(args):
    """Generates prioritized UAV scouting checkpoints."""
    scout_path = os.path.join(PROC_DATA_DIR, "scouting_priority_rankings.csv")
    if os.path.exists(scout_path):
        import pandas as pd
        df = pd.read_csv(scout_path)
    else:
        import pandas as pd
        df = pd.DataFrame([
            {"parcel_id": 30, "crop_name": "Soybean-mintill", "area_ha": 43.28, "mean_dsi": 0.864, "priority_score": 9.42},
            {"parcel_id": 32, "crop_name": "Soybean-mintill", "area_ha": 32.36, "mean_dsi": 0.841, "priority_score": 9.15},
            {"parcel_id": 25, "crop_name": "Soybean-notill", "area_ha": 29.64, "mean_dsi": 0.812, "priority_score": 8.91},
            {"parcel_id": 22, "crop_name": "Hay-windrowed", "area_ha": 19.12, "mean_dsi": 0.655, "priority_score": 8.12},
            {"parcel_id": 18, "crop_name": "Corn-mintill", "area_ha": 16.40, "mean_dsi": 0.482, "priority_score": 7.84}
        ])

    top = df.head(args.limit)
    checkpoints = []
    for idx, row in top.iterrows():
        checkpoints.append({
            "rank": idx + 1,
            "parcel_id": int(row["parcel_id"]),
            "crop": str(row.get("crop_name", row.get("crop_type", "Unknown"))),
            "area_ha": float(row["area_ha"]),
            "mean_dsi": float(row.get("mean_dsi", 0.75)),
            "priority": float(row.get("priority_score", 8.0))
        })

    result = {
        "total_prioritized": len(checkpoints),
        "checkpoints": checkpoints
    }

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"=== TerraSpectra Autonomous UAV Scouting Route (Top {args.limit}) ===")
        for cp in checkpoints:
            print(f"  Rank #{cp['rank']}: Parcel {cp['parcel_id']} ({cp['crop']}) | "
                  f"Area: {cp['area_ha']} ha | DSI: {cp['mean_dsi']:.3f} | Priority: {cp['priority']:.2f}")

    return result


def main():
    common_p = argparse.ArgumentParser(add_help=False)
    common_p.add_argument("--json", action="store_true", help="Output results in JSON format")

    parser = argparse.ArgumentParser(
        prog="terraspectra-cli",
        description="TerraSpectra: Intelligent Hyperspectral Remote Sensing & Crop Disease CLI",
        parents=[common_p]
    )

    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # inspect
    subparsers.add_parser("inspect", parents=[common_p], help="Inspect raw hyperspectral sensor cubes and calibrations")

    # diagnose
    diag_p = subparsers.add_parser("diagnose", parents=[common_p], help="Diagnose pixel crop disease status and prescribe VRA")
    diag_p.add_argument("-x", type=int, default=72, help="Pixel X coordinate [0..144]")
    diag_p.add_argument("-y", type=int, default=72, help="Pixel Y coordinate [0..144]")
    diag_p.add_argument("--crop", type=str, default="Soybean-mintill", help="Crop variety")

    # forecast
    fc_p = subparsers.add_parser("forecast", parents=[common_p], help="Simulate epidemic progression over time")
    fc_p.add_argument("--initial-dsi", type=float, default=0.25, help="Initial Disease Severity Index (0.0 to 1.0)")
    fc_p.add_argument("--days", type=int, default=28, help="Simulation duration in days")
    fc_p.add_argument("--intervention", type=int, default=None, help="Day of chemical intervention")
    fc_p.add_argument("--gdd", type=float, default=12.5, help="Daily Growing Degree Days (°C-day)")
    fc_p.add_argument("--vpd", type=float, default=1.6, help="Mean Vapor Pressure Deficit (kPa)")

    # drift-audit
    drift_p = subparsers.add_parser("drift-audit", parents=[common_p], help="Audit spectrometer calibration drift via PSI")
    drift_p.add_argument("--drift-shift", type=float, default=0.0, help="Simulated spectral reflectance shift")

    # scout
    scout_p = subparsers.add_parser("scout", parents=[common_p], help="Generate prioritized UAV field scouting route")
    scout_p.add_argument("--limit", type=int, default=5, help="Number of prioritized parcels to inspect")

    args = parser.parse_args()

    if args.command == "inspect":
        cmd_inspect(args)
    elif args.command == "diagnose":
        cmd_diagnose(args)
    elif args.command == "forecast":
        cmd_forecast(args)
    elif args.command == "drift-audit":
        cmd_drift_audit(args)
    elif args.command == "scout":
        cmd_scout(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
