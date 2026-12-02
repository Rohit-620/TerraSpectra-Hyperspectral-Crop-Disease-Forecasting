"""Data quality, radiometric integrity, and per-class parcel coverage audit."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.ndimage as ndi

INDIAN_PINES_CLASSES: Dict[int, str] = {
    1: "Alfalfa",
    2: "Corn-notill",
    3: "Corn-mintill",
    4: "Corn",
    5: "Grass-pasture",
    6: "Grass-trees",
    7: "Grass-pasture-mowed",
    8: "Hay-windrowed",
    9: "Oats",
    10: "Soybean-notill",
    11: "Soybean-mintill",
    12: "Soybean-clean",
    13: "Wheat",
    14: "Woods",
    15: "Buildings-Grass-Trees-Drives",
    16: "Stone-Steel-Towers",
}

SALINAS_CLASSES: Dict[int, str] = {
    1: "Brocoli_green_weeds_1",
    2: "Brocoli_green_weeds_2",
    3: "Fallow",
    4: "Fallow_rough_plow",
    5: "Fallow_smooth",
    6: "Stubble",
    7: "Celery",
    8: "Grapes_untrained",
    9: "Soil_vinyard_develop",
    10: "Corn_senesced_green_weeds",
    11: "Lettuce_romaine_4wk",
    12: "Lettuce_romaine_5wk",
    13: "Lettuce_romaine_6wk",
    14: "Lettuce_romaine_7wk",
    15: "Vinyard_untrained",
    16: "Vinyard_vertical_trellis",
}


def load_mat_array(path: str, expected_key: str | None = None) -> np.ndarray:
    """Load the primary data array from a MATLAB .mat file."""
    mat = sio.loadmat(path)
    if expected_key and expected_key in mat:
        return np.asarray(mat[expected_key])
    for key, val in mat.items():
        if not key.startswith("__"):
            return np.asarray(val)
    raise KeyError(f"No data array found in {path}")


def inspect_tensor_quality(arr: np.ndarray, name: str) -> Dict[str, Any]:
    """Compute shape, dtype, numerical health, and radiometric statistics."""
    arr_f = arr.astype(np.float64, copy=False)
    nan_count = int(np.isnan(arr_f).sum())
    inf_count = int(np.isinf(arr_f).sum())
    neg_count = int((arr_f < 0).sum())
    zero_count = int((arr_f == 0).sum())

    summary: Dict[str, Any] = {
        "name": name,
        "shape": [int(x) for x in arr.shape],
        "dtype": str(arr.dtype),
        "total_elements": int(arr.size),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "negative_count": neg_count,
        "zero_count": zero_count,
        "min": float(np.nanmin(arr_f)),
        "max": float(np.nanmax(arr_f)),
        "mean": round(float(np.nanmean(arr_f)), 4),
        "std": round(float(np.nanstd(arr_f)), 4),
    }

    if arr.ndim == 3 and neg_count > 0:
        band_neg = np.sum(arr_f < 0, axis=(0, 1))
        affected_bands = np.where(band_neg > 0)[0]
        summary["negative_band_indices_0based"] = [int(b) for b in affected_bands[:20]]
        summary["negative_affected_band_count"] = int(len(affected_bands))

    return summary


def audit_per_class_parcels(
    gt: np.ndarray, class_map: Dict[int, str], dataset_name: str
) -> pd.DataFrame:
    """Audit connected-component parcel counts per class (4- and 8-connectivity)."""
    struct_4 = ndi.generate_binary_structure(2, 1)
    struct_8 = ndi.generate_binary_structure(2, 2)
    labeled_total = int(np.sum(gt > 0))
    rows: List[Dict[str, Any]] = []

    for cls_id in sorted(class_map.keys()):
        mask = gt == cls_id
        px_count = int(np.sum(mask))
        _, n_parcels_4 = ndi.label(mask, structure=struct_4)
        lbl_8, n_parcels_8 = ndi.label(mask, structure=struct_8)

        parcel_sizes = [int(np.sum(lbl_8 == pid)) for pid in range(1, n_parcels_8 + 1)]
        largest_parcel = max(parcel_sizes) if parcel_sizes else 0
        smallest_parcel = min(parcel_sizes) if parcel_sizes else 0

        if n_parcels_8 >= 3:
            split_feasibility = "3-way Disjoint Parcel Split"
        elif n_parcels_8 == 2:
            split_feasibility = "2-parcel (needs spatial sub-block for 3-way)"
        else:
            split_feasibility = "Single-parcel (needs spatial strip sub-blocking)"

        rows.append({
            "dataset": dataset_name,
            "class_id": cls_id,
            "class_name": class_map[cls_id],
            "pixel_count": px_count,
            "pct_of_labeled": round((px_count / max(labeled_total, 1)) * 100.0, 2),
            "parcels_4conn": int(n_parcels_4),
            "parcels_8conn": int(n_parcels_8),
            "largest_parcel_px": largest_parcel,
            "smallest_parcel_px": smallest_parcel,
            "split_feasibility": split_feasibility,
        })

    return pd.DataFrame(rows)


def run_data_quality_audit(raw_dir: str) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Run full data quality and parcel coverage audit across Indian Pines and Salinas."""
    ip_raw = load_mat_array(os.path.join(raw_dir, "Indian_pines.mat"), "indian_pines")
    ip_corr = load_mat_array(
        os.path.join(raw_dir, "Indian_pines_corrected.mat"), "indian_pines_corrected"
    )
    ip_gt = load_mat_array(os.path.join(raw_dir, "Indian_pines_gt.mat"), "indian_pines_gt")
    sal_corr = load_mat_array(
        os.path.join(raw_dir, "Salinas_corrected.mat"), "salinas_corrected"
    )
    sal_gt = load_mat_array(os.path.join(raw_dir, "Salinas_gt.mat"), "salinas_gt")

    tensors = {
        "indian_pines_raw": inspect_tensor_quality(ip_raw, "Indian Pines Raw (220 bands)"),
        "indian_pines_corrected": inspect_tensor_quality(
            ip_corr, "Indian Pines Corrected (200 bands)"
        ),
        "indian_pines_gt": inspect_tensor_quality(ip_gt, "Indian Pines Ground Truth"),
        "salinas_corrected": inspect_tensor_quality(
            sal_corr, "Salinas Corrected (204 bands)"
        ),
        "salinas_gt": inspect_tensor_quality(sal_gt, "Salinas Ground Truth"),
    }

    ip_parcels = audit_per_class_parcels(ip_gt, INDIAN_PINES_CLASSES, "Indian Pines")
    sal_parcels = audit_per_class_parcels(sal_gt, SALINAS_CLASSES, "Salinas")

    ip_imbalance = round(
        float(ip_parcels["pixel_count"].max() / ip_parcels["pixel_count"].min()), 2
    )
    sal_imbalance = round(
        float(sal_parcels["pixel_count"].max() / sal_parcels["pixel_count"].min()), 2
    )

    audit_summary: Dict[str, Any] = {
        "tensors": tensors,
        "indian_pines_summary": {
            "labeled_pixels": int(np.sum(ip_gt > 0)),
            "background_pixels": int(np.sum(ip_gt == 0)),
            "num_classes": int(len(ip_parcels)),
            "class_imbalance_ratio": ip_imbalance,
            "total_8conn_per_class_parcels": int(ip_parcels["parcels_8conn"].sum()),
            "classes_with_ge_3_parcels": int((ip_parcels["parcels_8conn"] >= 3).sum()),
            "classes_needing_spatial_subblocking": ip_parcels[
                ip_parcels["parcels_8conn"] < 3
            ]["class_name"].tolist(),
        },
        "salinas_summary": {
            "labeled_pixels": int(np.sum(sal_gt > 0)),
            "background_pixels": int(np.sum(sal_gt == 0)),
            "num_classes": int(len(sal_parcels)),
            "class_imbalance_ratio": sal_imbalance,
            "total_8conn_per_class_parcels": int(sal_parcels["parcels_8conn"].sum()),
            "classes_with_ge_3_parcels": int((sal_parcels["parcels_8conn"] >= 3).sum()),
            "classes_needing_spatial_subblocking": sal_parcels[
                sal_parcels["parcels_8conn"] < 3
            ]["class_name"].tolist(),
        },
        "scientific_limitations": [
            "Single-date airborne AVIRIS acquisitions (Indian Pines: June 1992; Salinas: October 1998); no multi-temporal series.",
            "Ground-truth labels represent crop types, tillage regimes, and phenology/weed classes; no verified pathogen or disease ground truth.",
            "No embedded geospatial coordinate reference system (CRS) or latitude/longitude georeferencing in .mat files.",
            "Extreme class imbalance in Indian Pines (122.75:1 max/min pixel ratio) and single-parcel classes require spatial sub-block splitting to avoid missing classes during 3-way evaluation.",
        ],
    }

    return audit_summary, ip_parcels, sal_parcels


def save_audit_outputs(
    audit_summary: Dict[str, Any],
    ip_parcels: pd.DataFrame,
    sal_parcels: pd.DataFrame,
    proc_dir: str,
) -> Dict[str, str]:
    """Persist audit JSON and parcel-coverage CSVs to data/processed/."""
    os.makedirs(proc_dir, exist_ok=True)
    json_path = os.path.join(proc_dir, "data_quality_audit.json")
    ip_csv = os.path.join(proc_dir, "indian_pines_parcel_audit.csv")
    sal_csv = os.path.join(proc_dir, "salinas_parcel_audit.csv")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)
    ip_parcels.to_csv(ip_csv, index=False)
    sal_parcels.to_csv(sal_csv, index=False)

    return {"json": json_path, "indian_pines_csv": ip_csv, "salinas_csv": sal_csv}
