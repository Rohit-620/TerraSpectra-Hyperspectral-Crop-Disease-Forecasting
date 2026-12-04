"""Run Day 14 leakage-free baseline ML training, evaluation, and model persistence."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from typing import Any, Dict, List

os.environ["LOKY_MAX_CPU_COUNT"] = str(os.cpu_count() or 4)
os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib_cache")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from terraspectra.baselines import (  # noqa: E402
    build_baseline_classifiers,
    save_baseline_artifacts,
    train_and_evaluate_baselines,
)
from terraspectra.data_audit import INDIAN_PINES_CLASSES  # noqa: E402
from terraspectra.preprocessing import (  # noqa: E402
    build_disjoint_parcel_splits,
    build_random_splits,
    extract_split_pixels,
    load_indian_pines,
)


def load_or_build_splits(gt: np.ndarray, npz_path: str) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Load canonical Day 13 3-way splits if present, otherwise build deterministically."""
    if os.path.exists(npz_path):
        z = np.load(npz_path)
        disjoint = {
            "split_name": "disjoint_parcel_3way",
            "train_mask": z["train_mask"].astype(bool),
            "val_mask": z["val_mask"].astype(bool),
            "test_mask": z["test_mask"].astype(bool),
        }
        random_sp = {
            "split_name": "random_stratified_3way",
            "train_mask": z["random_train_mask"].astype(bool),
            "val_mask": z["random_val_mask"].astype(bool),
            "test_mask": z["random_test_mask"].astype(bool),
        }
        return disjoint, random_sp

    disjoint = build_disjoint_parcel_splits(
        gt, train_ratio=0.60, val_ratio=0.20, test_ratio=0.20, random_state=42
    )
    random_sp = build_random_splits(
        gt, train_ratio=0.60, val_ratio=0.20, test_ratio=0.20, random_state=42
    )
    return disjoint, random_sp


def build_summary_dataframe(
    disjoint_out: Dict[str, Any],
    random_out: Dict[str, Any],
) -> pd.DataFrame:
    """Flatten train/val/test metrics across both split regimes into a clean DataFrame."""
    rows: List[Dict[str, Any]] = []
    for split_label, run_out in (
        ("disjoint_parcel", disjoint_out),
        ("random_stratified", random_out),
    ):
        for model_key, res in run_out["results"].items():
            rows.append({
                "split_regime": split_label,
                "model_key": model_key,
                "display_name": res["display_name"],
                "feature_mode": run_out["feature_mode"],
                "train_oa": res["train"]["overall_accuracy_oa"],
                "train_macro_f1": res["train"]["macro_f1"],
                "val_oa": res["val"]["overall_accuracy_oa"],
                "val_aa": res["val"]["average_accuracy_aa"],
                "val_kappa": res["val"]["cohens_kappa"],
                "val_macro_f1": res["val"]["macro_f1"],
                "val_weighted_f1": res["val"]["weighted_f1"],
                "test_oa": res["test"]["overall_accuracy_oa"],
                "test_aa": res["test"]["average_accuracy_aa"],
                "test_kappa": res["test"]["cohens_kappa"],
                "test_macro_f1": res["test"]["macro_f1"],
                "test_weighted_f1": res["test"]["weighted_f1"],
                "fit_time_seconds": res["fit_time_seconds"],
                "test_ms_per_sample": res["test"]["inference_ms_per_sample"],
            })
    return pd.DataFrame(rows)


def generate_benchmark_figure(
    df_bench: pd.DataFrame,
    disjoint_out: Dict[str, Any],
    out_path: str,
) -> None:
    """Create 3-panel summary figure for Day 14 baseline ML evaluation."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.0), dpi=200)

    df_disj = df_bench[df_bench["split_regime"] == "disjoint_parcel"].sort_values(
        "val_macro_f1", ascending=True
    )
    order_keys = df_disj["model_key"].tolist()
    labels = df_disj["display_name"].tolist()
    df_rand = df_bench[df_bench["split_regime"] == "random_stratified"].set_index("model_key").loc[order_keys]

    y_pos = np.arange(len(order_keys))
    bar_h = 0.36

    # Panel A: Leakage Cliff (Random Split Test vs Disjoint Parcel Test Macro-F1)
    ax = axes[0]
    ax.barh(y_pos - bar_h / 2, df_rand["test_macro_f1"] * 100.0, height=bar_h, color="#95a5a6", label="Random Test Macro-F1")
    ax.barh(y_pos + bar_h / 2, df_disj["test_macro_f1"] * 100.0, height=bar_h, color="#16a085", label="Disjoint Test Macro-F1")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Macro-F1 (%)", fontweight="bold")
    ax.set_title("(A) Spatial Leakage Cliff: Random vs. Disjoint Test", fontweight="bold")
    ax.set_xlim(0, 105)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel B: Disjoint Parcel Train vs Val vs Test Macro-F1
    ax = axes[1]
    h3 = 0.25
    ax.barh(y_pos - h3, df_disj["train_macro_f1"] * 100.0, height=h3, color="#2980b9", label="Train")
    ax.barh(y_pos, df_disj["val_macro_f1"] * 100.0, height=h3, color="#f39c12", label="Val")
    ax.barh(y_pos + h3, df_disj["test_macro_f1"] * 100.0, height=h3, color="#e74c3c", label="Test")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Macro-F1 (%)", fontweight="bold")
    ax.set_title("(B) Disjoint Parcel Generalization (Train / Val / Test)", fontweight="bold")
    ax.set_xlim(0, 108)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel C: Class-Imbalance Effect on Minority & Challenging Classes (Disjoint Test F1)
    ax = axes[2]
    focus_classes = ["Oats", "Grass-pasture-mowed", "Alfalfa", "Stone-Steel-Towers", "Corn", "Corn-mintill"]
    rf_bal = disjoint_out["results"]["random_forest_balanced"]["test"]["per_class_metrics"]
    rf_unw = disjoint_out["results"]["random_forest_unweighted"]["test"]["per_class_metrics"]
    best_key = disjoint_out["best_val_model_key"]
    third_key = (
        "extra_trees_balanced"
        if best_key in ("random_forest_balanced", "random_forest_unweighted")
        else best_key
    )
    third_pc = disjoint_out["results"][third_key]["test"]["per_class_metrics"]
    third_name = disjoint_out["results"][third_key]["display_name"]

    x_c = np.arange(len(focus_classes))
    w3 = 0.26
    ax.bar(
        x_c - w3,
        [rf_unw[c]["f1_score"] * 100.0 for c in focus_classes],
        width=w3,
        color="#7f8c8d",
        label="RF (Unweighted)",
    )
    ax.bar(x_c, [rf_bal[c]["f1_score"] * 100.0 for c in focus_classes], width=w3, color="#2ecc71", label="RF (Balanced)")
    ax.bar(x_c + w3, [third_pc[c]["f1_score"] * 100.0 for c in focus_classes], width=w3, color="#8e44ad", label=third_name)
    ax.set_xticks(x_c)
    ax.set_xticklabels(focus_classes, rotation=22, ha="right", fontsize=8.0)
    ax.set_ylabel("Disjoint Test F1 (%)", fontweight="bold")
    ax.set_title("(C) Minority & Hard-Class F1 (Imbalance 122.75:1)", fontweight="bold")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=8.0)

    plt.suptitle(
        "TerraSpectra Day 14: Baseline ML Benchmarks & Model Persistence (Indian Pines, 16 Classes)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    raw_dir = os.path.join(BASE_DIR, "data", "raw")
    proc_dir = os.path.join(BASE_DIR, "data", "processed")
    prep_dir = os.path.join(BASE_DIR, "models", "preprocessing")
    baselines_dir = os.path.join(BASE_DIR, "models", "baselines")
    fig_dir = os.path.join(BASE_DIR, "reports", "figures")

    cube_refl, gt, wavelengths = load_indian_pines(raw_dir, proc_dir=proc_dir)
    npz_path = os.path.join(prep_dir, "disjoint_parcel_splits.npz")
    disjoint_splits, random_splits = load_or_build_splits(gt, npz_path)

    disjoint_data = extract_split_pixels(cube_refl, gt, disjoint_splits, zero_indexed=False)
    random_data = extract_split_pixels(cube_refl, gt, random_splits, zero_indexed=False)
    class_ids = sorted(INDIAN_PINES_CLASSES.keys())

    classifiers = build_baseline_classifiers(random_state=42, include_unweighted_rf=True)

    print("Training leakage-free baselines on Disjoint Parcel Split (raw_plus_indices)...")
    disjoint_out = train_and_evaluate_baselines(
        split_data=disjoint_data,
        wavelengths=wavelengths,
        feature_mode="raw_plus_indices",
        classifiers=classifiers,
        class_ids=class_ids,
        class_names=INDIAN_PINES_CLASSES,
        random_state=42,
    )

    print("Training leakage-reference baselines on Random Stratified Split (raw_plus_indices)...")
    random_out = train_and_evaluate_baselines(
        split_data=random_data,
        wavelengths=wavelengths,
        feature_mode="raw_plus_indices",
        classifiers=classifiers,
        class_ids=class_ids,
        class_names=INDIAN_PINES_CLASSES,
        random_state=42,
    )

    metadata_path = save_baseline_artifacts(
        run_output=disjoint_out,
        output_dir=baselines_dir,
        split_name="disjoint_parcel_3way",
        dataset_name="Indian Pines Corrected (145x145x200)",
    )

    df_bench = build_summary_dataframe(disjoint_out, random_out)
    csv_path = os.path.join(proc_dir, "baseline_ml_benchmark.csv")
    df_bench.to_csv(csv_path, index=False)

    json_payload = {
        "dataset": "Indian Pines Corrected (145x145x200)",
        "feature_mode": disjoint_out["feature_mode"],
        "class_ids": disjoint_out["class_ids"],
        "class_names": disjoint_out["class_names"],
        "best_disjoint_val_model_key": disjoint_out["best_val_model_key"],
        "disjoint_parcel": disjoint_out["results"],
        "random_stratified": random_out["results"],
    }
    json_path = os.path.join(proc_dir, "baseline_ml_benchmark.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2)

    fig_path = os.path.join(fig_dir, "baseline_ml_benchmark.png")
    generate_benchmark_figure(df_bench, disjoint_out, fig_path)

    print("\n=== TerraSpectra Day 14 Baseline ML Summary ===")
    print(df_bench[[
        "split_regime",
        "display_name",
        "val_oa",
        "val_macro_f1",
        "test_oa",
        "test_aa",
        "test_kappa",
        "test_macro_f1",
        "test_weighted_f1",
    ]].to_string(index=False))
    print(f"\nBest Disjoint Val Baseline: {disjoint_out['best_val_model_key']}")
    print(f"Saved model metadata: {metadata_path}")
    print(f"Saved benchmark CSV:  {csv_path}")
    print(f"Saved benchmark JSON: {json_path}")
    print(f"Saved figure:         {fig_path}")


if __name__ == "__main__":
    main()
