"""Run leakage-free 1D & 2D CNN training, validation checkpointing, evaluation, and persistence."""

from __future__ import annotations

import argparse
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

from terraspectra.data_audit import INDIAN_PINES_CLASSES  # noqa: E402
from terraspectra.models import (  # noqa: E402
    save_cnn_artifacts,
    train_and_evaluate_cnn_suite,
)
from terraspectra.preprocessing import (  # noqa: E402
    build_disjoint_parcel_splits,
    build_random_splits,
    load_indian_pines,
)


def load_or_build_splits(gt: np.ndarray, npz_path: str) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Load canonical 3-way splits if present, otherwise build deterministically."""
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
    """Flatten train/val/test CNN metrics across both split regimes into a DataFrame."""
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
                "architecture": res["architecture"],
                "input_type": res["input_type"],
                "class_weight_mode": res["class_weight_mode"],
                "parameter_count": res["parameter_count"],
                "best_epoch": res["best_epoch"],
                "epochs": res["epochs"],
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


def generate_cnn_figure(
    df_bench: pd.DataFrame,
    disjoint_out: Dict[str, Any],
    out_path: str,
) -> None:
    """Create 3-panel summary figure for 1D & 2D CNN training and evaluation."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.0), dpi=200)

    # Panel A: Validation Macro-F1 Learning Curves & Best-Val Checkpoints (Disjoint Parcel)
    ax = axes[0]
    curve_specs = [
        ("spectral_1dcnn_balanced", "1D-CNN (Weighted)", "#16a085", "-"),
        ("spatial_2dcnn_balanced", "2D-CNN (Weighted)", "#2980b9", "-"),
        ("spectral_1dcnn_unweighted", "1D-CNN (Unweighted)", "#16a085", "--"),
        ("spatial_2dcnn_unweighted", "2D-CNN (Unweighted)", "#2980b9", "--"),
    ]
    for key, label, color, ls in curve_specs:
        if key not in disjoint_out["results"]:
            continue
        res = disjoint_out["results"][key]
        hist = res["history"]
        epochs = hist["epoch"]
        val_f1 = [v * 100.0 for v in hist["val_macro_f1"]]
        ax.plot(
            epochs,
            val_f1,
            label=f"{label} (best ep {res['best_epoch']})",
            color=color,
            linestyle=ls,
            linewidth=2.0,
        )
        best_idx = res["best_epoch"] - 1
        ax.scatter([epochs[best_idx]], [val_f1[best_idx]], color=color, edgecolor="black", zorder=5, s=45)

    ax.set_xlabel("Epoch", fontweight="bold")
    ax.set_ylabel("Validation Macro-F1 (%)", fontweight="bold")
    ax.set_title("(A) Disjoint Parcel Val Macro-F1 & Checkpoints", fontweight="bold")
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.0)

    # Panel B: Spatial Leakage Cliff (Random Test vs Disjoint Test Macro-F1)
    ax = axes[1]
    df_disj = df_bench[df_bench["split_regime"] == "disjoint_parcel"].sort_values(
        "val_macro_f1", ascending=True
    )
    order_keys = df_disj["model_key"].tolist()
    labels = df_disj["display_name"].tolist()
    df_rand = (
        df_bench[df_bench["split_regime"] == "random_stratified"]
        .set_index("model_key")
        .loc[order_keys]
    )

    y_pos = np.arange(len(order_keys))
    bar_h = 0.36
    ax.barh(
        y_pos - bar_h / 2,
        df_rand["test_macro_f1"] * 100.0,
        height=bar_h,
        color="#95a5a6",
        label="Random Test Macro-F1",
    )
    ax.barh(
        y_pos + bar_h / 2,
        df_disj["test_macro_f1"] * 100.0,
        height=bar_h,
        color="#e67e22",
        label="Disjoint Test Macro-F1",
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Test Macro-F1 (%)", fontweight="bold")
    ax.set_title("(B) Spatial Leakage Cliff: Random vs. Disjoint Test", fontweight="bold")
    ax.set_xlim(0, 108)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel C: Class-Imbalance Effect on Minority & Hard Classes (Disjoint Test F1)
    ax = axes[2]
    focus_classes = [
        "Oats",
        "Grass-pasture-mowed",
        "Alfalfa",
        "Stone-Steel-Towers",
        "Corn",
        "Corn-mintill",
    ]
    c1_bal = disjoint_out["results"]["spectral_1dcnn_balanced"]["test"]["per_class_metrics"]
    c1_unw = disjoint_out["results"]["spectral_1dcnn_unweighted"]["test"]["per_class_metrics"]
    c2_bal = disjoint_out["results"]["spatial_2dcnn_balanced"]["test"]["per_class_metrics"]

    x_c = np.arange(len(focus_classes))
    w3 = 0.26
    ax.bar(
        x_c - w3,
        [c1_unw[c]["f1_score"] * 100.0 for c in focus_classes],
        width=w3,
        color="#7f8c8d",
        label="1D-CNN (Unweighted)",
    )
    ax.bar(
        x_c,
        [c1_bal[c]["f1_score"] * 100.0 for c in focus_classes],
        width=w3,
        color="#16a085",
        label="1D-CNN (Weighted)",
    )
    ax.bar(
        x_c + w3,
        [c2_bal[c]["f1_score"] * 100.0 for c in focus_classes],
        width=w3,
        color="#2980b9",
        label="2D-CNN (Weighted)",
    )
    ax.set_xticks(x_c)
    ax.set_xticklabels(focus_classes, rotation=22, ha="right", fontsize=8.0)
    ax.set_ylabel("Disjoint Test F1 (%)", fontweight="bold")
    ax.set_title("(C) Minority & Hard-Class F1 (Imbalance 122.75:1)", fontweight="bold")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=8.0)

    plt.suptitle(
        "TerraSpectra: Leakage-Free 1D & 2D CNN Benchmarks (Indian Pines, 16 Classes)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate leakage-free 1D & 2D CNNs.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patch-size", type=int, default=9)
    parser.add_argument("--pca-components", type=int, default=30)
    parser.add_argument("--weighted-mode", type=str, default="balanced", choices=["balanced", "sqrt_balanced"])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    raw_dir = os.path.join(BASE_DIR, "data", "raw")
    proc_dir = os.path.join(BASE_DIR, "data", "processed")
    prep_dir = os.path.join(BASE_DIR, "models", "preprocessing")
    cnn_dir = os.path.join(BASE_DIR, "models", "cnn")
    fig_dir = os.path.join(BASE_DIR, "reports", "figures")

    cube_refl, gt, _ = load_indian_pines(raw_dir, proc_dir=proc_dir)
    npz_path = os.path.join(prep_dir, "disjoint_parcel_splits.npz")
    disjoint_splits, random_splits = load_or_build_splits(gt, npz_path)
    class_ids = sorted(INDIAN_PINES_CLASSES.keys())

    print(
        f"Training leakage-free 1D & 2D CNNs on Disjoint Parcel Split "
        f"(epochs={args.epochs}, weighted_mode={args.weighted_mode})..."
    )
    disjoint_out = train_and_evaluate_cnn_suite(
        cube_refl=cube_refl,
        gt=gt,
        split_dict=disjoint_splits,
        patch_size=args.patch_size,
        pca_components=args.pca_components,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        weighted_mode=args.weighted_mode,
        include_unweighted=True,
        class_ids=class_ids,
        class_names=INDIAN_PINES_CLASSES,
        random_state=args.seed,
        verbose=True,
    )

    print("Training leakage-reference 1D & 2D CNNs on Random Stratified Split...", flush=True)
    random_out = train_and_evaluate_cnn_suite(
        cube_refl=cube_refl,
        gt=gt,
        split_dict=random_splits,
        patch_size=args.patch_size,
        pca_components=args.pca_components,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        weighted_mode=args.weighted_mode,
        include_unweighted=True,
        class_ids=class_ids,
        class_names=INDIAN_PINES_CLASSES,
        random_state=args.seed,
        verbose=True,
    )

    metadata_path = save_cnn_artifacts(
        run_output=disjoint_out,
        output_dir=cnn_dir,
        split_name="disjoint_parcel_3way",
        dataset_name="Indian Pines Corrected (145x145x200)",
    )

    df_bench = build_summary_dataframe(disjoint_out, random_out)
    csv_path = os.path.join(proc_dir, "cnn_benchmark.csv")
    df_bench.to_csv(csv_path, index=False)

    json_payload = {
        "dataset": "Indian Pines Corrected (145x145x200)",
        "patch_size": disjoint_out["patch_size"],
        "pca_components": disjoint_out["pca_components"],
        "pca_explained_variance_sum_disjoint": disjoint_out["pca_explained_variance_sum"],
        "pca_explained_variance_sum_random": random_out["pca_explained_variance_sum"],
        "class_ids": disjoint_out["class_ids"],
        "class_names": disjoint_out["class_names"],
        "best_disjoint_val_model_key": disjoint_out["best_val_model_key"],
        "disjoint_parcel": disjoint_out["results"],
        "random_stratified": random_out["results"],
    }
    json_path = os.path.join(proc_dir, "cnn_benchmark.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2)

    fig_path = os.path.join(fig_dir, "cnn_training_and_benchmark.png")
    generate_cnn_figure(df_bench, disjoint_out, fig_path)

    print("\n=== TerraSpectra 1D & 2D CNN Summary ===")
    print(
        df_bench[[
            "split_regime",
            "display_name",
            "best_epoch",
            "val_oa",
            "val_macro_f1",
            "test_oa",
            "test_aa",
            "test_kappa",
            "test_macro_f1",
            "test_weighted_f1",
        ]].to_string(index=False)
    )
    print(f"\nBest Disjoint Val CNN: {disjoint_out['best_val_model_key']}")
    print(f"Saved CNN metadata:    {metadata_path}")
    print(f"Saved benchmark CSV:   {csv_path}")
    print(f"Saved benchmark JSON:  {json_path}")
    print(f"Saved figure:          {fig_path}")


if __name__ == "__main__":
    main()
