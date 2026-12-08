"""Run unified cross-paradigm evaluation, generalization audit, and model selection."""

from __future__ import annotations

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
from terraspectra.evaluation import (  # noqa: E402
    evaluate_all_saved_models,
    save_evaluation_outputs,
    select_production_model,
)
from terraspectra.preprocessing import build_disjoint_parcel_splits, load_indian_pines  # noqa: E402


def load_disjoint_splits(gt: np.ndarray, npz_path: str) -> Dict[str, Any]:
    """Load canonical 3-way disjoint parcel splits if present."""
    if os.path.exists(npz_path):
        z = np.load(npz_path)
        return {
            "split_name": "disjoint_parcel_3way",
            "train_mask": z["train_mask"].astype(bool),
            "val_mask": z["val_mask"].astype(bool),
            "test_mask": z["test_mask"].astype(bool),
        }
    return build_disjoint_parcel_splits(gt, 0.60, 0.20, 0.20, random_state=42)


def generate_generalization_audit_figure(
    eval_output: Dict[str, Any],
    manifest: Dict[str, Any],
    out_path: str,
) -> None:
    """Create 3-panel generalization gap, spatial leakage, and per-class F1 heatmap figure."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df = pd.DataFrame(manifest["leaderboard"]).sort_values("test_macro_f1", ascending=True)

    fig, axes = plt.subplots(1, 3, figsize=(22.0, 7.2), dpi=200)
    y_pos = np.arange(len(df))
    labels = df["display_name"].tolist()

    # Panel A: Disjoint Parcel Train vs Val vs Test Macro-F1 (Generalization Gap)
    ax = axes[0]
    h3 = 0.26
    ax.barh(y_pos - h3, df["train_macro_f1"] * 100.0, height=h3, color="#2980b9", label="Train Macro-F1")
    ax.barh(y_pos, df["val_macro_f1"] * 100.0, height=h3, color="#f39c12", label="Val Macro-F1")
    ax.barh(y_pos + h3, df["test_macro_f1"] * 100.0, height=h3, color="#16a085", label="Disjoint Test Macro-F1")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.set_xlabel("Macro-F1 (%)", fontweight="bold")
    ax.set_title("(A) Train / Val / Disjoint-Test Generalization Gap", fontweight="bold")
    ax.set_xlim(0, 108)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.0)

    # Panel B: Random Stratified vs Disjoint Parcel Test Macro-F1 (Spatial Leakage Cliff)
    ax = axes[1]
    bar_h = 0.36
    rand_vals = df["random_test_macro_f1"].fillna(0.0) * 100.0
    disj_vals = df["test_macro_f1"] * 100.0
    ax.barh(y_pos - bar_h / 2, rand_vals, height=bar_h, color="#95a5a6", label="Random Split Test Macro-F1")
    ax.barh(y_pos + bar_h / 2, disj_vals, height=bar_h, color="#e74c3c", label="Disjoint Parcel Test Macro-F1")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.set_xlabel("Test Macro-F1 (%)", fontweight="bold")
    ax.set_title("(B) Spatial Autocorrelation Leakage Audit", fontweight="bold")
    ax.set_xlim(0, 108)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.0)

    # Panel C: Per-Class Disjoint Test F1 Heatmap across Representative Models
    ax = axes[2]
    rep_keys: List[str] = [
        manifest["selected_model"]["model_key"],
        manifest["fallback_model"]["model_key"],
    ]
    for candidate in (
        "random_forest_balanced",
        "svm_rbf_balanced",
        "spectral_1dcnn_unweighted",
        "spectral_1dcnn_balanced",
        "spatial_2dcnn_balanced",
        "hybridsn_balanced",
        "spectral_former_balanced",
    ):
        if candidate in eval_output["models"] and candidate not in rep_keys:
            rep_keys.append(candidate)

    class_names_ordered = [INDIAN_PINES_CLASSES[cid] for cid in eval_output["class_ids"]]
    heat = np.zeros((len(class_names_ordered), len(rep_keys)), dtype=np.float32)
    short_names: List[str] = []
    for col_i, mk in enumerate(rep_keys):
        disp = eval_output["models"][mk]["display_name"]
        short_names.append(disp.replace(" (Weighted)", "").replace(" (Balanced)", " (Bal)"))
        pc = eval_output["models"][mk]["test"]["per_class_metrics"]
        for row_i, cname in enumerate(class_names_ordered):
            heat[row_i, col_i] = float(pc[cname]["f1_score"]) * 100.0

    im = ax.imshow(heat, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=100.0)
    ax.set_xticks(np.arange(len(rep_keys)))
    ax.set_xticklabels(short_names, rotation=32, ha="right", fontsize=7.5)
    ax.set_yticks(np.arange(len(class_names_ordered)))
    ax.set_yticklabels(class_names_ordered, fontsize=7.5)
    ax.set_title("(C) Disjoint Test Per-Class F1 (%) by Model", fontweight="bold")
    for r in range(heat.shape[0]):
        for c in range(heat.shape[1]):
            val = heat[r, c]
            txt_color = "white" if val >= 58.0 else "#1a1a1a"
            ax.text(c, r, f"{val:.0f}", ha="center", va="center", fontsize=6.5, color=txt_color)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, label="F1 (%)")

    plt.suptitle(
        "TerraSpectra: Unified 13-Model Generalization & Spatial Leakage Audit (Indian Pines)",
        fontsize=13.5,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_selected_model_figure(
    eval_output: Dict[str, Any],
    manifest: Dict[str, Any],
    out_path: str,
) -> None:
    """Plot 16x16 confusion matrix and per-class Precision/Recall/F1 for selected model."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sel_key = manifest["selected_model"]["model_key"]
    sel_rec = eval_output["models"][sel_key]
    test_res = sel_rec["test"]

    class_names_ordered = [INDIAN_PINES_CLASSES[cid] for cid in eval_output["class_ids"]]
    cm = np.asarray(test_res["confusion_matrix"], dtype=np.float64)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    cm_norm = (cm / row_sums) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(18.5, 7.5), dpi=200, gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Row-normalized 16x16 confusion matrix
    ax = axes[0]
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=100.0)
    ax.set_xticks(np.arange(len(class_names_ordered)))
    ax.set_yticks(np.arange(len(class_names_ordered)))
    ax.set_xticklabels(class_names_ordered, rotation=45, ha="right", fontsize=7.5)
    ax.set_yticklabels(class_names_ordered, fontsize=7.5)
    ax.set_xlabel("Predicted Class", fontweight="bold")
    ax.set_ylabel("True Class", fontweight="bold")
    ax.set_title(
        f"(A) {sel_rec['display_name']} — Disjoint Test Confusion Matrix (%)",
        fontweight="bold",
    )
    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            pct = cm_norm[i, j]
            if pct >= 5.0 or i == j:
                txt_c = "white" if pct >= 52.0 else "#1a1a1a"
                ax.text(j, i, f"{pct:.0f}", ha="center", va="center", fontsize=6.5, color=txt_c)
    fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03, label="Row-Normalized Recall (%)")

    # Panel B: Per-class Precision, Recall, and F1
    ax = axes[1]
    pc = test_res["per_class_metrics"]
    y_pos = np.arange(len(class_names_ordered))
    h3 = 0.27
    prec = [pc[c]["precision"] * 100.0 for c in class_names_ordered]
    rec = [pc[c]["recall"] * 100.0 for c in class_names_ordered]
    f1s = [pc[c]["f1_score"] * 100.0 for c in class_names_ordered]

    ax.barh(y_pos - h3, prec, height=h3, color="#2980b9", label="Precision")
    ax.barh(y_pos, rec, height=h3, color="#27ae60", label="Recall")
    ax.barh(y_pos + h3, f1s, height=h3, color="#f39c12", label="F1-Score")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [f"{c} (n={pc[c]['support']})" for c in class_names_ordered],
        fontsize=7.8,
    )
    ax.invert_yaxis()
    ax.set_xlabel("Score (%)", fontweight="bold")
    ax.set_title(
        f"(B) Per-Class Disjoint Test Report (OA={test_res['overall_accuracy_oa']*100:.1f}%, "
        f"Macro-F1={test_res['macro_f1']*100:.1f}%)",
        fontweight="bold",
    )
    ax.set_xlim(0, 108)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.5)

    plt.suptitle(
        f"TerraSpectra Selected Production Model Audit: {sel_rec['display_name']}",
        fontsize=13.5,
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
    cnn_dir = os.path.join(BASE_DIR, "models", "cnn")
    dl_dir = os.path.join(BASE_DIR, "models", "dl")
    fig_dir = os.path.join(BASE_DIR, "reports", "figures")

    cube_refl, gt, _ = load_indian_pines(raw_dir, proc_dir=proc_dir)
    disjoint_splits = load_disjoint_splits(
        gt, os.path.join(prep_dir, "disjoint_parcel_splits.npz")
    )

    bench_paths = [
        os.path.join(proc_dir, "baseline_ml_benchmark.json"),
        os.path.join(proc_dir, "cnn_benchmark.json"),
        os.path.join(proc_dir, "dl_benchmark.json"),
    ]

    print("Running live unified evaluation across all saved ML, CNN, and DL artifacts...", flush=True)
    eval_output = evaluate_all_saved_models(
        cube_refl=cube_refl,
        gt=gt,
        disjoint_splits=disjoint_splits,
        baselines_dir=baselines_dir,
        cnn_dir=cnn_dir,
        dl_dir=dl_dir,
        benchmark_json_paths=bench_paths,
        class_ids=sorted(INDIAN_PINES_CLASSES.keys()),
        class_names=INDIAN_PINES_CLASSES,
    )

    manifest = select_production_model(eval_output)
    saved = save_evaluation_outputs(
        eval_output=eval_output,
        manifest=manifest,
        proc_dir=proc_dir,
        selected_model_path=os.path.join(BASE_DIR, "models", "selected_model.json"),
    )

    audit_fig = os.path.join(fig_dir, "unified_model_generalization_audit.png")
    cm_fig = os.path.join(fig_dir, "selected_model_confusion_matrix.png")
    generate_generalization_audit_figure(eval_output, manifest, audit_fig)
    generate_selected_model_figure(eval_output, manifest, cm_fig)

    df_board = pd.DataFrame(manifest["leaderboard"])
    print("\n=== TerraSpectra Unified Disjoint Parcel Leaderboard ===")
    print(
        df_board[[
            "display_name",
            "paradigm",
            "single_spectrum_compatible",
            "val_macro_f1",
            "test_oa",
            "test_aa",
            "test_kappa",
            "test_macro_f1",
            "val_to_test_f1_gap",
            "random_to_disjoint_f1_leakage_gap",
        ]].to_string(index=False)
    )
    print(f"\nSelected Production Model: {manifest['selected_model']['model_key']} "
          f"({manifest['selected_model']['display_name']})")
    print(f"Fallback Model:            {manifest['fallback_model']['model_key']} "
          f"({manifest['fallback_model']['display_name']})")
    print(f"Saved selection manifest:  {saved['selected_model']}")
    print(f"Saved evaluation CSV:      {saved['csv']}")
    print(f"Saved evaluation JSON:     {saved['json']}")
    print(f"Saved figures:             {audit_fig} & {cm_fig}")


if __name__ == "__main__":
    main()
