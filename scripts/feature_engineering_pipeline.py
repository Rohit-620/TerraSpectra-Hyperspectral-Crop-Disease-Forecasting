"""Run Day 13 leakage-free feature engineering & representation benchmark."""

from __future__ import annotations

import os
import sys
import tempfile
import time

os.environ["LOKY_MAX_CPU_COUNT"] = str(os.cpu_count() or 4)
os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib_cache")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, recall_score  # noqa: E402

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from terraspectra.features import (  # noqa: E402
    SpectralFeaturePipeline,
    TopKBandSelector,
)
from terraspectra.preprocessing import (  # noqa: E402
    SpectralPreprocessor,
    build_disjoint_parcel_splits,
    build_random_splits,
    extract_split_pixels,
    load_indian_pines,
    save_preprocessing_config,
)


def evaluate_representation(
    name: str,
    pipeline: SpectralFeaturePipeline,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> dict:
    """Fit feature pipeline strictly on training split and benchmark on validation split."""
    t0 = time.perf_counter()
    X_tr_feat = pipeline.fit_transform(X_train, y_train)
    fit_sec = time.perf_counter() - t0
    X_va_feat = pipeline.transform(X_val)

    clf = RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    clf.fit(X_tr_feat, y_train)
    preds = clf.predict(X_va_feat)

    oa = float(accuracy_score(y_val, preds))
    aa = float(recall_score(y_val, preds, average="macro", zero_division=0))
    kappa = float(cohen_kappa_score(y_val, preds))
    macro_f1 = float(f1_score(y_val, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_val, preds, average="weighted", zero_division=0))

    return {
        "representation": name,
        "mode": pipeline.mode,
        "band_selection_method": pipeline.band_selection_method if "topk" in pipeline.mode else "n/a",
        "num_features": int(X_tr_feat.shape[1]),
        "val_oa": round(oa, 4),
        "val_aa": round(aa, 4),
        "val_kappa": round(kappa, 4),
        "val_macro_f1": round(macro_f1, 4),
        "val_weighted_f1": round(weighted_f1, 4),
        "feature_fit_seconds": round(fit_sec, 3),
    }


def generate_feature_figure(
    split_dict: dict,
    gt: np.ndarray,
    pca_prep: SpectralPreprocessor,
    mi_selector: TopKBandSelector,
    wavelengths: np.ndarray,
    df_bench: pd.DataFrame,
    out_path: str,
) -> None:
    """Create 3-panel summary figure for Day 13 leakage-free feature engineering."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=200)

    # Panel A: 3-Way Disjoint Parcel + Sub-block Split Map
    ax = axes[0]
    split_vis = np.zeros(gt.shape, dtype=np.int32)
    split_vis[split_dict["train_mask"]] = 1
    split_vis[split_dict["val_mask"]] = 2
    split_vis[split_dict["test_mask"]] = 3
    cmap = plt.matplotlib.colors.ListedColormap(["#1e1e1e", "#2ecc71", "#f39c12", "#e74c3c"])
    ax.imshow(split_vis, cmap=cmap, interpolation="nearest")
    ax.set_title("(A) 3-Way Disjoint Parcel + Sub-Block Split\n(Green=Train, Orange=Val, Red=Test)", fontweight="bold")
    ax.axis("off")

    # Panel B: Train-Only PCA Variance & Mutual-Info Top-30 Bands
    ax = axes[1]
    cum_var = np.cumsum(pca_prep.pca_.explained_variance_ratio_) * 100.0
    ax.plot(np.arange(1, len(cum_var) + 1), cum_var, color="#2980b9", linewidth=2.2, label="PCA Cumulative Var (%)")
    ax.axhline(99.0, color="#7f8c8d", linestyle="--", linewidth=1.0, label="99% Variance Threshold")
    ax.set_xlabel("Principal Component Index (Fitted on Train Only)", fontweight="bold")
    ax.set_ylabel("Cumulative Explained Variance (%)", fontweight="bold")
    ax.set_title(f"(B) Train-Only PCA-30 Explained Variance ({cum_var[-1]:.2f}%)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel C: Validation Macro-F1 & OA across Feature Representations
    ax = axes[2]
    df_plot = df_bench.sort_values("val_macro_f1", ascending=True)
    y_pos = np.arange(len(df_plot))
    bar_h = 0.36
    ax.barh(y_pos - bar_h / 2, df_plot["val_oa"] * 100.0, height=bar_h, color="#3498db", label="Val OA (%)")
    ax.barh(y_pos + bar_h / 2, df_plot["val_macro_f1"] * 100.0, height=bar_h, color="#16a085", label="Val Macro-F1 (%)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["representation"], fontsize=8.5)
    ax.set_xlabel("Validation Score (%)", fontweight="bold")
    ax.set_title("(C) Representation Comparison (Disjoint Val, Balanced RF)", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.5)

    plt.suptitle(
        "TerraSpectra Day 13: Leakage-Free Feature Engineering & Representation Benchmark",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    raw_dir = os.path.join(BASE_DIR, "data", "raw")
    proc_dir = os.path.join(BASE_DIR, "data", "processed")
    model_prep_dir = os.path.join(BASE_DIR, "models", "preprocessing")
    fig_dir = os.path.join(BASE_DIR, "reports", "figures")
    os.makedirs(proc_dir, exist_ok=True)
    os.makedirs(model_prep_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    cube_refl, gt, wavelengths = load_indian_pines(raw_dir, proc_dir=proc_dir)

    disjoint_splits = build_disjoint_parcel_splits(
        gt, train_ratio=0.60, val_ratio=0.20, test_ratio=0.20, random_state=42
    )
    random_splits = build_random_splits(
        gt, train_ratio=0.60, val_ratio=0.20, test_ratio=0.20, random_state=42
    )

    # Save reusable disjoint split masks for Days 14-17
    np.savez_compressed(
        os.path.join(model_prep_dir, "disjoint_parcel_splits.npz"),
        train_mask=disjoint_splits["train_mask"],
        val_mask=disjoint_splits["val_mask"],
        test_mask=disjoint_splits["test_mask"],
        random_train_mask=random_splits["train_mask"],
        random_val_mask=random_splits["val_mask"],
        random_test_mask=random_splits["test_mask"],
    )

    data = extract_split_pixels(cube_refl, gt, disjoint_splits, zero_indexed=False)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]

    # Fit and persist leakage-free PCA-30 preprocessor strictly on disjoint training pixels
    pca_prep = SpectralPreprocessor(use_scaler=True, pca_components=30, random_state=42)
    pca_prep.fit(X_train)
    pca_prep.save(os.path.join(model_prep_dir, "pca30_preprocessor.joblib"))

    # Benchmark candidate feature representations strictly on Train -> Val
    candidates = [
        ("Raw 200 Bands", SpectralFeaturePipeline("raw_200", wavelengths=wavelengths)),
        ("PCA-30 (Train-Only)", SpectralFeaturePipeline("pca_30", wavelengths=wavelengths, pca_components=30)),
        (
            "Top-30 Bands (MI)",
            SpectralFeaturePipeline("topk_30", wavelengths=wavelengths, top_k=30, band_selection_method="mutual_info"),
        ),
        (
            "Top-30 Bands (RF Gini)",
            SpectralFeaturePipeline("topk_30", wavelengths=wavelengths, top_k=30, band_selection_method="rf_importance"),
        ),
        (
            "Top-30 Bands (Hybrid)",
            SpectralFeaturePipeline("topk_30", wavelengths=wavelengths, top_k=30, band_selection_method="hybrid"),
        ),
        ("Biophysical Indices (10)", SpectralFeaturePipeline("indices_10", wavelengths=wavelengths)),
        (
            "Top-30 (Hybrid) + Indices (40)",
            SpectralFeaturePipeline(
                "topk_plus_indices", wavelengths=wavelengths, top_k=30, band_selection_method="hybrid"
            ),
        ),
        ("Raw 200 + Indices (210)", SpectralFeaturePipeline("raw_plus_indices", wavelengths=wavelengths)),
    ]

    results = []
    fitted_pipelines = {}
    for label, pipe in candidates:
        res = evaluate_representation(label, pipe, X_train, y_train, X_val, y_val)
        results.append(res)
        fitted_pipelines[label] = pipe

    df_bench = pd.DataFrame(results).sort_values(
        by=["val_macro_f1", "val_oa"], ascending=False
    ).reset_index(drop=True)
    bench_csv = os.path.join(proc_dir, "feature_representation_comparison.csv")
    df_bench.to_csv(bench_csv, index=False)

    best_label = df_bench.iloc[0]["representation"]
    best_pipe = fitted_pipelines[best_label]
    best_pipe.save(os.path.join(model_prep_dir, "best_feature_pipeline.joblib"))

    mi_selector = TopKBandSelector(k=30, method="mutual_info", wavelengths=wavelengths, random_state=42)
    mi_selector.fit(X_train, y_train)

    config_payload = {
        "dataset": "Indian Pines Corrected (145x145x200)",
        "radiometric_scaling": "DN / 10000.0 clipped to [0.0, 1.0]",
        "disjoint_parcel_split_summary": disjoint_splits["summary"],
        "disjoint_per_class_counts": disjoint_splits["per_class_report"],
        "random_split_summary": random_splits["summary"],
        "pca30_train_only_config": pca_prep.to_config_dict(),
        "mi_top30_selected_indices": [int(i) for i in mi_selector.selected_indices_],
        "mi_top30_selected_wavelengths_nm": [round(float(w), 2) for w in mi_selector.selected_wavelengths_],
        "best_validation_representation": best_label,
        "best_feature_pipeline_config": best_pipe.to_config_dict(),
        "representation_benchmark": results,
    }
    cfg_path = os.path.join(proc_dir, "preprocessing_config.json")
    save_preprocessing_config(config_payload, cfg_path)

    fig_path = os.path.join(fig_dir, "feature_representation_comparison.png")
    generate_feature_figure(
        disjoint_splits, gt, pca_prep, mi_selector, wavelengths, df_bench, fig_path
    )

    print("=== TerraSpectra Day 13 Feature Engineering Summary ===")
    print("Disjoint Split Summary:", disjoint_splits["summary"])
    print("\nFeature Representation Comparison (Disjoint Val Split):")
    print(df_bench.to_string(index=False))
    print(f"\nBest Val Representation: {best_label}")
    print(f"Saved config: {cfg_path}")
    print(f"Saved bench:  {bench_csv}")
    print(f"Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
