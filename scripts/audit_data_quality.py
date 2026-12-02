"""Run data quality and parcel coverage audit on raw AVIRIS datasets."""

import os
import sys
import tempfile

os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from terraspectra.data_audit import run_data_quality_audit, save_audit_outputs  # noqa: E402


def generate_audit_figure(ip_parcels, sal_parcels, fig_dir: str) -> str:
    """Create comparison chart of pixel counts and connected parcels per class."""
    os.makedirs(fig_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=200)

    # Panel A: Indian Pines pixel counts (log scale)
    ax = axes[0, 0]
    y_pos = np.arange(len(ip_parcels))
    colors_ip = ["#e74c3c" if p < 3 else "#2980b9" for p in ip_parcels["parcels_8conn"]]
    ax.barh(y_pos, ip_parcels["pixel_count"], color=colors_ip, alpha=0.88)
    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ip_parcels["class_name"], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Pixel Count (log scale)", fontweight="bold")
    ax.set_title("(A) Indian Pines Class Sample Distribution (Imbalance 122.75:1)", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    # Panel B: Indian Pines 8-connected parcel counts
    ax = axes[0, 1]
    ax.barh(y_pos, ip_parcels["parcels_8conn"], color=colors_ip, alpha=0.88)
    ax.axvline(3, color="#27ae60", linestyle="--", linewidth=1.5, label="Min 3 parcels for parcel-only 3-way split")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ip_parcels["class_name"], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("8-Connected Component Count", fontweight="bold")
    ax.set_title("(B) Indian Pines True Per-Class Parcel Count (Red = Needs Sub-Blocking)", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    # Panel C: Salinas pixel counts
    ax = axes[1, 0]
    y_sal = np.arange(len(sal_parcels))
    colors_sal = ["#e74c3c" if p < 3 else "#16a085" for p in sal_parcels["parcels_8conn"]]
    ax.barh(y_sal, sal_parcels["pixel_count"], color=colors_sal, alpha=0.88)
    ax.set_yticks(y_sal)
    ax.set_yticklabels(sal_parcels["class_name"], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Pixel Count", fontweight="bold")
    ax.set_title("(C) Salinas Valley Class Sample Distribution", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    # Panel D: Salinas 8-connected parcel counts
    ax = axes[1, 1]
    ax.barh(y_sal, sal_parcels["parcels_8conn"], color=colors_sal, alpha=0.88)
    ax.axvline(3, color="#27ae60", linestyle="--", linewidth=1.5, label="Min 3 parcels for parcel-only 3-way split")
    ax.set_yticks(y_sal)
    ax.set_yticklabels(sal_parcels["class_name"], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("8-Connected Component Count", fontweight="bold")
    ax.set_title("(D) Salinas Valley True Per-Class Parcel Count", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    plt.suptitle("TerraSpectra Audit: Class Imbalance & Per-Class Spatial Parcel Coverage", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_path = os.path.join(fig_dir, "data_quality_and_parcel_coverage.png")
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    raw_dir = os.path.join(BASE_DIR, "data", "raw")
    proc_dir = os.path.join(BASE_DIR, "data", "processed")
    fig_dir = os.path.join(BASE_DIR, "reports", "figures")

    summary, ip_parcels, sal_parcels = run_data_quality_audit(raw_dir)
    paths = save_audit_outputs(summary, ip_parcels, sal_parcels, proc_dir)
    fig_path = generate_audit_figure(ip_parcels, sal_parcels, fig_dir)

    print("=== TerraSpectra Data Quality & Parcel Audit ===")
    print(f"Indian Pines: {summary['indian_pines_summary']}")
    print(f"Salinas:      {summary['salinas_summary']}")
    print("\nIndian Pines Classes Needing Spatial Sub-Blocking (<3 parcels):")
    print(ip_parcels[ip_parcels["parcels_8conn"] < 3][["class_id", "class_name", "pixel_count", "parcels_8conn"]].to_string(index=False))
    print("\nSalinas Classes Needing Spatial Sub-Blocking (<3 parcels):")
    print(sal_parcels[sal_parcels["parcels_8conn"] < 3][["class_id", "class_name", "pixel_count", "parcels_8conn"]].to_string(index=False))
    print(f"\nSaved JSON:   {paths['json']}")
    print(f"Saved Figure: {fig_path}")


if __name__ == "__main__":
    main()
