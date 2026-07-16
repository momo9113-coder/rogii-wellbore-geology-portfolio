from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
VALIDATION = ROOT / "reports" / "rogii_spatial_gate_validation.json"
HOLDOUT = ROOT / "reports" / "rogii_spatial_gate_holdout_audit.json"
OUTPUT = ROOT / "reports" / "figures" / "rogii_v006_results.png"


def main() -> int:
    validation = json.loads(VALIDATION.read_text(encoding="utf-8"))
    audit = json.loads(HOLDOUT.read_text(encoding="utf-8"))

    versions = ["v001", "v002", "v003", "v004", "v005", "v006"]
    public_scores = [15.883, 12.070, 12.506, 11.539, 10.375, 9.927]
    evidence_labels = ["Full fit", "Five-fold OOF", "External holdout"]
    v005 = [
        validation["method_rmse"]["v005_spatial_blend"],
        audit["locked_full_five_fold_oof"]["v005_oof_rmse"],
        audit["external_holdout"]["v005_fixed_rmse"],
    ]
    v006 = [
        validation["method_rmse"]["v006_reliability_gate"],
        audit["locked_full_five_fold_oof"]["v006_oof_rmse"],
        audit["external_holdout"]["v006_frozen_rmse"],
    ]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)

    x = np.arange(len(versions))
    axes[0].plot(x, public_scores, color="#167D8D", linewidth=2.5, marker="o")
    axes[0].scatter([2], [public_scores[2]], color="#C84B31", s=55, zorder=3)
    for position, value in zip(x, public_scores):
        axes[0].annotate(
            f"{value:.3f}",
            (position, value),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    axes[0].set_xticks(x, versions)
    axes[0].set_ylabel("Public RMSE (lower is better)")
    axes[0].set_title("Leaderboard progression")
    axes[0].grid(axis="y", color="#D7DDE0", linewidth=0.8)
    axes[0].text(
        0.02,
        0.04,
        "v003 is retained as a documented negative transfer result",
        transform=axes[0].transAxes,
        color="#5C6770",
        fontsize=8.5,
    )

    positions = np.arange(len(evidence_labels))
    width = 0.34
    bars_v005 = axes[1].bar(
        positions - width / 2,
        v005,
        width,
        label="v005",
        color="#6B747C",
    )
    bars_v006 = axes[1].bar(
        positions + width / 2,
        v006,
        width,
        label="v006",
        color="#167D8D",
    )
    axes[1].bar_label(bars_v005, fmt="%.3f", padding=3, fontsize=9)
    axes[1].bar_label(bars_v006, fmt="%.3f", padding=3, fontsize=9)
    axes[1].set_xticks(positions, evidence_labels)
    axes[1].set_ylabel("RMSE (lower is better)")
    axes[1].set_title("Validation evidence")
    axes[1].set_ylim(0, max(v005) * 1.18)
    axes[1].grid(axis="y", color="#D7DDE0", linewidth=0.8)
    axes[1].legend(frameon=False, loc="upper right")

    figure.suptitle(
        "ROGII reliability-gated spatial blend",
        fontsize=15,
        fontweight="bold",
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
