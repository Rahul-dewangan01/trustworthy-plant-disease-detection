"""Reliability diagram plotting for confidence calibration analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.calibration.ece import compute_calibration_metrics
from src.utils.plotting import set_publication_style


def plot_reliability_diagram(
    probs: np.ndarray,
    targets: np.ndarray,
    output_path: str | Path,
    title: str = "Reliability Diagram",
    n_bins: int = 15,
) -> Path:
    """Plot a binned reliability diagram with calibration gap highlights and ECE."""
    set_publication_style()
    stats = compute_calibration_metrics(probs, targets, n_bins=n_bins)
    boundaries = np.array(stats["bin_boundaries"])
    bin_widths = np.diff(boundaries)
    bin_centers = boundaries[:-1] + 0.5 * bin_widths
    accs = np.array(stats["bin_accuracies"])
    confs = np.array(stats["bin_confidences"])
    counts = np.array(stats["bin_counts"])

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(7.2, 7.2), gridspec_kw={"height_ratios": [3, 1]}, sharex=True
    )

    # Perfect calibration reference
    ax_top.plot([0, 1], [0, 1], linestyle="--", color="#424242", linewidth=1.3, label="Perfect Calibration")

    non_empty = counts > 0
    ax_top.bar(
        bin_centers[non_empty],
        accs[non_empty],
        width=bin_widths[non_empty] * 0.9,
        color="#1565c0",
        edgecolor="#0d47a1",
        alpha=0.82,
        label="Observed Accuracy",
    )

    # Highlight calibration gap
    for c_x, acc, conf, cnt in zip(bin_centers, accs, confs, counts):
        if cnt == 0:
            continue
        low_y = min(acc, conf)
        height = abs(acc - conf)
        if height > 1e-4:
            ax_top.bar(
                c_x,
                height,
                bottom=low_y,
                width=bin_widths[0] * 0.9,
                color="#ef5350",
                alpha=0.35,
                edgecolor="#c62828",
                linewidth=0.8,
            )

    ax_top.set_ylabel("Accuracy")
    ax_top.set_ylim(0, 1.02)
    ax_top.set_xlim(0, 1.0)
    ax_top.set_title(
        f"{title}\nECE = {stats['ece']:.4f} | MCE = {stats['mce']:.4f} | NLL = {stats['nll']:.4f}",
        fontsize=12,
    )
    ax_top.legend(loc="upper left")

    ax_bot.bar(
        bin_centers,
        counts,
        width=bin_widths * 0.9,
        color="#546e7a",
        alpha=0.85,
    )
    ax_bot.set_xlabel("Predicted Confidence")
    ax_bot.set_ylabel("Count")

    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out
