"""Confusion matrix computation and heatmap visualization."""

from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    output_path: str | Path,
    title: str = "Confusion Matrix",
    normalize: bool = True,
) -> Path:
    """Compute and save an annotated confusion matrix PNG."""
    labels = list(range(len(class_names)))
    cm_raw = confusion_matrix(y_true, y_pred, labels=labels)

    if normalize:
        row_sums = cm_raw.sum(axis=1, keepdims=True)
        cm_plot = np.divide(cm_raw.astype(np.float32), np.maximum(row_sums, 1))
        fmt = ".2f"
        vmax = 1.0
    else:
        cm_plot = cm_raw
        fmt = "d"
        vmax = None

    fig_size = max(9.0, 0.58 * len(class_names))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
    sns.heatmap(
        cm_plot,
        annot=True,
        fmt=fmt,
        cmap="YlGnBu",
        vmin=0.0,
        vmax=vmax,
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Recall Proportion" if normalize else "Count"},
        annot_kws={"size": 7.5},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", fontsize=8.5)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8.5)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out
