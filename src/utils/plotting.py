"""Publication-quality plotting helpers for training curves, dataset stats, and comparisons."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def set_publication_style() -> None:
    """Configure clean matplotlib and seaborn defaults for research figures."""
    sns.set_theme(style="whitegrid", context="notebook", palette="deep")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "legend.fontsize": 9.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
        }
    )


def plot_class_distribution(
    pv_counts: Dict[str, int],
    pd_counts: Dict[str, int],
    output_path: str | Path,
) -> Path:
    """Plot side-by-side class sample counts for mapped PlantVillage and PlantDoc classes."""
    set_publication_style()
    classes = list(pv_counts.keys())
    pv_vals = [pv_counts[c] for c in classes]
    pd_vals = [pd_counts.get(c, 0) for c in classes]

    fig, axes = plt.subplots(1, 2, figsize=(16, max(6, 0.42 * len(classes))), sharey=True)
    y_pos = np.arange(len(classes))

    axes[0].barh(y_pos, pv_vals, color="#2e7d32", alpha=0.88)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(classes)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Image Count")
    axes[0].set_title("PlantVillage (Source Lab Domain)")
    for i, v in enumerate(pv_vals):
        axes[0].text(v + max(pv_vals) * 0.01, i, str(v), va="center", fontsize=8.5)

    axes[1].barh(y_pos, pd_vals, color="#ef6c00", alpha=0.88)
    axes[1].set_xlabel("Image Count")
    axes[1].set_title("PlantDoc (Target Field Domain)")
    for i, v in enumerate(pd_vals):
        axes[1].text(v + max(pd_vals + [1]) * 0.01, i, str(v), va="center", fontsize=8.5)

    fig.suptitle("Mapped Class Distribution: PlantVillage vs. PlantDoc", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_training_curves(
    histories: Dict[str, List[Dict[str, float]]],
    loss_output_path: str | Path,
    acc_output_path: str | Path,
) -> None:
    """Plot training/validation loss and accuracy curves across models or runs."""
    set_publication_style()
    colors = ["#1b5e20", "#0277bd", "#c62828", "#6a1b9a", "#ef6c00", "#00838f"]

    # Loss figure
    fig_loss, ax_loss = plt.subplots(figsize=(9, 5.5))
    for idx, (label, hist) in enumerate(histories.items()):
        if not hist:
            continue
        epochs = [row["epoch"] for row in hist]
        c = colors[idx % len(colors)]
        ax_loss.plot(epochs, [row["train_loss"] for row in hist], linestyle="--", color=c, alpha=0.75, label=f"{label} (Train)")
        ax_loss.plot(epochs, [row["val_loss"] for row in hist], linestyle="-", marker="o", markersize=4, color=c, label=f"{label} (Val)")
    ax_loss.set_title("Training and Validation Loss Curves")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend(ncol=2, fontsize=8.5)
    fig_loss.tight_layout()
    Path(loss_output_path).parent.mkdir(parents=True, exist_ok=True)
    fig_loss.savefig(loss_output_path, bbox_inches="tight")
    plt.close(fig_loss)

    # Accuracy figure
    fig_acc, ax_acc = plt.subplots(figsize=(9, 5.5))
    for idx, (label, hist) in enumerate(histories.items()):
        if not hist:
            continue
        epochs = [row["epoch"] for row in hist]
        c = colors[idx % len(colors)]
        ax_acc.plot(epochs, [row["train_acc"] * 100.0 for row in hist], linestyle="--", color=c, alpha=0.75, label=f"{label} (Train)")
        ax_acc.plot(epochs, [row["val_acc"] * 100.0 for row in hist], linestyle="-", marker="o", markersize=4, color=c, label=f"{label} (Val)")
    ax_acc.set_title("Training and Validation Accuracy Curves")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.set_ylim(0, 102)
    ax_acc.legend(ncol=2, fontsize=8.5)
    fig_acc.tight_layout()
    Path(acc_output_path).parent.mkdir(parents=True, exist_ok=True)
    fig_acc.savefig(acc_output_path, bbox_inches="tight")
    plt.close(fig_acc)


def plot_architecture_comparison(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Plot PlantVillage vs. PlantDoc accuracy and Macro-F1 across architectures."""
    set_publication_style()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(df))
    width = 0.25

    pv_acc = df["pv_test_acc"] * 100.0
    pd_acc = df["pd_ood_acc"] * 100.0
    pd_f1 = df["pd_ood_macro_f1"] * 100.0

    b1 = ax.bar(x - width, pv_acc, width, label="PlantVillage Test Acc (%)", color="#2e7d32")
    b2 = ax.bar(x, pd_acc, width, label="PlantDoc OOD Acc (%)", color="#ef6c00")
    b3 = ax.bar(x + width, pd_f1, width, label="PlantDoc OOD Macro-F1 (%)", color="#1565c0")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)

    labels = df["display_name"].tolist() if "display_name" in df.columns else df["model"].tolist()
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Architecture Robustness Comparison: In-Domain vs. OOD Field")
    ax.legend()
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_generalization_gap(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Plot the Lab-to-Field Generalization Gap across models or experiments."""
    set_publication_style()
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = df["display_name"].tolist() if "display_name" in df.columns else df.iloc[:, 0].tolist()
    gaps = (df["generalization_gap"] * 100.0).tolist()
    bars = ax.bar(labels, gaps, color="#c62828", alpha=0.88, width=0.5)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f} pp", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax.set_ylabel("Accuracy Drop (Percentage Points)")
    ax.set_ylim(0, max(gaps + [10]) * 1.18)
    ax.set_title("Lab-to-Field Generalization Gap (PlantVillage Test - PlantDoc OOD)")
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_ablation_comparison(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Plot A0-A5 ablation results showing PlantVillage vs. PlantDoc accuracy and OOD gain."""
    set_publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    labels = df["config_id"].tolist()
    x = np.arange(len(df))
    w = 0.35

    b1 = axes[0].bar(x - w / 2, df["pv_test_acc"] * 100.0, w, label="PlantVillage Test Acc", color="#2e7d32")
    b2 = axes[0].bar(x + w / 2, df["pd_ood_acc"] * 100.0, w, label="PlantDoc OOD Acc", color="#ef6c00")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 110)
    axes[0].set_title("Augmentation Ablation: In-Domain vs. OOD Accuracy")
    axes[0].legend()

    deltas = (df["ood_improvement"] * 100.0).tolist()
    delta_colors = ["#2e7d32" if d >= 0 else "#c62828" for d in deltas]
    b3 = axes[1].bar(labels, deltas, color=delta_colors, width=0.5)
    axes[1].axhline(0.0, color="black", linewidth=0.9)
    for bar in b3:
        h = bar.get_height()
        offset = 0.4 if h >= 0 else -1.2
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + offset, f"{h:+.1f} pp", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_xticklabels(labels, rotation=20, ha="right")
    axes[1].set_ylabel("OOD Accuracy Change vs. A0 (pp)")
    axes[1].set_title("OOD Domain Shift Reduction by Augmentation")

    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
