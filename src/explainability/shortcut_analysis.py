"""Quantitative shortcut learning analysis: leaf vs. background activation proportions."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.background_replacement import extract_leaf_mask
from src.explainability.visualization import create_heatmap_overlay
from src.utils.plotting import set_publication_style


def compute_leaf_focus_metrics(
    heatmap: np.ndarray,
    leaf_mask: np.ndarray,
) -> Dict[str, float]:
    """Quantify proportion of activation mass inside vs. outside the segmented leaf mask.

    Note: Saliency maps provide visual indicators of model activation rather than causal proof.
    """
    hm = np.maximum(heatmap.astype(np.float32), 0.0)
    mask_bin = (leaf_mask > 0.5).astype(np.float32)
    total_energy = float(hm.sum())
    if total_energy <= 1e-8:
        return {
            "inside_leaf_ratio": 0.0,
            "outside_leaf_ratio": 0.0,
            "top20_inside_leaf_ratio": 0.0,
            "leaf_area_ratio": round(float(mask_bin.mean()), 4),
        }

    inside_energy = float((hm * mask_bin).sum())
    inside_ratio = inside_energy / total_energy
    outside_ratio = 1.0 - inside_ratio

    # Check where the top 20% highest-activation pixels fall
    thresh = np.percentile(hm, 80.0)
    top20_mask = (hm >= thresh).astype(np.float32)
    top20_count = float(top20_mask.sum())
    top20_inside = float((top20_mask * mask_bin).sum()) / max(top20_count, 1.0)

    return {
        "inside_leaf_ratio": round(inside_ratio, 4),
        "outside_leaf_ratio": round(outside_ratio, 4),
        "top20_inside_leaf_ratio": round(top20_inside, 4),
        "leaf_area_ratio": round(float(mask_bin.mean()), 4),
    }


def run_shortcut_comparison(
    image_rgb: np.ndarray,
    baseline_heatmap: np.ndarray,
    augmented_heatmap: np.ndarray,
    output_path: str | Path,
    true_label: str,
    baseline_pred: str,
    augmented_pred: str,
    baseline_name: str = "A0 Baseline",
    augmented_name: str = "A5 Combined",
) -> Dict[str, Any]:
    """Compare baseline vs. augmented saliency localization relative to the leaf mask."""
    leaf_mask, valid_mask = extract_leaf_mask(image_rgb)
    base_metrics = compute_leaf_focus_metrics(baseline_heatmap, leaf_mask)
    aug_metrics = compute_leaf_focus_metrics(augmented_heatmap, leaf_mask)

    _, base_overlay = create_heatmap_overlay(image_rgb, baseline_heatmap)
    _, aug_overlay = create_heatmap_overlay(image_rgb, augmented_heatmap)

    set_publication_style()
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.2))
    axes[0].imshow(image_rgb)
    axes[0].set_title(f"Original\nTrue: {true_label}", fontsize=9.5)
    axes[0].axis("off")

    axes[1].imshow(leaf_mask, cmap="gray")
    axes[1].set_title(f"Estimated Leaf Mask\nLeaf Area: {base_metrics['leaf_area_ratio']*100:.1f}%", fontsize=9.5)
    axes[1].axis("off")

    axes[2].imshow(base_overlay)
    axes[2].set_title(
        f"{baseline_name}\nPred: {baseline_pred}\nLeaf Focus: {base_metrics['inside_leaf_ratio']*100:.1f}%",
        fontsize=9.5,
    )
    axes[2].axis("off")

    axes[3].imshow(aug_overlay)
    axes[3].set_title(
        f"{augmented_name}\nPred: {augmented_pred}\nLeaf Focus: {aug_metrics['inside_leaf_ratio']*100:.1f}%",
        fontsize=9.5,
    )
    axes[3].axis("off")

    fig.suptitle("Shortcut Learning Analysis: Baseline vs. Robustness-Augmented Activation", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)

    return {
        "valid_leaf_mask": valid_mask,
        "baseline": base_metrics,
        "augmented": aug_metrics,
        "comparison_image": str(out),
    }
