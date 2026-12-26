"""Visualization utilities for Grad-CAM / Attention Rollout heatmaps and comparison panels."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def create_heatmap_overlay(
    image_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a [0, 1] saliency map to an RGB heatmap and blended overlay image."""
    h, w = image_rgb.shape[:2]
    hm_resized = cv2.resize(heatmap.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    hm_u8 = np.clip(hm_resized * 255.0, 0, 255).astype(np.uint8)
    hm_bgr = cv2.applyColorMap(hm_u8, colormap)
    hm_rgb = cv2.cvtColor(hm_bgr, cv2.COLOR_BGR2RGB)

    overlay = (1.0 - alpha) * image_rgb.astype(np.float32) + alpha * hm_rgb.astype(np.float32)
    overlay_u8 = np.clip(overlay, 0, 255).astype(np.uint8)
    return hm_rgb, overlay_u8


def save_explanation_panel(
    image_rgb: np.ndarray,
    heatmap: np.ndarray,
    output_path: str | Path,
    true_label: str,
    pred_label: str,
    confidence: float,
    method_name: str = "Grad-CAM",
    leaf_focus_ratio: Optional[float] = None,
) -> Path:
    """Save a 3-panel (Original | Heatmap | Overlay) figure for research inspection."""
    hm_rgb, overlay_rgb = create_heatmap_overlay(image_rgb, heatmap)

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3))
    axes[0].imshow(image_rgb)
    axes[0].set_title("Original Image", fontsize=10.5)
    axes[0].axis("off")

    axes[1].imshow(hm_rgb)
    axes[1].set_title(f"{method_name} Heatmap", fontsize=10.5)
    axes[1].axis("off")

    axes[2].imshow(overlay_rgb)
    axes[2].set_title("Visual Overlay", fontsize=10.5)
    axes[2].axis("off")

    status = "CORRECT" if true_label == pred_label else "INCORRECT"
    focus_str = f" | Leaf Activation: {leaf_focus_ratio*100:.1f}%" if leaf_focus_ratio is not None else ""
    fig.suptitle(
        f"[{status}] True: {true_label} | Pred: {pred_label} ({confidence*100:.1f}%){focus_str}",
        fontsize=11,
        fontweight="bold",
        color="#1b5e20" if status == "CORRECT" else "#c62828",
    )
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out
