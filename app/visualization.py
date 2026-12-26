"""Gradio visualization helpers for side-by-side Grad-CAM / Attention Rollout panels."""

from __future__ import annotations

import numpy as np
from PIL import Image

from src.explainability.visualization import create_heatmap_overlay


def build_side_by_side_visuals(
    image_rgb_224: np.ndarray,
    heatmap: np.ndarray,
) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Return (heatmap_pil, overlay_pil, side_by_side_pil) for Gradio display."""
    hm_rgb, overlay_rgb = create_heatmap_overlay(image_rgb_224, heatmap, alpha=0.45)

    # Create clean 3-panel side-by-side strip with subtle 8px white dividers
    h, w, _ = image_rgb_224.shape
    divider = np.full((h, 8, 3), 245, dtype=np.uint8)
    combined = np.concatenate([image_rgb_224, divider, hm_rgb, divider, overlay_rgb], axis=1)

    return (
        Image.fromarray(hm_rgb),
        Image.fromarray(overlay_rgb),
        Image.fromarray(combined),
    )
