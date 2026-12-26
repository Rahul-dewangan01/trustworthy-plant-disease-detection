"""Visual explainability modules: Grad-CAM, ViT Attention Rollout, and Shortcut Analysis."""

from src.explainability.attention_rollout import ViTAttentionRollout, explain_image_attention
from src.explainability.gradcam import GradCAM, explain_image_gradcam
from src.explainability.shortcut_analysis import compute_leaf_focus_metrics, run_shortcut_comparison
from src.explainability.visualization import create_heatmap_overlay, save_explanation_panel

__all__ = [
    "GradCAM",
    "ViTAttentionRollout",
    "compute_leaf_focus_metrics",
    "create_heatmap_overlay",
    "explain_image_attention",
    "explain_image_gradcam",
    "run_shortcut_comparison",
    "save_explanation_panel",
]
