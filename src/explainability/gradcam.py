"""GPU-accelerated Grad-CAM implementation for CNN architectures."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.model_factory import get_gradcam_target_layer


class GradCAM:
    """Gradient-weighted Class Activation Mapping (Grad-CAM) for PyTorch CNNs."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._handles = [
            target_layer.register_forward_hook(self._forward_hook),
            target_layer.register_full_backward_hook(self._backward_hook),
        ]

    def _forward_hook(self, _module, _inputs, output) -> None:
        self.activations = output.detach()

    def _backward_hook(self, _module, _grad_input, grad_output) -> None:
        self.gradients = grad_output[0].detach()

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, torch.Tensor]:
        """Compute normalized [0, 1] Grad-CAM heatmap for a single (1, 3, H, W) input tensor."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None

        with torch.enable_grad():
            logits = self.model(input_tensor)
            pred_class = int(logits.argmax(dim=1).item())
            cls_idx = pred_class if target_class is None else int(target_class)
            score = logits[:, cls_idx].sum()
            score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks failed to capture activations or gradients.")

        # Global average pooling over spatial dimensions of gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)

        _, _, h, w = input_tensor.shape
        cam = F.interpolate(cam, size=(h, w), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().detach().cpu().numpy().astype(np.float32)

        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros((h, w), dtype=np.float32)

        self.model.zero_grad(set_to_none=True)
        return cam_np, pred_class, logits.detach()


def explain_image_gradcam(
    model: nn.Module,
    arch_name: str,
    input_tensor: torch.Tensor,
    target_class: Optional[int] = None,
) -> Tuple[np.ndarray, int, torch.Tensor]:
    """One-shot Grad-CAM helper that registers and cleans up hooks automatically."""
    target_layer = get_gradcam_target_layer(model, arch_name)
    if target_layer is None:
        raise ValueError(f"Grad-CAM target layer not defined for architecture '{arch_name}'.")
    cam_engine = GradCAM(model, target_layer)
    try:
        return cam_engine.generate(input_tensor, target_class=target_class)
    finally:
        cam_engine.remove_hooks()
