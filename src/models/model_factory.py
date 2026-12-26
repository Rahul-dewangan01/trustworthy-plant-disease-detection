"""Unified model factory for ResNet-50, EfficientNet-B0, and DeiT-Tiny."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from src.models.deit import build_deit_tiny
from src.models.efficientnet import build_efficientnet_b0, get_efficientnet_target_layer
from src.models.resnet import build_resnet50, get_resnet50_target_layer

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "resnet50": {
        "display_name": "ResNet-50",
        "family": "CNN",
        "default_dropout": 0.2,
    },
    "efficientnet_b0": {
        "display_name": "EfficientNet-B0",
        "family": "CNN",
        "default_dropout": 0.2,
    },
    "deit_tiny": {
        "display_name": "DeiT-Tiny",
        "family": "ViT",
        "default_dropout": 0.1,
    },
}


def create_model(
    arch_name: str,
    num_classes: int,
    pretrained: bool = True,
    dropout_rate: Optional[float] = None,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """Instantiate a supported backbone and optionally move it to the target device."""
    key = arch_name.lower().strip()
    if key not in MODEL_SPECS:
        raise ValueError(f"Unsupported architecture '{arch_name}'. Choose from: {list(MODEL_SPECS.keys())}")

    drop = MODEL_SPECS[key]["default_dropout"] if dropout_rate is None else float(dropout_rate)
    if key == "resnet50":
        model = build_resnet50(num_classes=num_classes, pretrained=pretrained, dropout_rate=drop)
    elif key == "efficientnet_b0":
        model = build_efficientnet_b0(num_classes=num_classes, pretrained=pretrained, dropout_rate=drop)
    else:
        model = build_deit_tiny(num_classes=num_classes, pretrained=pretrained, dropout_rate=drop)

    if device is not None:
        model = model.to(device)
    return model


def get_gradcam_target_layer(model: nn.Module, arch_name: str) -> Optional[nn.Module]:
    """Return the spatial feature layer for CNN Grad-CAM, or None for ViT architectures."""
    key = arch_name.lower().strip()
    if key == "resnet50":
        return get_resnet50_target_layer(model)
    if key == "efficientnet_b0":
        return get_efficientnet_target_layer(model)
    return None
