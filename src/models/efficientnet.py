"""EfficientNet-B0 architecture wrapper using timm."""

from __future__ import annotations

import timm
import torch.nn as nn


def build_efficientnet_b0(
    num_classes: int,
    pretrained: bool = True,
    dropout_rate: float = 0.2,
) -> nn.Module:
    """Create an ImageNet-pretrained EfficientNet-B0 model with replaced classifier."""
    model = timm.create_model(
        "efficientnet_b0",
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=dropout_rate,
    )
    return model


def get_efficientnet_target_layer(model: nn.Module) -> nn.Module:
    """Return the final convolutional head layer for Grad-CAM."""
    if hasattr(model, "conv_head"):
        return model.conv_head
    return model.blocks[-1]
