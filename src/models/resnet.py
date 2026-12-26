"""ResNet-50 architecture wrapper using timm."""

from __future__ import annotations

import timm
import torch.nn as nn


def build_resnet50(
    num_classes: int,
    pretrained: bool = True,
    dropout_rate: float = 0.2,
) -> nn.Module:
    """Create an ImageNet-pretrained ResNet-50 model with replaced classifier head."""
    model = timm.create_model(
        "resnet50",
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=dropout_rate,
    )
    return model


def get_resnet50_target_layer(model: nn.Module) -> nn.Module:
    """Return the final convolutional bottleneck block for Grad-CAM."""
    return model.layer4[-1]
