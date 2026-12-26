"""DeiT-Tiny Vision Transformer architecture wrapper using timm."""

from __future__ import annotations

import timm
import torch.nn as nn


def build_deit_tiny(
    num_classes: int,
    pretrained: bool = True,
    dropout_rate: float = 0.1,
) -> nn.Module:
    """Create an ImageNet-pretrained DeiT-Tiny (224x224) model with replaced head."""
    model = timm.create_model(
        "deit_tiny_patch16_224",
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=dropout_rate,
        proj_drop_rate=dropout_rate,
        attn_drop_rate=dropout_rate,
    )
    return model
