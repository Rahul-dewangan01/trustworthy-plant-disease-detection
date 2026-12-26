"""Optimizer builder for training CNN and Vision Transformer models."""

from __future__ import annotations

import torch.nn as nn
import torch.optim as optim


def build_optimizer(
    model: nn.Module,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    name: str = "adamw",
) -> optim.Optimizer:
    """Create optimizer with weight decay excluded from biases and LayerNorm/BatchNorm parameters."""
    decay_params = []
    no_decay_params = []
    for param_name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or param_name.endswith(".bias") or "norm" in param_name.lower() or "bn" in param_name.lower():
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    opt_name = name.lower().strip()
    if opt_name == "adamw":
        return optim.AdamW(param_groups, lr=lr)
    if opt_name == "sgd":
        return optim.SGD(param_groups, lr=lr, momentum=0.9, nesterov=True)
    raise ValueError(f"Unsupported optimizer '{name}'.")
