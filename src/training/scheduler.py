"""Learning rate scheduler with linear warmup and cosine annealing."""

from __future__ import annotations

import math

import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR


def build_scheduler(
    optimizer: optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int = 1,
    min_lr: float = 1e-6,
    base_lr: float = 3e-4,
) -> LambdaLR:
    """Build an epoch-stepped warmup + cosine annealing learning rate scheduler."""
    min_ratio = min(1.0, max(0.0, min_lr / max(base_lr, 1e-12)))

    def lr_lambda(epoch_idx: int) -> float:
        if warmup_epochs > 0 and epoch_idx < warmup_epochs:
            return float(epoch_idx + 1) / float(warmup_epochs)
        effective_total = max(1, total_epochs - warmup_epochs)
        progress = min(1.0, max(0.0, float(epoch_idx - warmup_epochs) / float(effective_total)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=lr_lambda)
