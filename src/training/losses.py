"""Loss functions for standard classification and MixUp/CutMix soft targets."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftTargetCrossEntropy(nn.Module):
    """Cross-entropy loss supporting soft one-hot / smoothed target probability vectors."""

    def __init__(self) -> None:
        super().__init__()

    def forward(self, logits: torch.Tensor, target_probs: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        return torch.sum(-target_probs * log_probs, dim=-1).mean()


def build_loss(label_smoothing: float = 0.1, soft_targets: bool = False) -> nn.Module:
    """Return either standard CrossEntropyLoss with label smoothing or SoftTargetCrossEntropy."""
    if soft_targets:
        return SoftTargetCrossEntropy()
    return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
