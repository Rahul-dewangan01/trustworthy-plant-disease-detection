"""Model evaluation pipeline returning logits, predictions, and full metric dictionaries."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.evaluation.metrics import compute_classification_metrics
from src.utils.seed import seed_worker


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    dataset: Dataset,
    device: torch.device,
    batch_size: int = 16,
    num_workers: int = 4,
    amp: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run forward inference over a dataset and return (logits, probs, preds, targets)."""
    model.eval().to(device)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=seed_worker,
    )

    all_logits = []
    all_targets = []
    use_amp = bool(amp) and device.type == "cuda"

    for images, targets in tqdm(loader, desc="Evaluating", leave=False):
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
        all_logits.append(logits.float().cpu().numpy())
        all_targets.append(targets.numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    # Numerically stable softmax
    shifted = logits_np - np.max(logits_np, axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    probs_np = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    preds_np = np.argmax(probs_np, axis=1)
    return logits_np, probs_np, preds_np, targets_np


def evaluate_model(
    model: nn.Module,
    dataset: Dataset,
    class_names: List[str],
    device: torch.device,
    batch_size: int = 16,
    num_workers: int = 4,
    amp: bool = True,
) -> Dict[str, Any]:
    """Evaluate a model on a dataset and return both metrics and raw arrays."""
    logits, probs, preds, targets = predict_loader(
        model=model,
        dataset=dataset,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        amp=amp,
    )
    metrics = compute_classification_metrics(targets, preds, class_names)
    return {
        "metrics": metrics,
        "logits": logits,
        "probs": probs,
        "preds": preds,
        "targets": targets,
    }
