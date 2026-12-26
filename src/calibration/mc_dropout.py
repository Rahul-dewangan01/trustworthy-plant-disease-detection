"""Monte Carlo Dropout uncertainty estimation for CNN and ViT models."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.utils.seed import seed_worker


def enable_mc_dropout(model: nn.Module) -> list:
    """Enable stochastic dropout at inference while keeping normalization layers in eval mode.

    Handles both explicit nn.Dropout layers and timm models using functional F.dropout
    via forward hooks on the final classification head when needed.
    """
    model.eval()
    activated_layers = 0
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)):
            module.train()
            activated_layers += 1

    hooks = []
    # timm ResNet / EfficientNet often store drop_rate on the top-level model and call
    # F.dropout(..., training=self.training) inside forward_head(). Injecting a pre-hook
    # on the classifier linear layer preserves BatchNorm eval behavior while enabling MC dropout.
    drop_rate = float(getattr(model, "drop_rate", 0.0) or 0.0)
    if activated_layers == 0 or drop_rate > 0.0:
        p = drop_rate if drop_rate > 0.0 else 0.2
        classifier = model.get_classifier() if hasattr(model, "get_classifier") else None
        if isinstance(classifier, nn.Module):
            def _mc_pre_hook(_mod, inputs):
                return tuple(F.dropout(x, p=p, training=True) if torch.is_tensor(x) else x for x in inputs)
            hooks.append(classifier.register_forward_pre_hook(_mc_pre_hook))

    return hooks


def _remove_hooks(hooks: list) -> None:
    for h in hooks:
        h.remove()


@torch.no_grad()
def mc_dropout_predict_batch(
    model: nn.Module,
    images: torch.Tensor,
    n_passes: int = 20,
    temperature: float = 1.0,
    amp: bool = True,
) -> Dict[str, np.ndarray]:
    """Run N stochastic forward passes on a single tensor batch and return uncertainty metrics."""
    use_amp = bool(amp) and images.device.type == "cuda"
    hooks = enable_mc_dropout(model)
    pass_probs = []
    try:
        for _ in range(max(1, n_passes)):
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images) / float(temperature)
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            pass_probs.append(probs)
    finally:
        _remove_hooks(hooks)
        model.eval()

    stacked = np.stack(pass_probs, axis=0)  # (T, B, C)
    mean_probs = np.mean(stacked, axis=0)   # (B, C)
    std_probs = np.std(stacked, axis=0)     # (B, C)

    eps = 1e-12
    predictive_entropy = -np.sum(mean_probs * np.log(np.clip(mean_probs, eps, 1.0)), axis=-1)
    expected_entropy = -np.mean(
        np.sum(stacked * np.log(np.clip(stacked, eps, 1.0)), axis=-1),
        axis=0,
    )
    mutual_info = np.maximum(0.0, predictive_entropy - expected_entropy)
    pred_classes = np.argmax(mean_probs, axis=-1)
    pred_std = std_probs[np.arange(len(pred_classes)), pred_classes]
    mean_std = np.mean(std_probs, axis=-1)

    return {
        "mean_probs": mean_probs,
        "predictive_entropy": predictive_entropy,
        "mutual_information": mutual_info,
        "predicted_class_std": pred_std,
        "mean_prob_std": mean_std,
    }


@torch.no_grad()
def mc_dropout_predict_loader(
    model: nn.Module,
    dataset: Dataset,
    device: torch.device,
    n_passes: int = 20,
    temperature: float = 1.0,
    batch_size: int = 16,
    num_workers: int = 4,
    amp: bool = True,
) -> Dict[str, np.ndarray]:
    """Run MC-Dropout across an entire dataset and aggregate uncertainty metrics."""
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=seed_worker,
    )

    mean_probs_list, ent_list, mi_list, pstd_list, mstd_list, targets_list = [], [], [], [], [], []
    for images, targets in tqdm(loader, desc=f"MC-Dropout ({n_passes} passes)", leave=False):
        images = images.to(device, non_blocking=True)
        res = mc_dropout_predict_batch(
            model=model,
            images=images,
            n_passes=n_passes,
            temperature=temperature,
            amp=amp,
        )
        mean_probs_list.append(res["mean_probs"])
        ent_list.append(res["predictive_entropy"])
        mi_list.append(res["mutual_information"])
        pstd_list.append(res["predicted_class_std"])
        mstd_list.append(res["mean_prob_std"])
        targets_list.append(targets.numpy())

    return {
        "mean_probs": np.concatenate(mean_probs_list, axis=0),
        "predictive_entropy": np.concatenate(ent_list, axis=0),
        "mutual_information": np.concatenate(mi_list, axis=0),
        "predicted_class_std": np.concatenate(pstd_list, axis=0),
        "mean_prob_std": np.concatenate(mstd_list, axis=0),
        "targets": np.concatenate(targets_list, axis=0),
    }
