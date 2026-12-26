"""Persistent checkpoint saving and resuming for fault-tolerant training."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    epoch: int,
    best_val_acc: float,
    history: list,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save full training state to disk safely via temporary file replacement."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    payload = {
        "epoch": int(epoch),
        "best_val_acc": float(best_val_acc),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "history": history,
        "metadata": metadata or {},
    }
    torch.save(payload, tmp_path)
    tmp_path.replace(out_path)
    return out_path


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optional[optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    device: str | torch.device = "cuda",
) -> Dict[str, Any]:
    """Restore model and optional optimizer/scheduler/scaler states from checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    return ckpt
