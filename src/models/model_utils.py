"""Model inspection utilities: parameter counting, FLOPs profiling, and weight loading."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, Tuple, Union

import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count total and trainable parameters of a PyTorch module."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


def compute_flops(
    model: nn.Module,
    input_size: Tuple[int, int, int, int] = (1, 3, 224, 224),
    device: Union[str, torch.device] = "cuda",
) -> Dict[str, float]:
    """Measure MACs and FLOPs via thop on an isolated deep copy so hooks never leak."""
    try:
        from thop import profile
    except ImportError:
        return {"macs": -1.0, "flops": -1.0, "gflops": -1.0}

    model_copy = copy.deepcopy(model).to(device).eval()
    dummy = torch.randn(*input_size, device=device)
    with torch.no_grad():
        macs, _ = profile(model_copy, inputs=(dummy,), verbose=False)
    del model_copy, dummy
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    flops = float(macs) * 2.0
    return {
        "macs": float(macs),
        "flops": flops,
        "gflops": round(flops / 1e9, 4),
    }


def load_model_weights(
    model: nn.Module,
    checkpoint_path: str | Path,
    device: Union[str, torch.device] = "cuda",
    strict: bool = True,
) -> Dict[str, object]:
    """Load state_dict from a saved checkpoint file and return checkpoint metadata."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state_dict, strict=strict)
    model.to(device)
    return ckpt if isinstance(ckpt, dict) else {}
