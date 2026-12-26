"""GPU/CUDA inference latency, throughput, and memory benchmarking."""

from __future__ import annotations

import time
from typing import Dict

import numpy as np
import torch
import torch.nn as nn


@torch.no_grad()
def benchmark_inference(
    model: nn.Module,
    device: torch.device,
    batch_size: int = 1,
    warmup_iters: int = 15,
    measure_iters: int = 50,
    amp: bool = True,
) -> Dict[str, float]:
    """Measure single-image or batch inference latency on CUDA with proper synchronization."""
    model.eval().to(device)
    dummy = torch.randn(batch_size, 3, 224, 224, device=device)

    use_amp = bool(amp) and device.type == "cuda"
    for _ in range(warmup_iters):
        with torch.amp.autocast("cuda", enabled=use_amp):
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    latencies_ms = []
    for _ in range(measure_iters):
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", enabled=use_amp):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    del dummy
    if device.type == "cuda":
        torch.cuda.empty_cache()

    mean_ms = float(np.mean(latencies_ms))
    std_ms = float(np.std(latencies_ms))
    throughput = (batch_size * 1000.0) / max(mean_ms, 1e-6)
    return {
        "batch_size": int(batch_size),
        "mean_latency_ms": round(mean_ms, 3),
        "std_latency_ms": round(std_ms, 3),
        "throughput_img_s": round(throughput, 2),
    }
