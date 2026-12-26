"""GPU and CUDA verification and memory management utilities."""

from __future__ import annotations

import gc
import subprocess
from typing import Any, Dict

import torch


def query_nvidia_smi() -> str:
    """Run nvidia-smi and return its stdout summary, or an explanatory error string."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
        return f"nvidia-smi returned code {result.returncode}: {result.stderr.strip()}"
    except FileNotFoundError:
        return "nvidia-smi executable not found in PATH"
    except Exception as exc:
        return f"nvidia-smi query failed: {exc}"


def verify_cuda_environment(require_cuda: bool = True) -> Dict[str, Any]:
    """Verify CUDA availability, GPU device properties, and VRAM capacity.

    Raises RuntimeError when require_cuda is True and CUDA is unavailable so that
    training never silently falls back to CPU.
    """
    cuda_available = torch.cuda.is_available()
    smi_info = query_nvidia_smi()

    info: Dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_compiled_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "cuda_available": cuda_available,
        "device_count": torch.cuda.device_count() if cuda_available else 0,
        "nvidia_smi": smi_info,
    }

    if not cuda_available:
        if require_cuda:
            raise RuntimeError(
                "CUDA is required for training/inference, but torch.cuda.is_available() is False. "
                f"PyTorch={torch.__version__}, compiled CUDA={torch.version.cuda}, nvidia-smi={smi_info}. "
                "Install a CUDA-enabled PyTorch build matching your NVIDIA driver."
            )
        return info

    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
    info.update(
        {
            "device_index": idx,
            "device_name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "multi_processor_count": props.multi_processor_count,
            "total_vram_gb": round(total_bytes / (1024 ** 3), 3),
            "free_vram_gb": round(free_bytes / (1024 ** 3), 3),
            "allocated_vram_mb": round(torch.cuda.memory_allocated(idx) / (1024 ** 2), 2),
        }
    )
    return info


def get_device(require_cuda: bool = True) -> torch.device:
    """Return a validated CUDA torch.device (or CPU only when require_cuda is False)."""
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if require_cuda:
        verify_cuda_environment(require_cuda=True)
    return torch.device("cpu")


def clear_cuda_cache() -> None:
    """Run Python garbage collection and release unused cached CUDA memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def reset_peak_memory_stats() -> None:
    """Reset CUDA peak memory tracking counters."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def get_gpu_memory_stats() -> Dict[str, float]:
    """Return current and peak GPU memory consumption in megabytes."""
    if not torch.cuda.is_available():
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "max_allocated_mb": 0.0, "total_mb": 0.0}
    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    return {
        "allocated_mb": round(torch.cuda.memory_allocated(idx) / (1024 ** 2), 2),
        "reserved_mb": round(torch.cuda.memory_reserved(idx) / (1024 ** 2), 2),
        "max_allocated_mb": round(torch.cuda.max_memory_allocated(idx) / (1024 ** 2), 2),
        "total_mb": round(props.total_memory / (1024 ** 2), 2),
    }
