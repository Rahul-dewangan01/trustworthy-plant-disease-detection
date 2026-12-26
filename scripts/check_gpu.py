"""Step 2: Dedicated GPU and CUDA readiness verification script."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.device import clear_cuda_cache, get_gpu_memory_stats, verify_cuda_environment
from src.utils.helpers import save_json


def main() -> int:
    print("=" * 72)
    print("STEP 2: GPU & CUDA VERIFICATION")
    print("=" * 72)

    info = verify_cuda_environment(require_cuda=True)
    for k, v in info.items():
        print(f"  {k}: {v}")

    # Run a tiny CUDA tensor + AMP smoke test
    device = torch.device("cuda:0")
    x = torch.randn(4, 3, 224, 224, device=device)
    with torch.amp.autocast("cuda"):
        y = torch.nn.functional.conv2d(x, torch.randn(8, 3, 3, 3, device=device), padding=1)
    torch.cuda.synchronize()
    mem = get_gpu_memory_stats()
    del x, y
    clear_cuda_cache()

    print("\nCUDA AMP Smoke Test: PASSED")
    print(f"  Peak allocated during test: {mem['max_allocated_mb']} MB / {mem['total_mb']} MB")

    report = {"cuda_info": info, "smoke_test_passed": True, "smoke_test_memory_mb": mem}
    out_path = PROJECT_ROOT / "results" / "benchmarks" / "gpu_check.json"
    save_json(report, out_path)
    print(f"Saved GPU verification report to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
