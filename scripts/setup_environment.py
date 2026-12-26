"""Step 1: Environment and dependency verification script."""

from __future__ import annotations

import importlib
import platform
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.device import verify_cuda_environment
from src.utils.helpers import load_project_configs, save_json

REQUIRED_PACKAGES = [
    ("torch", "PyTorch"),
    ("torchvision", "TorchVision"),
    ("timm", "PyTorch Image Models (timm)"),
    ("numpy", "NumPy"),
    ("pandas", "Pandas"),
    ("sklearn", "scikit-learn"),
    ("scipy", "SciPy"),
    ("skimage", "scikit-image"),
    ("cv2", "OpenCV"),
    ("PIL", "Pillow"),
    ("matplotlib", "Matplotlib"),
    ("seaborn", "Seaborn"),
    ("yaml", "PyYAML"),
    ("tqdm", "tqdm"),
    ("thop", "THOP (FLOPs counter)"),
    ("gradio", "Gradio"),
]


def main() -> int:
    print("=" * 72)
    print("STEP 1: ENVIRONMENT VERIFICATION")
    print("=" * 72)
    print(f"OS: {platform.platform()}")
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")

    missing = []
    versions = {}
    for mod_name, label in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "installed")
            versions[mod_name] = str(ver)
            print(f"  [OK] {label:<30} {ver}")
        except ImportError as exc:
            missing.append((mod_name, str(exc)))
            print(f"  [MISSING] {label:<25} ({exc})")

    cfg = load_project_configs()
    require_cuda = bool(cfg.get("project", {}).get("require_cuda", True))
    gpu_info = verify_cuda_environment(require_cuda=require_cuda)
    print("\nCUDA / GPU Summary:")
    for k, v in gpu_info.items():
        print(f"  {k}: {v}")

    report = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "packages": versions,
        "missing": missing,
        "gpu": gpu_info,
    }
    out_path = PROJECT_ROOT / "results" / "benchmarks" / "environment_check.json"
    save_json(report, out_path)
    print(f"\nSaved environment verification report to: {out_path}")

    if missing:
        print("\nERROR: Missing required packages. Run: pip install -r requirements.txt")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
