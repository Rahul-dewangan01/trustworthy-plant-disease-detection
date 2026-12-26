"""Master execution pipeline running Steps 1-13 end-to-end."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run_stage(script_rel: str, extra_args: List[str] | None = None) -> None:
    cmd = [sys.executable, str(PROJECT_ROOT / script_rel)]
    if extra_args:
        cmd.extend(extra_args)
    print("\n" + "=" * 72)
    print(f"RUNNING: {' '.join(cmd)}")
    print("=" * 72)
    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Stage '{script_rel}' failed with exit code {res.returncode}.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute complete Trustworthy Plant Disease Robustness pipeline.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override for training/ablation.")
    parser.add_argument("--skip-data-prep", action="store_true", help="Skip dataset preparation if manifests exist.")
    parser.add_argument("--extend-ablation", action="store_true", help="Extend A2/A5 ablations to secondary architectures.")
    args = parser.parse_args()

    _run_stage("scripts/setup_environment.py")
    _run_stage("scripts/check_gpu.py")

    if not args.skip_data_prep:
        _run_stage("scripts/prepare_data.py")

    train_args = ["--epochs", str(args.epochs)] if args.epochs is not None else []
    _run_stage("scripts/train_all.py", train_args)

    ablation_args = list(train_args)
    if args.extend_ablation:
        ablation_args.append("--extend-best-to-all")
    _run_stage("scripts/run_ablation.py", ablation_args)

    _run_stage("scripts/evaluate_all.py")
    _run_stage("scripts/calibrate.py")
    _run_stage("scripts/generate_report.py")

    print("\nPipeline complete! Launch the Gradio app with:")
    print("  python app/app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
