"""Step 5: Train all baseline models (ResNet-50, EfficientNet-B0, DeiT-Tiny) on PlantVillage."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.train import run_training_experiment
from src.utils.helpers import load_json, load_project_configs, save_json
from src.utils.logger import get_logger
from src.utils.plotting import plot_training_curves


def main() -> int:
    parser = argparse.ArgumentParser(description="Train baseline CNN and ViT models.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Subset of architectures to train (default: all configured architectures).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count.")
    parser.add_argument("--no-resume", action="store_true", help="Restart training even if checkpoints exist.")
    args = parser.parse_args()

    cfg = load_project_configs()
    root = Path(cfg["project_root"])
    logger = get_logger("scripts.train_all", log_file=root / "results" / "train_all.log")

    models: List[str] = args.models if args.models else list(cfg["models"]["architectures"])
    histories = {}
    summaries = {}

    for arch in models:
        logger.info(f"=== Training baseline (A0) for {arch} ===")
        res = run_training_experiment(
            arch_name=arch,
            ablation_id="A0_baseline",
            epochs=args.epochs,
            resume=not args.no_resume,
        )
        display = cfg["models"]["registry"][arch]["display_name"]
        histories[display] = res.get("history", [])
        summaries[arch] = res

    # Also include any already-completed models in curves if only a subset was passed
    for arch in cfg["models"]["architectures"]:
        display = cfg["models"]["registry"][arch]["display_name"]
        if display not in histories:
            hist_path = root / cfg["paths"]["checkpoints_dir"] / arch / "history.json"
            if hist_path.exists():
                histories[display] = load_json(hist_path)

    if histories:
        plot_training_curves(
            histories=histories,
            loss_output_path=root / cfg["paths"]["results_dir"] / "plots" / "training_loss.png",
            acc_output_path=root / cfg["paths"]["results_dir"] / "plots" / "validation_accuracy.png",
        )
        logger.info("Saved training_loss.png and validation_accuracy.png")

    save_json(summaries, root / cfg["paths"]["results_dir"] / "metrics" / "baseline_training_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
