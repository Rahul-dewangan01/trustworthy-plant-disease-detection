"""Step 7: Run controlled A0-A5 augmentation ablation experiments."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.train import run_training_experiment
from src.utils.helpers import ensure_dir, load_project_configs, save_json
from src.utils.logger import get_logger


def main() -> int:
    parser = argparse.ArgumentParser(description="Run A0-A5 augmentation ablation study.")
    parser.add_argument("--model", type=str, default=None, help="Target architecture (default: primary_model).")
    parser.add_argument(
        "--ablations",
        nargs="+",
        default=None,
        help="Specific ablation IDs to run (default: A0_baseline through A5_combined).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count.")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--extend-best-to-all",
        action="store_true",
        help="Also run A2_background_replacement and A5_combined on secondary architectures.",
    )
    args = parser.parse_args()

    cfg = load_project_configs()
    root = Path(cfg["project_root"])
    logger = get_logger("scripts.run_ablation", log_file=root / "results" / "run_ablation.log")

    primary_model = args.model or cfg["ablations"]["primary_model"]
    all_ablation_ids = list(cfg["ablations"]["configs"].keys())
    ablation_ids = args.ablations if args.ablations else all_ablation_ids

    results = {}
    for abl_id in ablation_ids:
        exp_dir = ensure_dir(root / cfg["paths"]["experiments_dir"] / abl_id / primary_model)
        # Reuse baseline checkpoint for A0_baseline if already trained under checkpoints/<model>/
        if abl_id == "A0_baseline" and not (exp_dir / "best.pt").exists():
            base_dir = root / cfg["paths"]["checkpoints_dir"] / primary_model
            if (base_dir / "completed.json").exists() and (base_dir / "best.pt").exists():
                logger.info(f"Linking/copying completed baseline checkpoint for {primary_model} into {exp_dir}")
                for fname in ("best.pt", "last.pt", "history.csv", "history.json", "completed.json"):
                    src_f = base_dir / fname
                    if src_f.exists():
                        shutil.copy2(src_f, exp_dir / fname)

        logger.info(f"=== Running ablation {abl_id} on {primary_model} ===")
        res = run_training_experiment(
            arch_name=primary_model,
            ablation_id=abl_id,
            epochs=args.epochs,
            resume=not args.no_resume,
            output_dir=exp_dir,
        )
        results[f"{primary_model}:{abl_id}"] = res

    if args.extend_best_to_all:
        for sec_model in cfg["ablations"].get("secondary_models", []):
            for abl_id in ("A2_background_replacement", "A5_combined"):
                exp_dir = ensure_dir(root / cfg["paths"]["experiments_dir"] / abl_id / sec_model)
                logger.info(f"=== Extending {abl_id} to {sec_model} ===")
                res = run_training_experiment(
                    arch_name=sec_model,
                    ablation_id=abl_id,
                    epochs=args.epochs,
                    resume=not args.no_resume,
                    output_dir=exp_dir,
                )
                results[f"{sec_model}:{abl_id}"] = res

    save_json(results, root / cfg["paths"]["results_dir"] / "metrics" / "ablation_training_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
