"""Steps 6 & 8: Evaluate baseline models and A0-A5 ablations on PlantVillage and PlantDoc."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import ManifestImageDataset
from src.data.preprocessing import build_eval_transform
from src.evaluation.architecture_comparison import build_architecture_comparison
from src.evaluation.confusion_matrix import plot_confusion_matrix
from src.evaluation.domain_gap import compute_domain_gap
from src.evaluation.evaluate import evaluate_model
from src.evaluation.inference_benchmark import benchmark_inference
from src.models.model_factory import create_model
from src.models.model_utils import compute_flops, count_parameters, load_model_weights
from src.utils.device import clear_cuda_cache, get_device, verify_cuda_environment
from src.utils.helpers import load_json, load_project_configs, save_json
from src.utils.logger import get_logger
from src.utils.plotting import (
    plot_ablation_comparison,
    plot_architecture_comparison,
    plot_generalization_gap,
)


def _find_checkpoint(root: Path, cfg: Dict[str, Any], arch_name: str, ablation_id: str) -> Path | None:
    if ablation_id == "A0_baseline":
        p1 = root / cfg["paths"]["checkpoints_dir"] / arch_name / "best.pt"
        if p1.exists():
            return p1
    p2 = root / cfg["paths"]["experiments_dir"] / ablation_id / arch_name / "best.pt"
    if p2.exists():
        return p2
    return None


def main() -> int:
    cfg = load_project_configs()
    root = Path(cfg["project_root"])
    logger = get_logger("scripts.evaluate_all", log_file=root / "results" / "evaluate_all.log")

    require_cuda = bool(cfg["project"].get("require_cuda", True))
    verify_cuda_environment(require_cuda=require_cuda)
    device = get_device(require_cuda=require_cuda)

    mapping = load_json(root / cfg["dataset"]["class_mapping_file"])
    class_names: List[str] = mapping["classes"]
    num_classes = len(class_names)

    pv_df = pd.read_csv(root / cfg["dataset"]["plantvillage_manifest"])
    pd_df = pd.read_csv(root / cfg["dataset"]["plantdoc_manifest"])

    eval_tf = build_eval_transform(
        image_size=int(cfg["dataset"]["image_size"]),
        mean=cfg["dataset"]["imagenet_mean"],
        std=cfg["dataset"]["imagenet_std"],
    )

    pv_val_ds = ManifestImageDataset(pv_df[pv_df["split"] == "val"], transform=eval_tf, root_dir=root)
    pv_test_ds = ManifestImageDataset(pv_df[pv_df["split"] == "test"], transform=eval_tf, root_dir=root)
    pd_ood_ds = ManifestImageDataset(pd_df[pd_df["split"] == "ood_test"], transform=eval_tf, root_dir=root)

    results_dir = root / cfg["paths"]["results_dir"]
    batch_size = int(cfg["training"]["initial_batch_size"])
    num_workers = int(cfg["training"]["num_workers"])
    amp = bool(cfg["training"]["amp"])

    # ------------------------------------------------------------------
    # 1. Baseline Architecture Evaluation (ResNet-50, EfficientNet-B0, DeiT-Tiny)
    # ------------------------------------------------------------------
    baseline_rows = []
    per_class_reports = {}

    for arch in cfg["models"]["architectures"]:
        ckpt_path = _find_checkpoint(root, cfg, arch, "A0_baseline")
        if ckpt_path is None:
            logger.warning(f"No A0_baseline checkpoint found for {arch}. Skipping.")
            continue

        display_name = cfg["models"]["registry"][arch]["display_name"]
        logger.info(f"Evaluating baseline {display_name} from {ckpt_path}")
        model = create_model(arch, num_classes=num_classes, pretrained=False, device=device)
        load_model_weights(model, ckpt_path, device=device)

        param_stats = count_parameters(model)
        flop_stats = compute_flops(model, device=device)
        bench_stats = benchmark_inference(model, device=device, batch_size=1, amp=amp)

        pv_val_res = evaluate_model(model, pv_val_ds, class_names, device, batch_size, num_workers, amp)
        pv_test_res = evaluate_model(model, pv_test_ds, class_names, device, batch_size, num_workers, amp)
        pd_ood_res = evaluate_model(model, pd_ood_ds, class_names, device, batch_size, num_workers, amp)

        gap = compute_domain_gap(pv_test_res["metrics"], pd_ood_res["metrics"])

        cm_path = results_dir / "confusion_matrices" / f"{arch}.png"
        plot_confusion_matrix(
            pd_ood_res["targets"],
            pd_ood_res["preds"],
            class_names,
            cm_path,
            title=f"{display_name} (Baseline) — PlantDoc OOD Confusion Matrix",
        )

        row = {
            "model": arch,
            "display_name": display_name,
            "family": cfg["models"]["registry"][arch]["family"],
            "pv_val_acc": pv_val_res["metrics"]["accuracy"],
            "pv_val_macro_f1": pv_val_res["metrics"]["macro_f1"],
            "pv_test_acc": pv_test_res["metrics"]["accuracy"],
            "pv_test_macro_f1": pv_test_res["metrics"]["macro_f1"],
            "pd_ood_acc": pd_ood_res["metrics"]["accuracy"],
            "pd_ood_macro_f1": pd_ood_res["metrics"]["macro_f1"],
            "pd_ood_precision": pd_ood_res["metrics"]["precision_macro"],
            "pd_ood_recall": pd_ood_res["metrics"]["recall_macro"],
            "generalization_gap": gap["generalization_gap"],
            "macro_f1_gap": gap["macro_f1_gap"],
            "relative_drop_pct": gap["relative_drop_pct"],
            "total_params": param_stats["total_params"],
            "params_m": round(param_stats["total_params"] / 1e6, 2),
            "gflops": flop_stats["gflops"],
            "inference_ms": bench_stats["mean_latency_ms"],
            "throughput_img_s": bench_stats["throughput_img_s"],
        }
        baseline_rows.append(row)
        per_class_reports[arch] = {
            "pv_test_per_class_f1": pv_test_res["metrics"]["per_class_f1"],
            "pd_ood_per_class_f1": pd_ood_res["metrics"]["per_class_f1"],
        }

        del model
        clear_cuda_cache()

    if baseline_rows:
        base_df = pd.DataFrame(baseline_rows)
        base_df.to_csv(results_dir / "metrics" / "baseline_metrics.csv", index=False)
        save_json(baseline_rows, results_dir / "metrics" / "baseline_metrics.json")
        save_json(per_class_reports, results_dir / "metrics" / "baseline_per_class_f1.json")

        build_architecture_comparison(
            baseline_rows,
            csv_path=results_dir / "metrics" / "architecture_comparison.csv",
            json_path=results_dir / "metrics" / "architecture_comparison.json",
        )
        plot_architecture_comparison(base_df, results_dir / "plots" / "architecture_comparison.png")
        plot_generalization_gap(base_df, results_dir / "plots" / "generalization_gap.png")
        logger.info("Saved baseline_metrics, architecture_comparison, and plots.")

    # ------------------------------------------------------------------
    # 2. Augmentation Ablation Evaluation (A0-A5 on primary model + any extended models)
    # ------------------------------------------------------------------
    primary_model = cfg["ablations"]["primary_model"]
    ablation_rows = []
    a0_ood_acc = None

    for abl_id, abl_cfg in cfg["ablations"]["configs"].items():
        ckpt_path = _find_checkpoint(root, cfg, primary_model, abl_id)
        if ckpt_path is None:
            logger.warning(f"Missing checkpoint for {primary_model} / {abl_id}. Skipping.")
            continue

        logger.info(f"Evaluating ablation {abl_id} ({primary_model})")
        model = create_model(primary_model, num_classes=num_classes, pretrained=False, device=device)
        load_model_weights(model, ckpt_path, device=device)

        pv_test_res = evaluate_model(model, pv_test_ds, class_names, device, batch_size, num_workers, amp)
        pd_ood_res = evaluate_model(model, pd_ood_ds, class_names, device, batch_size, num_workers, amp)
        gap = compute_domain_gap(pv_test_res["metrics"], pd_ood_res["metrics"])

        if abl_id == "A0_baseline":
            a0_ood_acc = pd_ood_res["metrics"]["accuracy"]

        ood_imp = (
            round(pd_ood_res["metrics"]["accuracy"] - a0_ood_acc, 5)
            if a0_ood_acc is not None
            else 0.0
        )

        ablation_rows.append(
            {
                "config_id": abl_id,
                "config_name": abl_cfg["name"],
                "model": primary_model,
                "pv_test_acc": pv_test_res["metrics"]["accuracy"],
                "pv_test_macro_f1": pv_test_res["metrics"]["macro_f1"],
                "pd_ood_acc": pd_ood_res["metrics"]["accuracy"],
                "pd_ood_macro_f1": pd_ood_res["metrics"]["macro_f1"],
                "generalization_gap": gap["generalization_gap"],
                "ood_improvement": ood_imp,
            }
        )
        del model
        clear_cuda_cache()

    if ablation_rows:
        abl_df = pd.DataFrame(ablation_rows)
        abl_df.to_csv(results_dir / "metrics" / "ablation_results.csv", index=False)
        save_json(ablation_rows, results_dir / "metrics" / "ablation_results.json")
        plot_ablation_comparison(abl_df, results_dir / "plots" / "ablation_comparison.png")
        logger.info("Saved ablation_results.csv and ablation_comparison.png")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
