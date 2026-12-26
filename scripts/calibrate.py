"""Steps 9, 10, 11: Temperature Scaling, MC-Dropout, Selective Rejection, and Explainability."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration.ece import compute_calibration_metrics
from src.calibration.mc_dropout import mc_dropout_predict_loader
from src.calibration.rejection import evaluate_rejection_thresholds, plot_risk_coverage_curve
from src.calibration.reliability_diagram import plot_reliability_diagram
from src.calibration.temperature_scaling import TemperatureScaler, softmax_numpy
from src.data.background_replacement import extract_leaf_mask
from src.data.dataset import ManifestImageDataset
from src.data.preprocessing import build_eval_transform
from src.evaluation.architecture_comparison import build_architecture_comparison
from src.evaluation.evaluate import predict_loader
from src.explainability.attention_rollout import explain_image_attention
from src.explainability.gradcam import explain_image_gradcam
from src.explainability.shortcut_analysis import compute_leaf_focus_metrics, run_shortcut_comparison
from src.explainability.visualization import save_explanation_panel
from src.models.model_factory import create_model
from src.models.model_utils import load_model_weights
from src.utils.device import clear_cuda_cache, get_device, verify_cuda_environment
from src.utils.helpers import ensure_dir, load_json, load_project_configs, save_json
from src.utils.logger import get_logger


def _get_ckpt(root: Path, cfg: Dict[str, Any], arch: str, ablation_id: str) -> Path | None:
    if ablation_id == "A0_baseline":
        p = root / cfg["paths"]["checkpoints_dir"] / arch / "best.pt"
        if p.exists():
            return p
    p2 = root / cfg["paths"]["experiments_dir"] / ablation_id / arch / "best.pt"
    return p2 if p2.exists() else None


def main() -> int:
    cfg = load_project_configs()
    root = Path(cfg["project_root"])
    logger = get_logger("scripts.calibrate", log_file=root / "results" / "calibrate.log")

    require_cuda = bool(cfg["project"].get("require_cuda", True))
    verify_cuda_environment(require_cuda=require_cuda)
    device = get_device(require_cuda=require_cuda)

    mapping = load_json(root / cfg["dataset"]["class_mapping_file"])
    class_names: List[str] = mapping["classes"]
    num_classes = len(class_names)

    pd_df = pd.read_csv(root / cfg["dataset"]["plantdoc_manifest"])
    cal_df = pd_df[pd_df["split"] == "calibration"].reset_index(drop=True)
    ood_df = pd_df[pd_df["split"] == "ood_test"].reset_index(drop=True)

    eval_tf = build_eval_transform(
        image_size=int(cfg["dataset"]["image_size"]),
        mean=cfg["dataset"]["imagenet_mean"],
        std=cfg["dataset"]["imagenet_std"],
    )
    cal_ds = ManifestImageDataset(cal_df, transform=eval_tf, root_dir=root)
    ood_ds = ManifestImageDataset(ood_df, transform=eval_tf, root_dir=root)

    results_dir = root / cfg["paths"]["results_dir"]
    cal_cfg = cfg["calibration"]
    n_bins = int(cal_cfg["num_bins"])
    mc_passes = int(cal_cfg["mc_dropout_passes"])
    thresholds = [float(t) for t in cal_cfg["threshold_sweep"]]
    default_thr = float(cal_cfg["default_rejection_threshold"])
    batch_size = int(cfg["training"]["initial_batch_size"])
    num_workers = int(cfg["training"]["num_workers"])
    amp = bool(cfg["training"]["amp"])

    # Candidate models: all 3 baselines + primary model's A5_combined (if trained)
    candidates = [(arch, "A0_baseline") for arch in cfg["models"]["architectures"]]
    primary_model = cfg["ablations"]["primary_model"]
    if _get_ckpt(root, cfg, primary_model, "A5_combined") is not None:
        candidates.append((primary_model, "A5_combined"))

    cal_rows = []
    rej_rows = []
    risk_curves: Dict[str, pd.DataFrame] = {}
    temps_saved: Dict[str, Any] = {}
    arch_extra_metrics: Dict[str, Dict[str, Any]] = {}

    for arch, abl_id in candidates:
        ckpt_path = _get_ckpt(root, cfg, arch, abl_id)
        if ckpt_path is None:
            continue

        tag = f"{arch}_{abl_id}"
        display = f"{cfg['models']['registry'][arch]['display_name']} ({abl_id})"
        logger.info(f"Calibrating & running MC-Dropout for {display}")

        model = create_model(arch, num_classes=num_classes, pretrained=False, device=device)
        load_model_weights(model, ckpt_path, device=device)

        # 1. Fit temperature strictly on held-out PlantDoc calibration subset
        cal_logits, _, _, cal_targets = predict_loader(model, cal_ds, device, batch_size, num_workers, amp)
        scaler = TemperatureScaler()
        fit_info = scaler.fit(
            cal_logits,
            cal_targets,
            lr=float(cal_cfg["temperature_lr"]),
            max_iter=int(cal_cfg["temperature_max_iter"]),
        )
        temp_path = results_dir / "calibration" / f"temperature_{tag}.json"
        scaler.save(temp_path, extra_metadata=fit_info)
        temps_saved[tag] = fit_info

        # 2. Evaluate calibration BEFORE & AFTER temperature scaling on disjoint OOD test set
        ood_logits, ood_probs_before, _, ood_targets = predict_loader(model, ood_ds, device, batch_size, num_workers, amp)
        ood_probs_after = scaler.predict_probs(ood_logits)

        ece_before = compute_calibration_metrics(ood_probs_before, ood_targets, n_bins=n_bins)
        ece_after = compute_calibration_metrics(ood_probs_after, ood_targets, n_bins=n_bins)

        cal_rows.append(
            {
                "model": arch,
                "ablation_id": abl_id,
                "temperature": fit_info["temperature"],
                "ece_before": ece_before["ece"],
                "ece_after": ece_after["ece"],
                "mce_before": ece_before["mce"],
                "mce_after": ece_after["mce"],
                "nll_before": ece_before["nll"],
                "nll_after": ece_after["nll"],
                "brier_before": ece_before["brier_score"],
                "brier_after": ece_after["brier_score"],
            }
        )

        # Save reliability diagrams per model, and canonical filenames for best/primary model
        plot_reliability_diagram(
            ood_probs_before,
            ood_targets,
            results_dir / "calibration" / f"reliability_before_{tag}.png",
            title=f"{display} — Before Temperature Scaling",
            n_bins=n_bins,
        )
        plot_reliability_diagram(
            ood_probs_after,
            ood_targets,
            results_dir / "calibration" / f"reliability_after_{tag}.png",
            title=f"{display} — After Temperature Scaling (T={fit_info['temperature']:.2f})",
            n_bins=n_bins,
        )

        if arch == primary_model and (abl_id == "A5_combined" or "A5_combined" not in [a for _, a in candidates]):
            plot_reliability_diagram(
                ood_probs_before,
                ood_targets,
                results_dir / "calibration" / "reliability_before.png",
                title=f"{display} — Reliability Before Calibration",
                n_bins=n_bins,
            )
            plot_reliability_diagram(
                ood_probs_after,
                ood_targets,
                results_dir / "calibration" / "reliability_after.png",
                title=f"{display} — Reliability After Calibration (T={fit_info['temperature']:.2f})",
                n_bins=n_bins,
            )

        # 3. MC-Dropout uncertainty estimation
        mc_res = mc_dropout_predict_loader(
            model=model,
            dataset=ood_ds,
            device=device,
            n_passes=mc_passes,
            temperature=scaler.temperature,
            batch_size=batch_size,
            num_workers=num_workers,
            amp=amp,
        )
        mc_probs = mc_res["mean_probs"]
        pred_entropy = mc_res["predictive_entropy"]
        mean_entropy = float(np.mean(pred_entropy))
        mean_mi = float(np.mean(mc_res["mutual_information"]))
        mean_std = float(np.mean(mc_res["predicted_class_std"]))

        # 4. Selective prediction / confidence rejection sweep
        rej = evaluate_rejection_thresholds(
            probs=ood_probs_after,
            targets=ood_targets,
            thresholds=thresholds,
            uncertainty_scores=pred_entropy,
        )
        curve_df = pd.DataFrame(rej["rows"])
        curve_df["model"] = arch
        curve_df["ablation_id"] = abl_id
        curve_df["mean_mc_entropy"] = round(mean_entropy, 5)
        curve_df["mean_mc_mi"] = round(mean_mi, 5)
        curve_df["mean_mc_std"] = round(mean_std, 5)
        risk_curves[display] = curve_df
        rej_rows.extend(curve_df.to_dict(orient="records"))

        # Record metrics at default rejection threshold for architecture comparison
        if abl_id == "A0_baseline":
            default_row = next((r for r in rej["rows"] if abs(r["threshold"] - default_thr) < 1e-3), rej["rows"][len(rej["rows"]) // 2])
            arch_extra_metrics[arch] = {
                "temperature": fit_info["temperature"],
                "ece_before": ece_before["ece"],
                "ece_after": ece_after["ece"],
                "mc_mean_entropy": round(mean_entropy, 4),
                "rejection_auroc": rej["auroc_confidence"],
                "accepted_acc_at_thr": default_row["accepted_accuracy"],
                "coverage_at_thr": default_row["coverage"],
            }

        del model
        clear_cuda_cache()

    if cal_rows:
        pd.DataFrame(cal_rows).to_csv(results_dir / "metrics" / "calibration_metrics.csv", index=False)
        save_json(cal_rows, results_dir / "metrics" / "calibration_metrics.json")
        save_json(temps_saved, results_dir / "calibration" / "temperatures.json")

    if rej_rows:
        pd.DataFrame(rej_rows).to_csv(results_dir / "metrics" / "rejection_metrics.csv", index=False)
        save_json(rej_rows, results_dir / "metrics" / "rejection_metrics.json")
        plot_risk_coverage_curve(risk_curves, results_dir / "calibration" / "risk_coverage.png")

    # Merge calibration & rejection metrics into architecture_comparison.csv
    arch_csv = results_dir / "metrics" / "architecture_comparison.csv"
    if arch_csv.exists() and arch_extra_metrics:
        arch_df = pd.read_csv(arch_csv)
        for col in ("temperature", "ece_before", "ece_after", "mc_mean_entropy", "rejection_auroc", "accepted_acc_at_thr", "coverage_at_thr"):
            arch_df[col] = arch_df["model"].map(lambda m: arch_extra_metrics.get(m, {}).get(col))
        build_architecture_comparison(
            arch_df.to_dict(orient="records"),
            csv_path=arch_csv,
            json_path=results_dir / "metrics" / "architecture_comparison.json",
        )

    # ------------------------------------------------------------------
    # 5. Grad-CAM, Attention Rollout, and Shortcut Learning Analysis
    # ------------------------------------------------------------------
    logger.info("Generating Grad-CAM, Attention Rollout, and Shortcut Learning comparisons...")
    n_samples = int(cfg["explainability"]["samples_per_category"])
    gradcam_dir = results_dir / "gradcam"
    correct_dir = ensure_dir(gradcam_dir / "correct_predictions")
    incorrect_dir = ensure_dir(gradcam_dir / "incorrect_predictions")
    compare_dir = ensure_dir(gradcam_dir / "comparison")

    # Explainability on all baseline architectures (selected diverse OOD images)
    for arch in cfg["models"]["architectures"]:
        ckpt_path = _get_ckpt(root, cfg, arch, "A0_baseline")
        if ckpt_path is None:
            continue
        model = create_model(arch, num_classes=num_classes, pretrained=False, device=device)
        load_model_weights(model, ckpt_path, device=device)
        is_vit = cfg["models"]["registry"][arch]["family"] == "ViT"
        method_name = "Attention Rollout" if is_vit else "Grad-CAM"

        saved_correct, saved_incorrect = 0, 0
        for idx in range(len(ood_df)):
            if saved_correct >= n_samples and saved_incorrect >= n_samples:
                break
            row = ood_df.iloc[idx]
            img_path = root / str(row["image_path"])
            true_idx = int(row["label"])
            true_lbl = class_names[true_idx]

            with Image.open(img_path) as im:
                rgb_224 = np.array(im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR))
                inp = eval_tf(im.convert("RGB")).unsqueeze(0).to(device)

            if is_vit:
                hm, pred_idx, logits = explain_image_attention(
                    model,
                    inp,
                    head_fusion=cfg["explainability"]["attention_head_fusion"],
                    discard_ratio=float(cfg["explainability"]["attention_discard_ratio"]),
                )
            else:
                hm, pred_idx, logits = explain_image_gradcam(model, arch, inp)

            probs = softmax_numpy(logits.float().cpu().numpy())[0]
            conf = float(probs[pred_idx])
            pred_lbl = class_names[pred_idx]
            leaf_mask, _ = extract_leaf_mask(rgb_224)
            focus = compute_leaf_focus_metrics(hm, leaf_mask)["inside_leaf_ratio"]

            if pred_idx == true_idx and saved_correct < n_samples:
                save_explanation_panel(
                    rgb_224,
                    hm,
                    correct_dir / f"{arch}_correct_{saved_correct:02d}.png",
                    true_label=true_lbl,
                    pred_label=pred_lbl,
                    confidence=conf,
                    method_name=method_name,
                    leaf_focus_ratio=focus,
                )
                saved_correct += 1
            elif pred_idx != true_idx and saved_incorrect < n_samples:
                save_explanation_panel(
                    rgb_224,
                    hm,
                    incorrect_dir / f"{arch}_incorrect_{saved_incorrect:02d}.png",
                    true_label=true_lbl,
                    pred_label=pred_lbl,
                    confidence=conf,
                    method_name=method_name,
                    leaf_focus_ratio=focus,
                )
                saved_incorrect += 1

        del model
        clear_cuda_cache()

    # Quantitative Shortcut Comparison: A0_baseline vs A5_combined (or A2) on primary model
    a0_ckpt = _get_ckpt(root, cfg, primary_model, "A0_baseline")
    aug_id = "A5_combined" if _get_ckpt(root, cfg, primary_model, "A5_combined") is not None else "A2_background_replacement"
    aug_ckpt = _get_ckpt(root, cfg, primary_model, aug_id)

    if a0_ckpt is not None and aug_ckpt is not None:
        m_base = create_model(primary_model, num_classes=num_classes, pretrained=False, device=device)
        load_model_weights(m_base, a0_ckpt, device=device)
        m_aug = create_model(primary_model, num_classes=num_classes, pretrained=False, device=device)
        load_model_weights(m_aug, aug_ckpt, device=device)

        shortcut_records = []
        sample_indices = np.linspace(0, len(ood_df) - 1, num=min(24, len(ood_df)), dtype=int)
        for i, idx in enumerate(sample_indices):
            row = ood_df.iloc[int(idx)]
            img_path = root / str(row["image_path"])
            true_lbl = class_names[int(row["label"])]
            with Image.open(img_path) as im:
                rgb_224 = np.array(im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR))
                inp = eval_tf(im.convert("RGB")).unsqueeze(0).to(device)

            hm_base, pred_b, _ = explain_image_gradcam(m_base, primary_model, inp)
            hm_aug, pred_a, _ = explain_image_gradcam(m_aug, primary_model, inp)

            comp = run_shortcut_comparison(
                image_rgb=rgb_224,
                baseline_heatmap=hm_base,
                augmented_heatmap=hm_aug,
                output_path=compare_dir / f"shortcut_{primary_model}_{i:02d}.png",
                true_label=true_lbl,
                baseline_pred=class_names[pred_b],
                augmented_pred=class_names[pred_a],
                baseline_name="A0 Baseline",
                augmented_name=aug_id,
            )
            shortcut_records.append(
                {
                    "sample_index": int(idx),
                    "true_label": true_lbl,
                    "baseline_pred": class_names[pred_b],
                    "augmented_pred": class_names[pred_a],
                    "baseline_inside_leaf": comp["baseline"]["inside_leaf_ratio"],
                    "augmented_inside_leaf": comp["augmented"]["inside_leaf_ratio"],
                    "baseline_top20_inside": comp["baseline"]["top20_inside_leaf_ratio"],
                    "augmented_top20_inside": comp["augmented"]["top20_inside_leaf_ratio"],
                }
            )

        sc_df = pd.DataFrame(shortcut_records)
        sc_df.to_csv(results_dir / "metrics" / "shortcut_analysis.csv", index=False)
        summary_sc = {
            "primary_model": primary_model,
            "augmented_config": aug_id,
            "num_samples": len(sc_df),
            "mean_baseline_inside_leaf_ratio": round(float(sc_df["baseline_inside_leaf"].mean()), 4),
            "mean_augmented_inside_leaf_ratio": round(float(sc_df["augmented_inside_leaf"].mean()), 4),
            "mean_baseline_top20_inside": round(float(sc_df["baseline_top20_inside"].mean()), 4),
            "mean_augmented_top20_inside": round(float(sc_df["augmented_top20_inside"].mean()), 4),
        }
        save_json(summary_sc, results_dir / "metrics" / "shortcut_analysis_summary.json")
        del m_base, m_aug
        clear_cuda_cache()

    logger.info("Calibration, uncertainty, rejection, and explainability steps complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
