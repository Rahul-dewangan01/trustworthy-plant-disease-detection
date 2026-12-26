"""Step 13: Automatically generate docs/results_summary.md and Markdown tables from measured outputs."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.helpers import ensure_dir, load_json, load_project_configs


def _df_to_md(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def main() -> int:
    cfg = load_project_configs()
    root = Path(cfg["project_root"])
    res_dir = root / cfg["paths"]["results_dir"]
    docs_dir = ensure_dir(root / cfg["paths"]["docs_dir"])
    tables_dir = ensure_dir(res_dir / "tables")

    gpu_info = load_json(res_dir / "benchmarks" / "gpu_check.json") if (res_dir / "benchmarks" / "gpu_check.json").exists() else {}
    ds_stats = load_json(root / cfg["dataset"]["dataset_stats_file"]) if (root / cfg["dataset"]["dataset_stats_file"]).exists() else {}

    arch_csv = res_dir / "metrics" / "architecture_comparison.csv"
    abl_csv = res_dir / "metrics" / "ablation_results.csv"
    cal_csv = res_dir / "metrics" / "calibration_metrics.csv"
    rej_csv = res_dir / "metrics" / "rejection_metrics.csv"
    sc_json = res_dir / "metrics" / "shortcut_analysis_summary.json"

    lines = [
        "# Experimental Results Summary",
        "",
        "> Automatically generated strictly from measured experimental logs, CSVs, and JSON outputs.",
        "",
        "## 1. Experimental Setup",
        "",
    ]

    cuda_meta = gpu_info.get("cuda_info", {})
    if cuda_meta:
        lines.extend([
            f"- **GPU**: {cuda_meta.get('device_name', 'N/A')} ({cuda_meta.get('total_vram_gb', 'N/A')} GB VRAM)",
            f"- **PyTorch / CUDA**: {cuda_meta.get('torch_version', 'N/A')} (CUDA {cuda_meta.get('cuda_compiled_version', 'N/A')})",
            f"- **Training Precision**: AMP Mixed Precision (`{cfg['training']['amp']}`), Initial Batch Size `{cfg['training']['initial_batch_size']}`",
            f"- **Optimizer & Schedule**: AdamW + Cosine Annealing (label smoothing `{cfg['training']['loss']['label_smoothing']}`, seed `{cfg['project']['seed']}`)",
            "",
        ])

    if ds_stats:
        lines.extend([
            "## 2. Dataset Statistics",
            "",
            f"- **Mapped Common Classes**: {ds_stats.get('num_mapped_classes', 'N/A')}",
            f"- **PlantVillage (Mapped Lab Domain)**: {ds_stats.get('plantvillage_total_mapped', 'N/A')} images "
            f"(Train: {ds_stats.get('plantvillage_splits', {}).get('train', 'N/A')}, "
            f"Val: {ds_stats.get('plantvillage_splits', {}).get('val', 'N/A')}, "
            f"In-Domain Test: {ds_stats.get('plantvillage_splits', {}).get('test', 'N/A')})",
            f"- **PlantDoc (Mapped Field Domain)**: {ds_stats.get('plantdoc_total_mapped', 'N/A')} images "
            f"(Calibration Subset: {ds_stats.get('plantdoc_splits', {}).get('calibration', 'N/A')}, "
            f"Disjoint OOD Test: {ds_stats.get('plantdoc_splits', {}).get('ood_test', 'N/A')})",
            f"- **Corrupted / Unreadable Images Skipped**: PlantVillage={ds_stats.get('plantvillage_corrupted', 0)}, PlantDoc={ds_stats.get('plantdoc_corrupted', 0)}",
            "",
        ])

    if arch_csv.exists():
        arch_df = pd.read_csv(arch_csv)
        arch_md = _df_to_md(arch_df)
        (tables_dir / "architecture_comparison.md").write_text(arch_md, encoding="utf-8")
        best_row = arch_df.sort_values("pd_ood_acc", ascending=False).iloc[0]
        lines.extend([
            "## 3. Architecture Comparison & Lab-to-Field Generalization Gap",
            "",
            arch_md,
            "",
            f"- **Best Baseline Architecture on PlantDoc OOD**: **{best_row['display_name']}** "
            f"(PlantDoc OOD Accuracy = {best_row['pd_ood_acc']*100:.2f}%, Macro-F1 = {best_row['pd_ood_macro_f1']*100:.2f}%, "
            f"Generalization Gap = {best_row['generalization_gap']*100:.2f} pp).",
            "",
        ])

    if abl_csv.exists():
        abl_df = pd.read_csv(abl_csv)
        abl_md = _df_to_md(abl_df)
        (tables_dir / "ablation_results.md").write_text(abl_md, encoding="utf-8")
        best_abl = abl_df.sort_values("pd_ood_acc", ascending=False).iloc[0]
        lines.extend([
            "## 4. Augmentation Ablation Findings (A0–A5)",
            "",
            abl_md,
            "",
            f"- **Best Augmentation Configuration**: **{best_abl['config_name']}** "
            f"(PlantDoc OOD Accuracy = {best_abl['pd_ood_acc']*100:.2f}%, OOD Improvement vs. A0 = {best_abl['ood_improvement']*100:+.2f} pp).",
            "",
        ])

    if cal_csv.exists():
        cal_df = pd.read_csv(cal_csv)
        cal_md = _df_to_md(cal_df)
        (tables_dir / "calibration_metrics.md").write_text(cal_md, encoding="utf-8")
        lines.extend([
            "## 5. Confidence Calibration (Temperature Scaling & ECE)",
            "",
            cal_md,
            "",
            "Note: Temperature scaling was fitted strictly on the held-out PlantDoc calibration subset, never on OOD test labels. "
            "Softmax confidence reflects model probability estimates rather than a formal guarantee of correctness.",
            "",
        ])

    if rej_csv.exists():
        rej_df = pd.read_csv(rej_csv)
        default_thr = float(cfg["calibration"]["default_rejection_threshold"])
        sub = rej_df[(rej_df["threshold"] - default_thr).abs() < 1e-3]
        rej_md = _df_to_md(sub if not sub.empty else rej_df.head(12))
        (tables_dir / "rejection_metrics.md").write_text(rej_md, encoding="utf-8")
        lines.extend([
            f"## 6. Selective Prediction / Uncertainty Rejection (Threshold = {default_thr:.2f})",
            "",
            rej_md,
            "",
        ])

    if sc_json.exists():
        sc = load_json(sc_json)
        lines.extend([
            "## 7. Grad-CAM & Shortcut Learning Observations",
            "",
            f"- Evaluated **{sc.get('num_samples', 0)}** PlantDoc OOD samples comparing `A0_baseline` vs. `{sc.get('augmented_config', 'A5')}` on `{sc.get('primary_model', '')}`:",
            f"  - Mean Activation Inside Leaf Mask: Baseline = {sc.get('mean_baseline_inside_leaf_ratio', 0)*100:.1f}% vs. Augmented = {sc.get('mean_augmented_inside_leaf_ratio', 0)*100:.1f}%",
            f"  - Top-20% Peak Activation Inside Leaf Mask: Baseline = {sc.get('mean_baseline_top20_inside', 0)*100:.1f}% vs. Augmented = {sc.get('mean_augmented_top20_inside', 0)*100:.1f}%",
            "- Grad-CAM and Attention Rollout provide visual indicators of model spatial activation rather than causal proof of reasoning.",
            "",
        ])

    lines.extend([
        "## 8. Limitations & Conclusions",
        "",
        "1. PlantDoc images contain multi-leaf clutter, varying camera angles, and class imbalance across real-world field photos.",
        "2. Background replacement uses automated HSV/LAB + GrabCut leaf segmentation paired with procedural field textures rather than pixel-accurate human segmentation masks.",
        "3. Even with post-hoc temperature scaling and confidence rejection, predictions below threshold must be deferred to agricultural experts.",
        "",
    ])

    out_md = docs_dir / "results_summary.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated automatic report at: {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
