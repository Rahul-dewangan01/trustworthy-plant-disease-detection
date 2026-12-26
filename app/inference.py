"""Inference, calibration, MC-Dropout, and explainability backend for the Gradio app."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from src.calibration.mc_dropout import mc_dropout_predict_batch
from src.calibration.rejection import selective_decision
from src.calibration.temperature_scaling import TemperatureScaler
from src.data.background_replacement import extract_leaf_mask
from src.data.preprocessing import build_eval_transform
from src.explainability.attention_rollout import explain_image_attention
from src.explainability.gradcam import explain_image_gradcam
from src.explainability.shortcut_analysis import compute_leaf_focus_metrics
from src.models.model_factory import MODEL_SPECS, create_model
from src.models.model_utils import load_model_weights
from src.utils.helpers import load_json, load_project_configs


class TrustworthyPlantPredictor:
    """Manages model loading, calibrated prediction, uncertainty, and visual explanations."""

    def __init__(self, root_dir: Optional[str | Path] = None) -> None:
        self.cfg = load_project_configs()
        self.root = Path(root_dir) if root_dir else Path(self.cfg["project_root"])
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        mapping_path = self.root / self.cfg["dataset"]["class_mapping_file"]
        if mapping_path.exists():
            mapping = load_json(mapping_path)
            self.class_names: List[str] = mapping["classes"]
        else:
            self.class_names = []

        self.eval_tf = build_eval_transform(
            image_size=int(self.cfg["dataset"]["image_size"]),
            mean=self.cfg["dataset"]["imagenet_mean"],
            std=self.cfg["dataset"]["imagenet_std"],
        )
        self._model_cache: Dict[str, Tuple[torch.nn.Module, str, float]] = {}

    def discover_available_models(self) -> List[Dict[str, str]]:
        """Discover all trained checkpoints across baselines and ablations."""
        options: List[Dict[str, str]] = []
        ckpt_root = self.root / self.cfg["paths"]["checkpoints_dir"]
        exp_root = self.root / self.cfg["paths"]["experiments_dir"]
        cal_root = self.root / self.cfg["paths"]["results_dir"] / "calibration"

        # Prefer A5_combined first if available, then A2, then baselines
        search_order = [
            ("efficientnet_b0", "A5_combined", exp_root / "A5_combined" / "efficientnet_b0" / "best.pt"),
            ("efficientnet_b0", "A2_background_replacement", exp_root / "A2_background_replacement" / "efficientnet_b0" / "best.pt"),
            ("efficientnet_b0", "A0_baseline", ckpt_root / "efficientnet_b0" / "best.pt"),
            ("resnet50", "A5_combined", exp_root / "A5_combined" / "resnet50" / "best.pt"),
            ("resnet50", "A0_baseline", ckpt_root / "resnet50" / "best.pt"),
            ("deit_tiny", "A5_combined", exp_root / "A5_combined" / "deit_tiny" / "best.pt"),
            ("deit_tiny", "A0_baseline", ckpt_root / "deit_tiny" / "best.pt"),
        ]

        for arch, abl_id, path in search_order:
            if path.exists():
                display = MODEL_SPECS[arch]["display_name"]
                label = f"{display} ({abl_id})"
                temp_file = cal_root / f"temperature_{arch}_{abl_id}.json"
                options.append(
                    {
                        "label": label,
                        "arch": arch,
                        "ablation_id": abl_id,
                        "checkpoint": str(path),
                        "temperature_file": str(temp_file) if temp_file.exists() else "",
                    }
                )

        # Optional Hugging Face Hub remote download fallback for Spaces deployment
        hf_repo = os.getenv("HF_MODEL_REPO", "").strip()
        if not options and hf_repo:
            try:
                from huggingface_hub import hf_hub_download
                dl_ckpt = hf_hub_download(repo_id=hf_repo, filename="efficientnet_b0_A5_combined_best.pt")
                options.append(
                    {
                        "label": "EfficientNet-B0 (HF Hub)",
                        "arch": "efficientnet_b0",
                        "ablation_id": "A5_combined",
                        "checkpoint": dl_ckpt,
                        "temperature_file": "",
                    }
                )
            except Exception:
                pass

        return options

    def _load_entry(self, entry: Dict[str, str]) -> Tuple[torch.nn.Module, str, float]:
        key = entry["label"]
        if key in self._model_cache:
            return self._model_cache[key]

        arch = entry["arch"]
        ckpt = torch.load(entry["checkpoint"], map_location=self.device, weights_only=False)
        classes = ckpt.get("metadata", {}).get("classes") or self.class_names
        if not classes:
            raise RuntimeError("Class names could not be resolved from class_mapping.json or checkpoint metadata.")
        self.class_names = list(classes)

        model = create_model(arch, num_classes=len(self.class_names), pretrained=False, device=self.device)
        load_model_weights(model, entry["checkpoint"], device=self.device)
        model.eval()

        temperature = 1.0
        if entry.get("temperature_file") and Path(entry["temperature_file"]).exists():
            temperature = TemperatureScaler.load(entry["temperature_file"]).temperature

        self._model_cache[key] = (model, arch, temperature)
        return self._model_cache[key]

    def predict(
        self,
        image: Image.Image,
        model_label: str,
        confidence_threshold: float = 0.65,
        mc_passes: int = 15,
    ) -> Dict[str, Any]:
        """Run full calibrated prediction + MC-Dropout + Grad-CAM/Rollout on one image."""
        options = self.discover_available_models()
        if not options:
            raise FileNotFoundError(
                "No trained checkpoints found in checkpoints/ or experiments/. "
                "Run `python scripts/train_all.py` first."
            )

        selected = next((o for o in options if o["label"] == model_label), options[0])
        model, arch, temperature = self._load_entry(selected)

        rgb_img = image.convert("RGB")
        rgb_224 = np.array(rgb_img.resize((224, 224), Image.Resampling.BILINEAR))
        inp = self.eval_tf(rgb_img).unsqueeze(0).to(self.device)

        # 1. Calibrated MC-Dropout prediction
        mc_res = mc_dropout_predict_batch(
            model=model,
            images=inp,
            n_passes=int(mc_passes),
            temperature=temperature,
            amp=(self.device.type == "cuda"),
        )
        probs = mc_res["mean_probs"][0]
        entropy = float(mc_res["predictive_entropy"][0])
        pred_std = float(mc_res["predicted_class_std"][0])

        pred_idx = int(np.argmax(probs))
        pred_class = self.class_names[pred_idx]
        confidence = float(probs[pred_idx])

        # 2. Explainability heatmap
        is_vit = MODEL_SPECS[arch]["family"] == "ViT"
        if is_vit:
            heatmap, _, _ = explain_image_attention(
                model,
                inp,
                head_fusion=self.cfg["explainability"]["attention_head_fusion"],
                discard_ratio=float(self.cfg["explainability"]["attention_discard_ratio"]),
            )
            expl_method = "Transformer Attention Rollout"
        else:
            heatmap, _, _ = explain_image_gradcam(model, arch, inp, target_class=pred_idx)
            expl_method = "Grad-CAM"

        leaf_mask, _ = extract_leaf_mask(rgb_224)
        focus_stats = compute_leaf_focus_metrics(heatmap, leaf_mask)

        # 3. Selective rejection check
        decision = selective_decision(confidence, confidence_threshold, for_ui=True)

        top5_idx = np.argsort(probs)[::-1][:5]
        top5 = {self.class_names[i]: float(probs[i]) for i in top5_idx}

        return {
            "model_label": selected["label"],
            "architecture": arch,
            "temperature": temperature,
            "rgb_224": rgb_224,
            "heatmap": heatmap,
            "expl_method": expl_method,
            "pred_class": pred_class,
            "confidence": confidence,
            "entropy": entropy,
            "pred_std": pred_std,
            "decision": decision,
            "top5": top5,
            "leaf_focus": focus_stats,
        }
