"""Augmentation pipelines for baseline (A0) and ablation studies (A1-A5)."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.data.background_replacement import BackgroundReplacer
from src.data.preprocessing import IMAGENET_MEAN, IMAGENET_STD


class TrainTransformPipeline:
    """Composable training augmentation pipeline supporting A0-A5 configurations."""

    def __init__(
        self,
        ablation_id: str,
        ablation_cfg: Dict[str, Any],
        image_size: int = 224,
        background_dir: Optional[str | Path] = None,
        masks_dir: Optional[str | Path] = None,
    ) -> None:
        self.ablation_id = ablation_id
        self.cfg = ablation_cfg
        self.image_size = int(image_size)

        self.bg_replacer: Optional[BackgroundReplacer] = None
        if ablation_cfg.get("background_replacement", False):
            if background_dir is None:
                raise ValueError("background_dir is required when background_replacement is enabled.")
            self.bg_replacer = BackgroundReplacer(
                background_dir=background_dir,
                probability=float(ablation_cfg.get("bg_replace_prob", 0.5)),
                masks_dir=masks_dir,
            )

        ops = []
        # Geometric baseline (A0)
        ops.append(
            transforms.RandomResizedCrop(
                self.image_size,
                scale=(0.75, 1.0),
                ratio=(0.85, 1.15),
                interpolation=transforms.InterpolationMode.BILINEAR,
            )
        )
        ops.append(transforms.RandomHorizontalFlip(p=0.5))

        # A1 / A5: Color Jitter
        if ablation_cfg.get("color_jitter", False):
            cj = ablation_cfg.get("color_jitter_params", {})
            ops.append(
                transforms.ColorJitter(
                    brightness=float(cj.get("brightness", 0.35)),
                    contrast=float(cj.get("contrast", 0.35)),
                    saturation=float(cj.get("saturation", 0.35)),
                    hue=float(cj.get("hue", 0.08)),
                )
            )

        # A3 / A5: RandAugment
        if ablation_cfg.get("randaugment", False):
            ops.append(
                transforms.RandAugment(
                    num_ops=int(ablation_cfg.get("randaugment_num_ops", 2)),
                    magnitude=int(ablation_cfg.get("randaugment_magnitude", 9)),
                )
            )

        ops.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)),
            ]
        )
        self.tv_transform = transforms.Compose(ops)

    def __call__(self, img: Image.Image, image_path: Optional[str | Path] = None) -> torch.Tensor:
        if self.bg_replacer is not None:
            img = self.bg_replacer(img, image_path=image_path)
        return self.tv_transform(img)


class MixUpCutMix:
    """Batch-level MixUp and CutMix producing soft label distributions safely for any batch size."""

    def __init__(
        self,
        num_classes: int,
        mixup_alpha: float = 0.4,
        cutmix_alpha: float = 1.0,
        prob: float = 0.5,
        switch_prob: float = 0.5,
        label_smoothing: float = 0.1,
    ) -> None:
        self.num_classes = int(num_classes)
        self.mixup_alpha = float(mixup_alpha)
        self.cutmix_alpha = float(cutmix_alpha)
        self.prob = float(prob)
        self.switch_prob = float(switch_prob)
        self.label_smoothing = float(label_smoothing)

    def _smooth_one_hot(self, targets: torch.Tensor) -> torch.Tensor:
        off_val = self.label_smoothing / float(self.num_classes)
        on_val = 1.0 - self.label_smoothing + off_val
        y = torch.full((targets.size(0), self.num_classes), off_val, device=targets.device, dtype=torch.float32)
        y.scatter_(1, targets.unsqueeze(1), on_val)
        return y

    def __call__(self, images: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = images.size(0)
        soft_y = self._smooth_one_hot(targets)
        if batch_size < 2 or random.random() > self.prob:
            return images, soft_y

        perm = torch.randperm(batch_size, device=images.device)
        use_cutmix = random.random() < self.switch_prob

        if use_cutmix and self.cutmix_alpha > 0.0:
            lam = float(np.random.beta(self.cutmix_alpha, self.cutmix_alpha))
            _, _, h, w = images.shape
            cut_ratio = np.sqrt(max(0.0, 1.0 - lam))
            cut_w = int(w * cut_ratio)
            cut_h = int(h * cut_ratio)
            cx = random.randint(0, w - 1)
            cy = random.randint(0, h - 1)
            x1 = max(0, cx - cut_w // 2)
            y1 = max(0, cy - cut_h // 2)
            x2 = min(w, cx + cut_w // 2)
            y2 = min(h, cy + cut_h // 2)

            mixed_images = images.clone()
            mixed_images[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
            lam_adj = 1.0 - float((x2 - x1) * (y2 - y1)) / float(h * w)
            mixed_targets = lam_adj * soft_y + (1.0 - lam_adj) * soft_y[perm]
            return mixed_images, mixed_targets

        if self.mixup_alpha > 0.0:
            lam = float(np.random.beta(self.mixup_alpha, self.mixup_alpha))
            mixed_images = lam * images + (1.0 - lam) * images[perm]
            mixed_targets = lam * soft_y + (1.0 - lam) * soft_y[perm]
            return mixed_images, mixed_targets

        return images, soft_y
