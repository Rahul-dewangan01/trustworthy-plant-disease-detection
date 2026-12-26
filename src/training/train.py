"""Single-experiment training runner for (model_arch, ablation_id)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from src.data.dataset import ManifestImageDataset
from src.data.preprocessing import build_eval_transform
from src.models.model_factory import create_model
from src.training.augmentation import MixUpCutMix, TrainTransformPipeline
from src.training.trainer import Trainer
from src.utils.device import clear_cuda_cache, verify_cuda_environment
from src.utils.helpers import load_json, load_project_configs
from src.utils.seed import set_seed


def run_training_experiment(
    arch_name: str,
    ablation_id: str = "A0_baseline",
    epochs: Optional[int] = None,
    resume: bool = True,
    output_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Train a model on PlantVillage train/val splits under the specified ablation config."""
    cfg = load_project_configs()
    root = Path(cfg["project_root"])
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    require_cuda = bool(cfg["project"].get("require_cuda", True))
    verify_cuda_environment(require_cuda=require_cuda)

    mapping = load_json(root / cfg["dataset"]["class_mapping_file"])
    class_names = mapping["classes"]
    num_classes = len(class_names)

    pv_df = pd.read_csv(root / cfg["dataset"]["plantvillage_manifest"])
    train_df = pv_df[pv_df["split"] == "train"].reset_index(drop=True)
    val_df = pv_df[pv_df["split"] == "val"].reset_index(drop=True)

    ablation_cfg = cfg["ablations"]["configs"][ablation_id]
    image_size = int(cfg["dataset"]["image_size"])

    train_transform = TrainTransformPipeline(
        ablation_id=ablation_id,
        ablation_cfg=ablation_cfg,
        image_size=image_size,
        background_dir=root / cfg["paths"]["background_images_dir"],
        masks_dir=root / cfg["paths"]["leaf_masks_dir"],
    )
    val_transform = build_eval_transform(
        image_size=image_size,
        mean=cfg["dataset"]["imagenet_mean"],
        std=cfg["dataset"]["imagenet_std"],
    )

    train_ds = ManifestImageDataset(train_df, transform=train_transform, root_dir=root)
    val_ds = ManifestImageDataset(val_df, transform=val_transform, root_dir=root)

    train_cfg = cfg["training"]
    mixup_cutmix = None
    if ablation_cfg.get("mixup_cutmix", False):
        mixup_cutmix = MixUpCutMix(
            num_classes=num_classes,
            mixup_alpha=float(ablation_cfg.get("mixup_alpha", 0.4)),
            cutmix_alpha=float(ablation_cfg.get("cutmix_alpha", 1.0)),
            prob=float(ablation_cfg.get("mixup_prob", 0.5)),
            switch_prob=float(ablation_cfg.get("switch_prob", 0.5)),
            label_smoothing=float(train_cfg["loss"]["label_smoothing"]),
        )

    model_cfg = cfg["models"]["registry"][arch_name]
    model = create_model(
        arch_name=arch_name,
        num_classes=num_classes,
        pretrained=bool(cfg["models"].get("pretrained", True)),
        dropout_rate=float(model_cfg["dropout_rate"]),
    )

    if output_dir is None:
        if ablation_id == "A0_baseline":
            exp_dir = root / cfg["paths"]["checkpoints_dir"] / arch_name
        else:
            exp_dir = root / cfg["paths"]["experiments_dir"] / ablation_id / arch_name
    else:
        exp_dir = Path(output_dir)

    lr = float(train_cfg["optimizer"]["lr_by_model"].get(arch_name, 3e-4))
    n_epochs = int(epochs if epochs is not None else train_cfg["epochs"])

    trainer = Trainer(
        model=model,
        train_dataset=train_ds,
        val_dataset=val_ds,
        num_classes=num_classes,
        output_dir=exp_dir,
        lr=lr,
        weight_decay=float(train_cfg["optimizer"]["weight_decay"]),
        epochs=n_epochs,
        warmup_epochs=int(train_cfg["scheduler"]["warmup_epochs"]),
        min_lr=float(train_cfg["scheduler"]["min_lr"]),
        label_smoothing=float(train_cfg["loss"]["label_smoothing"]),
        initial_batch_size=int(train_cfg["initial_batch_size"]),
        fallback_batch_sizes=tuple(train_cfg["fallback_batch_sizes"]),
        effective_batch_size=int(train_cfg["effective_batch_size"]),
        num_workers=int(train_cfg["num_workers"]),
        pin_memory=bool(train_cfg["pin_memory"]),
        amp=bool(train_cfg["amp"]),
        max_grad_norm=float(train_cfg["max_grad_norm"]),
        early_stopping_patience=int(train_cfg["early_stopping_patience"]),
        checkpoint_every_n_epochs=int(train_cfg["checkpoint_every_n_epochs"]),
        mixup_cutmix=mixup_cutmix,
        require_cuda=require_cuda,
        experiment_name=f"{arch_name}_{ablation_id}",
    )

    meta = {
        "architecture": arch_name,
        "ablation_id": ablation_id,
        "ablation_name": ablation_cfg["name"],
        "num_classes": num_classes,
        "classes": class_names,
        "seed": seed,
        "lr": lr,
        "epochs": n_epochs,
    }
    result = trainer.fit(resume=resume, metadata=meta)
    del trainer, model
    clear_cuda_cache()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a single plant disease robustness experiment.")
    parser.add_argument("--model", type=str, required=True, choices=["resnet50", "efficientnet_b0", "deit_tiny"])
    parser.add_argument("--ablation", type=str, default="A0_baseline")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    run_training_experiment(
        arch_name=args.model,
        ablation_id=args.ablation,
        epochs=args.epochs,
        resume=not args.no_resume,
    )
