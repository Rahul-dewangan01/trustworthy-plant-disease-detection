"""GPU-optimized training loop with AMP, gradient scaling, OOM auto-fallback, and checkpoints."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.training.augmentation import MixUpCutMix
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.losses import build_loss
from src.training.optimizer import build_optimizer
from src.training.scheduler import build_scheduler
from src.utils.device import clear_cuda_cache, get_device, get_gpu_memory_stats, reset_peak_memory_stats
from src.utils.helpers import ensure_dir, format_duration, save_json
from src.utils.logger import get_logger
from src.utils.seed import seed_worker


class Trainer:
    """Fault-tolerant PyTorch CUDA trainer tailored for 8 GB VRAM GPUs."""

    def __init__(
        self,
        model: nn.Module,
        train_dataset: Dataset,
        val_dataset: Dataset,
        num_classes: int,
        output_dir: str | Path,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        epochs: int = 10,
        warmup_epochs: int = 1,
        min_lr: float = 1e-6,
        label_smoothing: float = 0.1,
        initial_batch_size: int = 16,
        fallback_batch_sizes: Tuple[int, ...] = (8, 4),
        effective_batch_size: int = 16,
        num_workers: int = 4,
        pin_memory: bool = True,
        amp: bool = True,
        max_grad_norm: float = 1.0,
        early_stopping_patience: int = 4,
        checkpoint_every_n_epochs: int = 1,
        mixup_cutmix: Optional[MixUpCutMix] = None,
        require_cuda: bool = True,
        experiment_name: str = "experiment",
    ) -> None:
        self.device = get_device(require_cuda=require_cuda)
        self.model = model.to(self.device)
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.num_classes = int(num_classes)
        self.output_dir = ensure_dir(output_dir)

        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.warmup_epochs = int(warmup_epochs)
        self.min_lr = float(min_lr)
        self.label_smoothing = float(label_smoothing)

        self.batch_size_candidates = [int(initial_batch_size)] + [
            int(b) for b in fallback_batch_sizes if int(b) < int(initial_batch_size)
        ]
        self.effective_batch_size = max(1, int(effective_batch_size))
        self.num_workers = int(num_workers)
        self.pin_memory = bool(pin_memory) and self.device.type == "cuda"
        self.amp = bool(amp) and self.device.type == "cuda"
        self.max_grad_norm = float(max_grad_norm)
        self.early_stopping_patience = int(early_stopping_patience)
        self.checkpoint_every_n_epochs = max(1, int(checkpoint_every_n_epochs))
        self.mixup_cutmix = mixup_cutmix
        self.experiment_name = experiment_name

        self.logger = get_logger(
            f"trainer.{experiment_name}",
            log_file=self.output_dir / "train.log",
        )

        self.optimizer = build_optimizer(self.model, lr=self.lr, weight_decay=self.weight_decay)
        self.scheduler = build_scheduler(
            self.optimizer,
            total_epochs=self.epochs,
            warmup_epochs=self.warmup_epochs,
            min_lr=self.min_lr,
            base_lr=self.lr,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.train_criterion = build_loss(
            label_smoothing=self.label_smoothing,
            soft_targets=(self.mixup_cutmix is not None),
        )
        self.val_criterion = build_loss(label_smoothing=0.0, soft_targets=False)

    def _build_loaders(self, batch_size: int) -> Tuple[DataLoader, DataLoader]:
        use_persistent = self.num_workers > 0
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=use_persistent,
            worker_init_fn=seed_worker,
            drop_last=False,
        )
        val_loader = DataLoader(
            self.val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=use_persistent,
            worker_init_fn=seed_worker,
            drop_last=False,
        )
        return train_loader, val_loader

    def _train_one_epoch(
        self,
        train_loader: DataLoader,
        grad_accum_steps: int,
        epoch: int,
    ) -> Tuple[float, float]:
        self.model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        self.optimizer.zero_grad(set_to_none=True)
        num_batches = len(train_loader)
        pbar = tqdm(train_loader, desc=f"[{self.experiment_name}] Epoch {epoch}/{self.epochs} Train", leave=False)

        for step, (images, targets) in enumerate(pbar):
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            hard_targets = targets

            if self.mixup_cutmix is not None:
                inputs, loss_targets = self.mixup_cutmix(images, targets)
            else:
                inputs, loss_targets = images, targets

            with torch.amp.autocast("cuda", enabled=self.amp):
                logits = self.model(inputs)
                loss = self.train_criterion(logits, loss_targets) / float(grad_accum_steps)

            self.scaler.scale(loss).backward()

            is_step = ((step + 1) % grad_accum_steps == 0) or ((step + 1) == num_batches)
            if is_step:
                if self.max_grad_norm > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

            batch_n = images.size(0)
            total_loss += float(loss.item()) * float(grad_accum_steps) * batch_n
            preds = logits.detach().argmax(dim=1)
            total_correct += int((preds == hard_targets).sum().item())
            total_samples += batch_n
            pbar.set_postfix(loss=f"{total_loss / max(1, total_samples):.4f}", acc=f"{total_correct / max(1, total_samples):.3f}")

        return total_loss / max(1, total_samples), total_correct / max(1, total_samples)

    @torch.no_grad()
    def _validate(self, val_loader: DataLoader, epoch: int) -> Tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for images, targets in tqdm(val_loader, desc=f"[{self.experiment_name}] Epoch {epoch}/{self.epochs} Val", leave=False):
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=self.amp):
                logits = self.model(images)
                loss = self.val_criterion(logits, targets)

            batch_n = images.size(0)
            total_loss += float(loss.item()) * batch_n
            preds = logits.argmax(dim=1)
            total_correct += int((preds == targets).sum().item())
            total_samples += batch_n

        return total_loss / max(1, total_samples), total_correct / max(1, total_samples)

    def fit(self, resume: bool = True, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Run full training with OOM batch-size fallback, periodic checkpoints, and early stopping."""
        best_ckpt_path = self.output_dir / "best.pt"
        last_ckpt_path = self.output_dir / "last.pt"
        history_csv_path = self.output_dir / "history.csv"
        history_json_path = self.output_dir / "history.json"
        done_flag_path = self.output_dir / "completed.json"

        if resume and done_flag_path.exists() and best_ckpt_path.exists():
            self.logger.info(f"Experiment '{self.experiment_name}' already completed. Skipping retraining.")
            from src.utils.helpers import load_json
            return load_json(done_flag_path)

        start_epoch = 1
        best_val_acc = -1.0
        history: List[Dict[str, Any]] = []
        epochs_without_improve = 0

        if resume and last_ckpt_path.exists():
            self.logger.info(f"Resuming from checkpoint: {last_ckpt_path}")
            ckpt = load_checkpoint(
                last_ckpt_path,
                self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                device=self.device,
            )
            start_epoch = int(ckpt["epoch"]) + 1
            best_val_acc = float(ckpt.get("best_val_acc", -1.0))
            history = list(ckpt.get("history", []))
            if history:
                best_ep = max(history, key=lambda r: r["val_acc"])["epoch"]
                epochs_without_improve = max(0, int(ckpt["epoch"]) - int(best_ep))

        bs_idx = 0
        total_start = time.time()
        epoch = start_epoch

        while epoch <= self.epochs:
            batch_size = self.batch_size_candidates[bs_idx]
            grad_accum = max(1, self.effective_batch_size // batch_size)
            self.logger.info(
                f"Epoch {epoch}/{self.epochs} | batch_size={batch_size} | grad_accum={grad_accum} | lr={self.optimizer.param_groups[0]['lr']:.6f}"
            )

            try:
                reset_peak_memory_stats()
                t0 = time.time()
                train_loader, val_loader = self._build_loaders(batch_size)
                train_loss, train_acc = self._train_one_epoch(train_loader, grad_accum, epoch)
                val_loss, val_acc = self._validate(val_loader, epoch)
                current_lr = float(self.optimizer.param_groups[0]["lr"])
                self.scheduler.step()
                epoch_time = time.time() - t0
                mem_stats = get_gpu_memory_stats()

                row = {
                    "epoch": epoch,
                    "train_loss": round(train_loss, 5),
                    "val_loss": round(val_loss, 5),
                    "train_acc": round(train_acc, 5),
                    "val_acc": round(val_acc, 5),
                    "lr": round(current_lr, 8),
                    "epoch_time_s": round(epoch_time, 2),
                    "batch_size": batch_size,
                    "grad_accum": grad_accum,
                    "peak_vram_mb": mem_stats["max_allocated_mb"],
                }
                history.append(row)
                pd.DataFrame(history).to_csv(history_csv_path, index=False)
                save_json(history, history_json_path)

                self.logger.info(
                    f"Epoch {epoch} done in {format_duration(epoch_time)} | "
                    f"train_loss={train_loss:.4f} train_acc={train_acc*100:.2f}% | "
                    f"val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}% | "
                    f"peak_vram={mem_stats['max_allocated_mb']:.0f}MB"
                )

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    epochs_without_improve = 0
                    save_checkpoint(
                        best_ckpt_path,
                        self.model,
                        self.optimizer,
                        self.scheduler,
                        self.scaler,
                        epoch,
                        best_val_acc,
                        history,
                        metadata=metadata,
                    )
                    self.logger.info(f"Saved new best checkpoint (val_acc={best_val_acc*100:.2f}%)")
                else:
                    epochs_without_improve += 1

                if epoch % self.checkpoint_every_n_epochs == 0 or epoch == self.epochs:
                    save_checkpoint(
                        last_ckpt_path,
                        self.model,
                        self.optimizer,
                        self.scheduler,
                        self.scaler,
                        epoch,
                        best_val_acc,
                        history,
                        metadata=metadata,
                    )

                del train_loader, val_loader
                clear_cuda_cache()

                if epochs_without_improve >= self.early_stopping_patience:
                    self.logger.info(f"Early stopping triggered after {epochs_without_improve} epochs without improvement.")
                    break

                epoch += 1

            except torch.cuda.OutOfMemoryError:
                self.optimizer.zero_grad(set_to_none=True)
                clear_cuda_cache()
                if bs_idx + 1 < len(self.batch_size_candidates):
                    next_bs = self.batch_size_candidates[bs_idx + 1]
                    self.logger.warning(
                        f"CUDA OOM at batch_size={batch_size}! Automatically falling back to batch_size={next_bs}."
                    )
                    bs_idx += 1
                else:
                    self.logger.error("CUDA OOM even at minimum fallback batch_size. Aborting training.")
                    raise

        total_time = time.time() - total_start
        summary = {
            "experiment_name": self.experiment_name,
            "best_val_acc": round(float(best_val_acc), 5),
            "epochs_completed": len(history),
            "total_time_s": round(total_time, 2),
            "best_checkpoint": str(best_ckpt_path),
            "last_checkpoint": str(last_ckpt_path),
            "history_csv": str(history_csv_path),
            "history": history,
            "metadata": metadata or {},
        }
        save_json(summary, done_flag_path)
        return summary
