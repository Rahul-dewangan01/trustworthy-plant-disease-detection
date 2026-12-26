"""Attention Rollout explainability for Vision Transformer (DeiT-Tiny) models."""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn


class ViTAttentionRollout:
    """Attention Rollout across Transformer blocks (compatible with timm VisionTransformer)."""

    def __init__(
        self,
        model: nn.Module,
        head_fusion: str = "mean",
        discard_ratio: float = 0.9,
    ) -> None:
        self.model = model
        self.head_fusion = head_fusion
        self.discard_ratio = float(discard_ratio)
        self.attentions: List[torch.Tensor] = []
        self._handles: list = []
        self._orig_fused_flags: List[Tuple[nn.Module, bool]] = []

    def _hook_fn(self, _module, _inputs, output) -> None:
        self.attentions.append(output.detach().cpu())

    def _register_hooks(self) -> None:
        self.attentions.clear()
        self._handles.clear()
        self._orig_fused_flags.clear()

        blocks = getattr(self.model, "blocks", None)
        if blocks is None:
            raise ValueError("Model does not expose Transformer `.blocks` for Attention Rollout.")

        for blk in blocks:
            attn = getattr(blk, "attn", None)
            if attn is None:
                continue
            if hasattr(attn, "fused_attn"):
                self._orig_fused_flags.append((attn, bool(attn.fused_attn)))
                attn.fused_attn = False
            attn_drop = getattr(attn, "attn_drop", None)
            if attn_drop is not None:
                self._handles.append(attn_drop.register_forward_hook(self._hook_fn))

    def _cleanup(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        for attn, orig_flag in self._orig_fused_flags:
            attn.fused_attn = orig_flag
        self._orig_fused_flags.clear()

    @torch.no_grad()
    def generate(self, input_tensor: torch.Tensor) -> Tuple[np.ndarray, int, torch.Tensor]:
        """Compute spatial [0, 1] attention rollout map for a single (1, 3, H, W) tensor."""
        self.model.eval()
        self._register_hooks()
        try:
            logits = self.model(input_tensor)
            pred_class = int(logits.argmax(dim=1).item())
            attns = list(self.attentions)
        finally:
            self._cleanup()

        _, _, h, w = input_tensor.shape
        if not attns:
            return np.zeros((h, w), dtype=np.float32), pred_class, logits.detach()

        num_tokens = attns[0].shape[-1]
        result = torch.eye(num_tokens, dtype=torch.float32)

        for attn in attns:
            # attn shape: (1, heads, tokens, tokens)
            if self.head_fusion == "mean":
                fused = attn.mean(dim=1).squeeze(0)
            elif self.head_fusion == "max":
                fused = attn.max(dim=1)[0].squeeze(0)
            elif self.head_fusion == "min":
                fused = attn.min(dim=1)[0].squeeze(0)
            else:
                fused = attn.mean(dim=1).squeeze(0)

            flat = fused.view(-1)
            k_discard = int(flat.numel() * self.discard_ratio)
            if k_discard > 0 and k_discard < flat.numel():
                _, indices = flat.topk(k_discard, largest=False)
                flat_clone = flat.clone()
                flat_clone[indices] = 0.0
                fused = flat_clone.view_as(fused)

            eye = torch.eye(num_tokens, dtype=torch.float32)
            a = 0.5 * fused + 0.5 * eye
            a = a / a.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            result = torch.matmul(a, result)

        # Row 0 is [CLS] token attention to all tokens; patch tokens start at index 1
        # (DeiT-distilled would have 2 prefix tokens; standard deit_tiny_patch16_224 has 1 CLS token)
        num_prefix = getattr(self.model, "num_prefix_tokens", 1)
        patch_mask = result[0, num_prefix:].numpy()
        grid_size = int(round(np.sqrt(len(patch_mask))))
        if grid_size * grid_size != len(patch_mask):
            return np.zeros((h, w), dtype=np.float32), pred_class, logits.detach()

        cam = patch_mask.reshape(grid_size, grid_size).astype(np.float32)
        cam = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros((h, w), dtype=np.float32)

        return cam, pred_class, logits.detach()


def explain_image_attention(
    model: nn.Module,
    input_tensor: torch.Tensor,
    head_fusion: str = "mean",
    discard_ratio: float = 0.9,
) -> Tuple[np.ndarray, int, torch.Tensor]:
    """One-shot ViT attention rollout helper."""
    engine = ViTAttentionRollout(model, head_fusion=head_fusion, discard_ratio=discard_ratio)
    return engine.generate(input_tensor)
