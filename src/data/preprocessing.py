"""Image preprocessing, validation, and standardization helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

from PIL import Image, ImageFile
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = False

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def is_valid_image(path: str | Path) -> bool:
    """Verify that an image file can be opened, decoded, and converted to RGB."""
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.convert("RGB")
        return True
    except Exception:
        return False


def build_eval_transform(
    image_size: int = 224,
    mean: Iterable[float] = IMAGENET_MEAN,
    std: Iterable[float] = IMAGENET_STD,
) -> transforms.Compose:
    """Standard deterministic preprocessing for validation, testing, and inference."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )


def denormalize_tensor(
    tensor,
    mean: Iterable[float] = IMAGENET_MEAN,
    std: Iterable[float] = IMAGENET_STD,
):
    """Undo ImageNet normalization on a (C, H, W) tensor and clamp to [0, 1]."""
    import torch

    mean_t = torch.tensor(list(mean), device=tensor.device, dtype=tensor.dtype).view(-1, 1, 1)
    std_t = torch.tensor(list(std), device=tensor.device, dtype=tensor.dtype).view(-1, 1, 1)
    return torch.clamp(tensor * std_t + mean_t, 0.0, 1.0)
