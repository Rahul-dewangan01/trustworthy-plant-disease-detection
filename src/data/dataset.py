"""PyTorch Dataset classes and raw directory scanning utilities."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class ManifestImageDataset(Dataset):
    """Reproducible image classification dataset backed by a CSV split manifest."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        transform: Optional[Callable] = None,
        root_dir: Optional[str | Path] = None,
        return_path: bool = False,
    ) -> None:
        self.df = manifest_df.reset_index(drop=True).copy()
        self.transform = transform
        self.root_dir = Path(root_dir) if root_dir is not None else None
        self.return_path = bool(return_path)

        self._transform_accepts_path = False
        if self.transform is not None:
            try:
                sig = inspect.signature(self.transform)
                self._transform_accepts_path = "image_path" in sig.parameters
            except (ValueError, TypeError):
                self._transform_accepts_path = False

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if p.is_absolute() or self.root_dir is None:
            return p
        return self.root_dir / p

    def __getitem__(self, idx: int) -> Tuple:
        row = self.df.iloc[idx]
        img_path = self._resolve_path(str(row["image_path"]))
        label = int(row["label"])

        with Image.open(img_path) as img:
            img_rgb = img.convert("RGB")

        if self.transform is not None:
            if self._transform_accepts_path:
                tensor = self.transform(img_rgb, image_path=img_path)
            else:
                tensor = self.transform(img_rgb)
        else:
            tensor = img_rgb

        if self.return_path:
            return tensor, label, str(img_path)
        return tensor, label


def discover_class_folders(
    base_dir: str | Path,
    valid_extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp"),
) -> Dict[str, List[Path]]:
    """Discover leaf-level class folders containing valid image extensions."""
    base = Path(base_dir)
    if not base.exists():
        return {}

    class_files: Dict[str, List[Path]] = {}
    for p in sorted(base.rglob("*")):
        if p.is_file() and p.suffix.lower() in valid_extensions:
            cls_name = p.parent.name
            class_files.setdefault(cls_name, []).append(p)
    return class_files
