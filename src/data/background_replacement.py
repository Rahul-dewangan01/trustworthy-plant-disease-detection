"""Leaf foreground segmentation and random field background replacement (A2 / A5)."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage


def extract_leaf_mask(
    image_rgb: np.ndarray,
    min_area_ratio: float = 0.08,
    max_area_ratio: float = 0.96,
    feather_radius: int = 3,
) -> Tuple[np.ndarray, bool]:
    """Segment the foreground leaf from a PlantVillage-style lab image.

    Combines border-background LAB color distance with vegetation/lesion HSV cues,
    followed by morphological cleanup, hole filling, and Gaussian edge feathering.

    Returns:
        alpha_mask: float32 array in [0, 1] of shape (H, W)
        is_valid: True if segmented area falls within [min_area_ratio, max_area_ratio]
    """
    h, w = image_rgb.shape[:2]
    total_px = float(h * w)

    # 1. Estimate background color from image borders (8px frame)
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    border_w = max(4, min(h, w) // 24)
    border_pixels = np.concatenate(
        [
            lab[:border_w, :, :].reshape(-1, 3),
            lab[-border_w:, :, :].reshape(-1, 3),
            lab[:, :border_w, :].reshape(-1, 3),
            lab[:, -border_w:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_median = np.median(border_pixels, axis=0)
    dist_lab = np.linalg.norm(lab - bg_median[None, None, :], axis=2)

    # Normalize distance and threshold using Otsu + minimum floor
    dist_u8 = np.clip((dist_lab / max(dist_lab.max(), 1.0)) * 255.0, 0, 255).astype(np.uint8)
    otsu_val, _ = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = max(18.0, float(otsu_val) * 0.85)
    mask_dist = dist_u8 >= thresh

    # 2. Color/chroma cue for green, yellow, and brown diseased foliage
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    a_ch = lab[:, :, 1]
    b_ch = lab[:, :, 2]

    mask_chroma = (
        ((h_ch >= 8) & (h_ch <= 98) & (s_ch >= 22) & (v_ch >= 20))
        | (a_ch < 121.0)
        | ((b_ch > 135.0) & (s_ch >= 25))
    )

    combined = (mask_dist | mask_chroma).astype(np.uint8)

    # 3. Morphological cleanup & hole filling
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)
    filled = ndimage.binary_fill_holes(combined > 0).astype(np.uint8)

    # Keep significant connected components (>= 2% of image area)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(filled, connectivity=8)
    clean_mask = np.zeros((h, w), dtype=np.uint8)
    for lbl in range(1, num_labels):
        area = stats[lbl, cv2.CC_STAT_AREA]
        if area >= 0.02 * total_px:
            clean_mask[labels == lbl] = 1

    area_ratio = float(clean_mask.sum()) / total_px

    # 4. GrabCut fallback if simple segmentation looks degenerate
    if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
        try:
            gc_mask = np.zeros((h, w), np.uint8)
            rect = (int(w * 0.08), int(h * 0.08), int(w * 0.84), int(h * 0.84))
            bg_model = np.zeros((1, 65), np.float64)
            fg_model = np.zeros((1, 65), np.float64)
            cv2.grabCut(image_rgb, gc_mask, rect, bg_model, fg_model, 3, cv2.GC_INIT_WITH_RECT)
            gc_fg = np.where((gc_mask == 1) | (gc_mask == 3), 1, 0).astype(np.uint8)
            gc_fg = ndimage.binary_fill_holes(gc_fg > 0).astype(np.uint8)
            gc_ratio = float(gc_fg.sum()) / total_px
            if min_area_ratio <= gc_ratio <= max_area_ratio:
                clean_mask = gc_fg
                area_ratio = gc_ratio
        except Exception:
            pass

    is_valid = min_area_ratio <= area_ratio <= max_area_ratio
    alpha = clean_mask.astype(np.float32)
    if feather_radius > 0:
        k = feather_radius * 2 + 1
        alpha = cv2.GaussianBlur(alpha, (k, k), sigmaX=feather_radius * 0.6)
        alpha = np.clip(alpha, 0.0, 1.0)

    return alpha, is_valid


def generate_field_background_bank(
    output_dir: str | Path,
    num_textures: int = 240,
    size: int = 256,
    seed: int = 42,
) -> List[Path]:
    """Generate diverse, realistic outdoor field/soil/foliage/mulch background textures.

    These non-target procedural textures simulate real-world agricultural backgrounds
    (soil, dry earth, grass litter, blurred canopy bokeh, wood bark, gravel, shadow
    gradients) without introducing any PlantDoc test images into training.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(
        [p for p in out_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )
    if len(existing) >= num_textures:
        return existing

    rng = np.random.default_rng(seed)

    # Agricultural environment color palettes (RGB)
    palettes = [
        # Dark tilled soil & loam
        ((62, 46, 34), (105, 82, 60)),
        # Dry sandy clay soil
        ((132, 108, 82), (176, 152, 120)),
        # Weathered wood / mulch / straw
        ((118, 92, 58), (185, 160, 112)),
        # Out-of-focus green canopy bokeh
        ((48, 82, 36), (112, 148, 72)),
        # Dry grass / crop residue
        ((126, 120, 68), (178, 168, 104)),
        # Gravel / stone / concrete greenhouse floor
        ((110, 110, 106), (168, 166, 158)),
        # Overcast sky / bright outdoor glare
        ((165, 180, 192), (222, 228, 232)),
        # Deep shaded understory
        ((28, 42, 24), (66, 86, 52)),
    ]

    paths: List[Path] = []
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)

    for idx in range(num_textures):
        out_path = out_dir / f"field_bg_{idx:04d}.jpg"
        if out_path.exists():
            paths.append(out_path)
            continue

        c1, c2 = palettes[idx % len(palettes)]
        c1_arr = np.array(c1, dtype=np.float32) + rng.uniform(-12, 12, size=3)
        c2_arr = np.array(c2, dtype=np.float32) + rng.uniform(-12, 12, size=3)

        # Multi-scale fractional Brownian noise for organic variation
        noise = np.zeros((size, size), dtype=np.float32)
        for grid, weight in [(4, 0.45), (12, 0.30), (32, 0.15), (96, 0.10)]:
            coarse = rng.uniform(0.0, 1.0, size=(grid, grid)).astype(np.float32)
            up = cv2.resize(coarse, (size, size), interpolation=cv2.INTER_CUBIC)
            noise += weight * up

        # Directional sunlight / shadow gradient
        angle = rng.uniform(0, 2 * np.pi)
        grad = 0.5 + 0.5 * (np.cos(angle) * (xx - 0.5) + np.sin(angle) * (yy - 0.5))
        mix = np.clip(0.70 * noise + 0.30 * grad, 0.0, 1.0)[..., None]

        tex = c1_arr[None, None, :] * (1.0 - mix) + c2_arr[None, None, :] * mix

        # Add realistic bokeh circles or soil/straw speckles depending on index
        mode = idx % 3
        if mode == 0:
            # Out-of-focus bokeh discs (canopy / sunlight spots)
            overlay = tex.copy()
            for _ in range(rng.integers(8, 22)):
                cx, cy = int(rng.integers(0, size)), int(rng.integers(0, size))
                rad = int(rng.integers(10, 42))
                col = (c2_arr + rng.uniform(-25, 35, size=3)).clip(0, 255).tolist()
                cv2.circle(overlay, (cx, cy), rad, col, -1)
            overlay = cv2.GaussianBlur(overlay, (25, 25), sigmaX=9.0)
            tex = 0.55 * tex + 0.45 * overlay
        elif mode == 1:
            # Straw / grass / twig streaks
            for _ in range(rng.integers(20, 60)):
                p1 = (int(rng.integers(0, size)), int(rng.integers(0, size)))
                ang = rng.uniform(0, np.pi)
                length = rng.uniform(15, 70)
                p2 = (int(p1[0] + length * np.cos(ang)), int(p1[1] + length * np.sin(ang)))
                col = (c2_arr + rng.uniform(-30, 30, size=3)).clip(0, 255).tolist()
                cv2.line(tex, p1, p2, col, thickness=int(rng.integers(1, 4)))
            tex = cv2.GaussianBlur(tex, (5, 5), sigmaX=1.2)
        else:
            # Fine soil / pebble grain
            grain = rng.normal(0.0, 10.0, size=(size, size, 3)).astype(np.float32)
            tex = tex + grain
            tex = cv2.GaussianBlur(tex, (3, 3), sigmaX=0.8)

        img_u8 = np.clip(tex, 0, 255).astype(np.uint8)
        Image.fromarray(img_u8).save(out_path, quality=90)
        paths.append(out_path)

    return paths


class BackgroundReplacer:
    """Callable PIL image transform that replaces plain lab backgrounds with field textures."""

    def __init__(
        self,
        background_dir: str | Path,
        probability: float = 0.5,
        masks_dir: Optional[str | Path] = None,
        feather_radius: int = 3,
        min_area_ratio: float = 0.08,
        max_area_ratio: float = 0.96,
    ) -> None:
        self.background_dir = Path(background_dir)
        self.probability = float(probability)
        self.masks_dir = Path(masks_dir) if masks_dir else None
        self.feather_radius = int(feather_radius)
        self.min_area_ratio = float(min_area_ratio)
        self.max_area_ratio = float(max_area_ratio)

        self.bg_paths = sorted(
            [
                p
                for p in self.background_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            ]
        )
        if not self.bg_paths:
            self.bg_paths = generate_field_background_bank(self.background_dir)

    def _mask_cache_path(self, image_path: str | Path) -> Optional[Path]:
        if self.masks_dir is None:
            return None
        digest = hashlib.md5(str(image_path).encode("utf-8")).hexdigest()[:16]
        return self.masks_dir / f"{digest}.png"

    def get_alpha_mask(self, img_rgb: np.ndarray, image_path: Optional[str | Path] = None) -> Tuple[np.ndarray, bool]:
        """Load cached leaf mask if present, otherwise segment and optionally cache."""
        h, w = img_rgb.shape[:2]
        cache_path = self._mask_cache_path(image_path) if image_path is not None else None
        if cache_path is not None and cache_path.exists():
            mask_u8 = cv2.imread(str(cache_path), cv2.IMREAD_GRAYSCALE)
            if mask_u8 is not None:
                if mask_u8.shape != (h, w):
                    mask_u8 = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_LINEAR)
                alpha = mask_u8.astype(np.float32) / 255.0
                ratio = float((alpha > 0.5).sum()) / float(h * w)
                return alpha, (self.min_area_ratio <= ratio <= self.max_area_ratio)

        alpha, is_valid = extract_leaf_mask(
            img_rgb,
            min_area_ratio=self.min_area_ratio,
            max_area_ratio=self.max_area_ratio,
            feather_radius=self.feather_radius,
        )
        if cache_path is not None and is_valid:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(cache_path), np.clip(alpha * 255.0, 0, 255).astype(np.uint8))
        return alpha, is_valid

    def __call__(self, img: Image.Image, image_path: Optional[str | Path] = None) -> Image.Image:
        if random.random() > self.probability or not self.bg_paths:
            return img

        img_rgb = np.array(img.convert("RGB"))
        h, w = img_rgb.shape[:2]
        alpha, is_valid = self.get_alpha_mask(img_rgb, image_path=image_path)
        if not is_valid:
            return img

        bg_path = random.choice(self.bg_paths)
        with Image.open(bg_path) as bg_pil:
            bg_rgb = np.array(bg_pil.convert("RGB").resize((w, h), Image.Resampling.BILINEAR))

        # Slight lighting harmonization so leaf and new background match naturally
        alpha_3 = alpha[..., None]
        composite = img_rgb.astype(np.float32) * alpha_3 + bg_rgb.astype(np.float32) * (1.0 - alpha_3)
        return Image.fromarray(np.clip(composite, 0, 255).astype(np.uint8))
