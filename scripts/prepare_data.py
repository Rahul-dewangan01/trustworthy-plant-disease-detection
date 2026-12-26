"""Steps 3 & 4: Dataset preparation, audit, class mapping, stratified splitting, and mask caching."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.background_replacement import extract_leaf_mask, generate_field_background_bank
from src.data.class_mapping import build_class_mapping
from src.data.dataset import discover_class_folders
from src.data.preprocessing import is_valid_image
from src.data.split_dataset import split_plantdoc_manifest, split_plantvillage_manifest, verify_no_leakage
from src.utils.helpers import ensure_dir, load_project_configs, save_json
from src.utils.logger import get_logger
from src.utils.plotting import plot_class_distribution


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_plantvillage_root(raw_pv_dir: Path) -> Path:
    """Locate the PlantVillage directory containing class subfolders (prefer color/train+val merged)."""
    if not raw_pv_dir.exists():
        return raw_pv_dir
    # Handle mohitsingh1804/plantvillage layout: PlantVillage/train + PlantVillage/val (or color/)
    for candidate in [raw_pv_dir / "color", raw_pv_dir / "PlantVillage", raw_pv_dir]:
        if candidate.exists() and any(d.is_dir() for d in candidate.iterdir()):
            return candidate
    return raw_pv_dir


def _ensure_datasets_present(raw_pv: Path, raw_pd: Path, logger) -> None:
    """Verify datasets exist locally or attempt official Kaggle download."""
    pv_files = list(raw_pv.rglob("*.jpg")) + list(raw_pv.rglob("*.JPG")) + list(raw_pv.rglob("*.png"))
    pd_files = list(raw_pd.rglob("*.jpg")) + list(raw_pd.rglob("*.JPG")) + list(raw_pd.rglob("*.png"))

    if not pd_files:
        logger.info("PlantDoc not found locally. Attempting Kaggle download (nirmalsankalana/plantdoc-dataset)...")
        res = subprocess.run(
            ["kaggle", "datasets", "download", "-d", "nirmalsankalana/plantdoc-dataset", "-p", str(raw_pd), "--unzip"],
            check=False,
        )
        if res.returncode != 0:
            raise FileNotFoundError(
                f"PlantDoc dataset missing at {raw_pd} and automatic download failed. "
                "Download manually from https://github.com/pratikkayal/PlantDoc-Dataset or Kaggle."
            )

    if not pv_files:
        logger.info("PlantVillage not found locally. Attempting Kaggle download (mohitsingh1804/plantvillage)...")
        res = subprocess.run(
            ["kaggle", "datasets", "download", "-d", "mohitsingh1804/plantvillage", "-p", str(raw_pv), "--unzip"],
            check=False,
        )
        if res.returncode != 0:
            raise FileNotFoundError(
                f"PlantVillage dataset missing at {raw_pv} and automatic download failed. "
                "Download manually from Kaggle (mohitsingh1804/plantvillage or abdallahalidev/plantvillage-dataset)."
            )


def _scan_and_validate_domain(
    base_dir: Path,
    valid_exts: Tuple[str, ...],
    deduplicate_md5: bool = False,
) -> Tuple[Dict[str, List[Path]], List[str], int]:
    """Scan class folders, verify image readability, and optionally remove exact byte duplicates."""
    raw_folders = discover_class_folders(base_dir, valid_extensions=valid_exts)
    # Collapse nested split folders (e.g., train/Class and test/Class) into unified class lists
    merged: Dict[str, List[Path]] = {}
    for cls_name, paths in raw_folders.items():
        merged.setdefault(cls_name, []).extend(paths)

    all_items = [(cls_name, p) for cls_name, plist in merged.items() for p in plist]
    valid_map: Dict[str, List[Path]] = {c: [] for c in merged}
    corrupted: List[str] = []

    def _check(item: Tuple[str, Path]) -> Tuple[str, Path, bool]:
        c, p = item
        return c, p, is_valid_image(p)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_check, item) for item in all_items]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"Validating {base_dir.name}", leave=False):
            c, p, ok = fut.result()
            if ok:
                valid_map[c].append(p)
            else:
                corrupted.append(str(p))

    duplicates_removed = 0
    if deduplicate_md5:
        seen_hashes = set()
        deduped: Dict[str, List[Path]] = {}
        for c, plist in valid_map.items():
            kept = []
            for p in sorted(plist):
                digest = _file_md5(p)
                if digest not in seen_hashes:
                    seen_hashes.add(digest)
                    kept.append(p)
                else:
                    duplicates_removed += 1
            deduped[c] = kept
        valid_map = deduped

    return valid_map, corrupted, duplicates_removed


def _precompute_leaf_masks(
    pv_train_df: pd.DataFrame,
    root: Path,
    masks_dir: Path,
    min_ratio: float,
    max_ratio: float,
    feather_radius: int,
    logger,
) -> int:
    """Cache foreground leaf masks for PlantVillage training images to accelerate A2/A5."""
    ensure_dir(masks_dir)

    def _process_one(rel_path: str) -> int:
        img_path = root / rel_path
        digest = hashlib.md5(str(img_path).encode("utf-8")).hexdigest()[:16]
        out_path = masks_dir / f"{digest}.png"
        if out_path.exists():
            return 0
        with Image.open(img_path) as im:
            rgb = np.array(im.convert("RGB"))
        alpha, is_valid = extract_leaf_mask(
            rgb,
            min_area_ratio=min_ratio,
            max_area_ratio=max_ratio,
            feather_radius=feather_radius,
        )
        if is_valid:
            cv2.imwrite(str(out_path), np.clip(alpha * 255.0, 0, 255).astype(np.uint8))
            return 1
        return 0

    created = 0
    paths = pv_train_df["image_path"].tolist()
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_process_one, p) for p in paths]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Caching PlantVillage leaf masks"):
            created += fut.result()
    logger.info(f"Precomputed/cached {created} new leaf masks in {masks_dir}")
    return created


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare PlantVillage and PlantDoc datasets.")
    parser.add_argument("--skip-masks", action="store_true", help="Skip precomputing PlantVillage leaf masks.")
    args = parser.parse_args()

    cfg = load_project_configs()
    root = Path(cfg["project_root"])
    logger = get_logger("scripts.prepare_data", log_file=root / "results" / "prepare_data.log")

    raw_pv = root / cfg["paths"]["raw_plantvillage"]
    raw_pd = root / cfg["paths"]["raw_plantdoc"]
    splits_dir = ensure_dir(root / cfg["paths"]["splits_dir"])
    results_dir = ensure_dir(root / cfg["paths"]["results_dir"])
    seed = int(cfg["project"]["seed"])
    valid_exts = tuple(cfg["dataset"]["valid_extensions"])

    _ensure_datasets_present(raw_pv, raw_pd, logger)
    pv_root = _resolve_plantvillage_root(raw_pv)

    logger.info(f"Scanning PlantVillage from: {pv_root}")
    pv_valid, pv_corrupted, _ = _scan_and_validate_domain(pv_root, valid_exts, deduplicate_md5=False)
    logger.info(f"Scanning PlantDoc from: {raw_pd} (with MD5 deduplication)")
    pd_valid, pd_corrupted, pd_dups = _scan_and_validate_domain(raw_pd, valid_exts, deduplicate_md5=True)

    logger.info(
        f"Raw scan complete | PV classes={len(pv_valid)}, corrupted={len(pv_corrupted)} | "
        f"PD classes={len(pd_valid)}, corrupted={len(pd_corrupted)}, duplicates_removed={pd_dups}"
    )

    mapping = build_class_mapping(
        available_pv_classes=pv_valid.keys(),
        available_pd_classes=pd_valid.keys(),
        output_json=root / cfg["dataset"]["class_mapping_file"],
        report_md=splits_dir / "mapping_verification_report.md",
    )
    class_to_idx: Dict[str, int] = mapping["class_to_idx"]
    pv_to_canon: Dict[str, str] = mapping["plantvillage_to_canonical"]
    pd_to_canon: Dict[str, str] = mapping["plantdoc_to_canonical"]

    # Build mapped DataFrames using relative paths from project root
    pv_records = []
    pv_counts: Dict[str, int] = {c: 0 for c in mapping["classes"]}
    for raw_cls, canon_cls in pv_to_canon.items():
        for p in sorted(pv_valid.get(raw_cls, [])):
            pv_records.append(
                {
                    "image_path": p.relative_to(root).as_posix(),
                    "raw_class": raw_cls,
                    "class_name": canon_cls,
                    "label": class_to_idx[canon_cls],
                    "domain": "plantvillage",
                }
            )
            pv_counts[canon_cls] += 1

    pd_records = []
    pd_counts: Dict[str, int] = {c: 0 for c in mapping["classes"]}
    for raw_cls, canon_cls in pd_to_canon.items():
        for p in sorted(pd_valid.get(raw_cls, [])):
            pd_records.append(
                {
                    "image_path": p.relative_to(root).as_posix(),
                    "raw_class": raw_cls,
                    "class_name": canon_cls,
                    "label": class_to_idx[canon_cls],
                    "domain": "plantdoc",
                }
            )
            pd_counts[canon_cls] += 1

    pv_df_raw = pd.DataFrame(pv_records)
    pd_df_raw = pd.DataFrame(pd_records)

    pv_split_cfg = cfg["dataset"]["splits"]["plantvillage"]
    pd_split_cfg = cfg["dataset"]["splits"]["plantdoc"]

    pv_df = split_plantvillage_manifest(
        pv_df_raw,
        train_ratio=float(pv_split_cfg["train_ratio"]),
        val_ratio=float(pv_split_cfg["val_ratio"]),
        test_ratio=float(pv_split_cfg["test_ratio"]),
        seed=seed,
    )
    pd_df = split_plantdoc_manifest(
        pd_df_raw,
        calibration_ratio=float(pd_split_cfg["calibration_ratio"]),
        seed=seed,
    )

    leakage_report = verify_no_leakage(pv_df, pd_df)
    pv_df.to_csv(root / cfg["dataset"]["plantvillage_manifest"], index=False)
    pd_df.to_csv(root / cfg["dataset"]["plantdoc_manifest"], index=False)

    stats = {
        "num_mapped_classes": mapping["num_classes"],
        "plantvillage_raw_classes": len(pv_valid),
        "plantdoc_raw_classes": len(pd_valid),
        "plantvillage_total_mapped": len(pv_df),
        "plantdoc_total_mapped": len(pd_df),
        "plantvillage_corrupted": len(pv_corrupted),
        "plantdoc_corrupted": len(pd_corrupted),
        "plantdoc_duplicates_removed": pd_dups,
        "plantvillage_splits": leakage_report["plantvillage_counts"],
        "plantdoc_splits": leakage_report["plantdoc_counts"],
        "leakage_free": leakage_report["leakage_free"],
        "plantvillage_class_counts": pv_counts,
        "plantdoc_class_counts": pd_counts,
        "corrupted_files": {"plantvillage": pv_corrupted, "plantdoc": pd_corrupted},
    }
    save_json(stats, root / cfg["dataset"]["dataset_stats_file"])

    plot_class_distribution(
        pv_counts=pv_counts,
        pd_counts=pd_counts,
        output_path=results_dir / "plots" / "class_distribution.png",
    )

    # Generate background image bank for A2/A5
    bg_cfg = cfg["dataset"]["background_replacement"]
    bg_paths = generate_field_background_bank(
        output_dir=root / cfg["paths"]["background_images_dir"],
        num_textures=int(bg_cfg["num_background_textures"]),
        seed=seed,
    )
    logger.info(f"Background image bank ready: {len(bg_paths)} textures.")

    if not args.skip_masks:
        _precompute_leaf_masks(
            pv_train_df=pv_df[pv_df["split"] == "train"],
            root=root,
            masks_dir=root / cfg["paths"]["leaf_masks_dir"],
            min_ratio=float(bg_cfg["min_leaf_area_ratio"]),
            max_ratio=float(bg_cfg["max_leaf_area_ratio"]),
            feather_radius=int(bg_cfg["feather_radius"]),
            logger=logger,
        )

    logger.info("Dataset preparation complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
