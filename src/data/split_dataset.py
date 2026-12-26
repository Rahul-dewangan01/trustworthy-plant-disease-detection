"""Stratified dataset splitting with strict leakage prevention between domains."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


def split_plantvillage_manifest(
    records_df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Create stratified 70/15/15 train/val/test splits for PlantVillage."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-5:
        raise ValueError("PlantVillage split ratios must sum to 1.0.")

    df = records_df.copy().reset_index(drop=True)
    y = df["label"].values

    train_idx, temp_idx = train_test_split(
        df.index.values,
        test_size=(val_ratio + test_ratio),
        stratify=y,
        random_state=seed,
    )

    temp_y = df.loc[temp_idx, "label"].values
    rel_test = test_ratio / (val_ratio + test_ratio)
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=rel_test,
        stratify=temp_y,
        random_state=seed,
    )

    df["split"] = ""
    df.loc[train_idx, "split"] = "train"
    df.loc[val_idx, "split"] = "val"
    df.loc[test_idx, "split"] = "test"
    return df


def split_plantdoc_manifest(
    records_df: pd.DataFrame,
    calibration_ratio: float = 0.25,
    seed: int = 42,
) -> pd.DataFrame:
    """Split PlantDoc into a disjoint held-out calibration subset and main OOD test set.

    Guarantees zero overlap between calibration and OOD test samples, and uses
    stratified sampling across mapped classes where class counts allow.
    """
    df = records_df.copy().reset_index(drop=True)
    y = df["label"].values

    # Check minimum class count for stratification
    counts = pd.Series(y).value_counts()
    strat = y if int(counts.min()) >= 4 else None

    ood_idx, cal_idx = train_test_split(
        df.index.values,
        test_size=calibration_ratio,
        stratify=strat,
        random_state=seed,
    )

    df["split"] = ""
    df.loc[cal_idx, "split"] = "calibration"
    df.loc[ood_idx, "split"] = "ood_test"
    return df


def verify_no_leakage(pv_df: pd.DataFrame, pd_df: pd.DataFrame) -> Dict[str, object]:
    """Assert zero file overlap across splits within and across PlantVillage and PlantDoc."""
    pv_splits = {s: set(pv_df.loc[pv_df["split"] == s, "image_path"]) for s in ("train", "val", "test")}
    pd_splits = {s: set(pd_df.loc[pd_df["split"] == s, "image_path"]) for s in ("calibration", "ood_test")}

    pv_tv_overlap = len(pv_splits["train"] & pv_splits["val"])
    pv_tt_overlap = len(pv_splits["train"] & pv_splits["test"])
    pv_vt_overlap = len(pv_splits["val"] & pv_splits["test"])
    pd_cal_ood_overlap = len(pd_splits["calibration"] & pd_splits["ood_test"])

    all_pv = pv_splits["train"] | pv_splits["val"] | pv_splits["test"]
    all_pd = pd_splits["calibration"] | pd_splits["ood_test"]
    cross_overlap = len(all_pv & all_pd)

    assert pv_tv_overlap == 0 and pv_tt_overlap == 0 and pv_vt_overlap == 0, "PlantVillage split leakage!"
    assert pd_cal_ood_overlap == 0, "PlantDoc calibration/OOD test leakage!"
    assert cross_overlap == 0, "Cross-domain leakage!"

    return {
        "leakage_free": True,
        "plantvillage_counts": {k: len(v) for k, v in pv_splits.items()},
        "plantdoc_counts": {k: len(v) for k, v in pd_splits.items()},
    }
