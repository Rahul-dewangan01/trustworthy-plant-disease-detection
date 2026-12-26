"""Data loading, preprocessing, class mapping, splitting, and background replacement."""

from src.data.background_replacement import BackgroundReplacer, extract_leaf_mask, generate_field_background_bank
from src.data.dataset import ManifestImageDataset, discover_class_folders
from src.data.preprocessing import IMAGENET_MEAN, IMAGENET_STD, build_eval_transform, is_valid_image
from src.data.split_dataset import split_plantdoc_manifest, split_plantvillage_manifest, verify_no_leakage

__all__ = [
    "BackgroundReplacer",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "ManifestImageDataset",
    "build_eval_transform",
    "discover_class_folders",
    "extract_leaf_mask",
    "generate_field_background_bank",
    "is_valid_image",
    "split_plantdoc_manifest",
    "split_plantvillage_manifest",
    "verify_no_leakage",
]
