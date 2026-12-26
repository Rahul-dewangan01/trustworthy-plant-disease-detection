"""Configuration loading, JSON/YAML serialization, and path utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import yaml


def get_project_root() -> Path:
    """Return the root directory of the plant-disease-robustness repository."""
    return Path(__file__).resolve().parents[2]


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if it does not exist, returning its Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML file into a dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def load_project_configs(config_dir: str | Path | None = None) -> Dict[str, Any]:
    """Load and merge config.yaml, dataset_config.yaml, and training_config.yaml."""
    root = get_project_root()
    cfg_dir = Path(config_dir) if config_dir else root / "config"
    merged: Dict[str, Any] = {}
    for filename in ("config.yaml", "dataset_config.yaml", "training_config.yaml"):
        file_path = cfg_dir / filename
        if file_path.exists():
            merged.update(load_yaml(file_path))
    merged["project_root"] = str(root)
    return merged


def save_json(data: Any, path: str | Path, indent: int = 2) -> Path:
    """Serialize data as UTF-8 JSON, creating parent directories automatically."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, default=str)
    return p


def load_json(path: str | Path) -> Any:
    """Load JSON data from disk."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def format_duration(seconds: float) -> str:
    """Format elapsed seconds into a compact human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rem = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0:
        return f"{hours}h {minutes}m {rem}s"
    return f"{minutes}m {rem}s"
