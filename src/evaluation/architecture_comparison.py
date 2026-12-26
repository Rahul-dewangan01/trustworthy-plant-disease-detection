"""Cross-architecture comparison aggregator (accuracy, macro-F1, complexity, ECE, rejection)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.utils.helpers import save_json


def build_architecture_comparison(
    rows: List[Dict[str, Any]],
    csv_path: str | Path,
    json_path: str | Path,
) -> pd.DataFrame:
    """Assemble and save the unified architecture comparison table."""
    df = pd.DataFrame(rows)
    if not df.empty and "pd_ood_acc" in df.columns:
        df = df.sort_values(by="pd_ood_acc", ascending=False).reset_index(drop=True)

    csv_out = Path(csv_path)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_out, index=False)
    save_json(df.to_dict(orient="records"), json_path)
    return df
