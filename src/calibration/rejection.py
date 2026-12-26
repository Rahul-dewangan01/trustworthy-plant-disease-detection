"""Confidence-based selective prediction (rejection) and risk-coverage evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.utils.plotting import set_publication_style

CLI_REJECTION_MESSAGE = "I don't know. Please consult an agricultural expert."
UI_REJECTION_MESSAGE = "Uncertain prediction. Please consult an agricultural expert."


def selective_decision(
    confidence: float,
    threshold: float,
    for_ui: bool = False,
) -> Dict[str, Any]:
    """Return acceptance status and advisory message for a single confidence score."""
    accepted = float(confidence) >= float(threshold)
    if accepted:
        msg = "High-confidence prediction (above rejection threshold). Still verify visually before treatment."
    else:
        msg = UI_REJECTION_MESSAGE if for_ui else CLI_REJECTION_MESSAGE
    return {
        "accepted": accepted,
        "confidence": float(confidence),
        "threshold": float(threshold),
        "message": msg,
    }


def evaluate_rejection_thresholds(
    probs: np.ndarray,
    targets: np.ndarray,
    thresholds: Sequence[float],
    uncertainty_scores: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Sweep confidence thresholds and compute coverage, accepted accuracy, risk, and AUROC."""
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == targets).astype(np.int32)
    n_total = len(targets)

    # AUROC for detecting errors / reliability (1 = correct prediction)
    try:
        if len(np.unique(correct)) == 2:
            auroc_conf = float(roc_auc_score(correct, confidences))
            auroc_unc = float(roc_auc_score(correct, -uncertainty_scores)) if uncertainty_scores is not None else None
        else:
            auroc_conf = None
            auroc_unc = None
    except Exception:
        auroc_conf = None
        auroc_unc = None

    rows: List[Dict[str, Any]] = []
    for thr in thresholds:
        mask = confidences >= float(thr)
        accepted_count = int(np.sum(mask))
        coverage = float(accepted_count) / float(max(1, n_total))
        rejection_rate = 1.0 - coverage
        if accepted_count > 0:
            acc_accepted = float(np.mean(correct[mask]))
            risk = 1.0 - acc_accepted
        else:
            acc_accepted = np.nan
            risk = np.nan

        rows.append(
            {
                "threshold": round(float(thr), 3),
                "accepted_count": accepted_count,
                "rejected_count": int(n_total - accepted_count),
                "coverage": round(coverage, 5),
                "rejection_rate": round(rejection_rate, 5),
                "accepted_accuracy": round(acc_accepted, 5) if not np.isnan(acc_accepted) else None,
                "risk": round(risk, 5) if not np.isnan(risk) else None,
                "auroc_confidence": round(auroc_conf, 5) if auroc_conf is not None else None,
                "auroc_entropy": round(auroc_unc, 5) if auroc_unc is not None else None,
            }
        )

    return {
        "rows": rows,
        "auroc_confidence": round(auroc_conf, 5) if auroc_conf is not None else None,
        "auroc_entropy": round(auroc_unc, 5) if auroc_unc is not None else None,
        "baseline_accuracy": round(float(np.mean(correct)), 5),
    }


def plot_risk_coverage_curve(
    rejection_curves: Dict[str, pd.DataFrame],
    output_path: str | Path,
) -> Path:
    """Plot risk-coverage and accepted-accuracy-vs-coverage curves across models."""
    set_publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    colors = ["#1b5e20", "#0277bd", "#c62828", "#6a1b9a", "#ef6c00"]

    for idx, (label, df) in enumerate(rejection_curves.items()):
        valid = df.dropna(subset=["accepted_accuracy", "risk"]).sort_values("coverage")
        if valid.empty:
            continue
        c = colors[idx % len(colors)]
        axes[0].plot(valid["coverage"] * 100.0, valid["risk"] * 100.0, marker="o", markersize=4, color=c, label=label)
        axes[1].plot(valid["coverage"] * 100.0, valid["accepted_accuracy"] * 100.0, marker="o", markersize=4, color=c, label=label)

    axes[0].set_xlabel("Coverage (% of Samples Accepted)")
    axes[0].set_ylabel("Selective Risk / Error Rate (%)")
    axes[0].set_title("Risk-Coverage Curve (Lower is Better)")
    axes[0].legend()

    axes[1].set_xlabel("Coverage (% of Samples Accepted)")
    axes[1].set_ylabel("Accuracy on Accepted Samples (%)")
    axes[1].set_title("Selective Accuracy vs. Coverage (Higher is Better)")
    axes[1].legend()

    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out
