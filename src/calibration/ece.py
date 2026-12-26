"""Expected Calibration Error (ECE), MCE, NLL, and Brier score calculations."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


def compute_ece(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 15,
) -> Dict[str, Any]:
    """Compute Expected Calibration Error and per-bin reliability statistics."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == targets).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    bin_accs = []
    bin_confs = []
    bin_counts = []
    ece = 0.0
    mce = 0.0
    n_total = float(len(targets))

    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)

        count = int(np.sum(in_bin))
        bin_counts.append(count)
        if count > 0:
            acc_bin = float(np.mean(accuracies[in_bin]))
            conf_bin = float(np.mean(confidences[in_bin]))
            gap = abs(acc_bin - conf_bin)
            ece += (float(count) / n_total) * gap
            mce = max(mce, gap)
            bin_accs.append(acc_bin)
            bin_confs.append(conf_bin)
        else:
            bin_accs.append(0.0)
            bin_confs.append(0.5 * (low + high))

    return {
        "ece": round(float(ece), 5),
        "mce": round(float(mce), 5),
        "n_bins": int(n_bins),
        "bin_boundaries": bin_boundaries.tolist(),
        "bin_accuracies": [round(x, 5) for x in bin_accs],
        "bin_confidences": [round(x, 5) for x in bin_confs],
        "bin_counts": bin_counts,
    }


def compute_calibration_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 15,
) -> Dict[str, Any]:
    """Compute ECE, MCE, Negative Log-Likelihood (NLL), and multiclass Brier score."""
    ece_info = compute_ece(probs, targets, n_bins=n_bins)
    eps = 1e-12
    clipped = np.clip(probs, eps, 1.0)
    nll = float(-np.mean(np.log(clipped[np.arange(len(targets)), targets])))

    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(len(targets)), targets] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    ece_info["nll"] = round(nll, 5)
    ece_info["brier_score"] = round(brier, 5)
    return ece_info
