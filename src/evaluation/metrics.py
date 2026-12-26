"""Classification metrics computation (accuracy, macro-F1, precision, recall, per-class F1)."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
) -> Dict[str, Any]:
    """Compute overall and per-class classification metrics."""
    labels = list(range(len(class_names)))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    macro_prec = float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    per_class_f1_arr = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)

    per_class_f1 = {
        class_names[i]: round(float(per_class_f1_arr[i]), 5)
        for i in range(len(class_names))
    }

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": round(acc, 5),
        "macro_f1": round(macro_f1, 5),
        "precision_macro": round(macro_prec, 5),
        "recall_macro": round(macro_rec, 5),
        "num_samples": int(len(y_true)),
        "per_class_f1": per_class_f1,
        "classification_report": report_dict,
    }
