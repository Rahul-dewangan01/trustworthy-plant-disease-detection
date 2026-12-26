"""Lab-to-Field Generalization Gap computation utilities."""

from __future__ import annotations

from typing import Any, Dict


def compute_domain_gap(
    pv_test_metrics: Dict[str, Any],
    pd_ood_metrics: Dict[str, Any],
) -> Dict[str, float]:
    """Compute accuracy and Macro-F1 drops from PlantVillage test to PlantDoc OOD test."""
    pv_acc = float(pv_test_metrics["accuracy"])
    pd_acc = float(pd_ood_metrics["accuracy"])
    pv_f1 = float(pv_test_metrics["macro_f1"])
    pd_f1 = float(pd_ood_metrics["macro_f1"])

    return {
        "pv_test_acc": round(pv_acc, 5),
        "pd_ood_acc": round(pd_acc, 5),
        "generalization_gap": round(pv_acc - pd_acc, 5),
        "relative_drop_pct": round(((pv_acc - pd_acc) / max(pv_acc, 1e-8)) * 100.0, 2),
        "pv_test_macro_f1": round(pv_f1, 5),
        "pd_ood_macro_f1": round(pd_f1, 5),
        "macro_f1_gap": round(pv_f1 - pd_f1, 5),
    }
