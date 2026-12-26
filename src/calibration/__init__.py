"""Uncertainty estimation, calibration, and selective prediction (rejection) modules."""

from src.calibration.ece import compute_calibration_metrics, compute_ece
from src.calibration.mc_dropout import enable_mc_dropout, mc_dropout_predict_batch, mc_dropout_predict_loader
from src.calibration.rejection import evaluate_rejection_thresholds, plot_risk_coverage_curve, selective_decision
from src.calibration.reliability_diagram import plot_reliability_diagram
from src.calibration.temperature_scaling import TemperatureScaler

__all__ = [
    "TemperatureScaler",
    "compute_calibration_metrics",
    "compute_ece",
    "enable_mc_dropout",
    "evaluate_rejection_thresholds",
    "mc_dropout_predict_batch",
    "mc_dropout_predict_loader",
    "plot_reliability_diagram",
    "plot_risk_coverage_curve",
    "selective_decision",
]
