"""Evaluation metrics, domain-gap calculation, confusion matrices, and benchmarks."""

from src.evaluation.architecture_comparison import build_architecture_comparison
from src.evaluation.confusion_matrix import plot_confusion_matrix
from src.evaluation.domain_gap import compute_domain_gap
from src.evaluation.evaluate import evaluate_model, predict_loader
from src.evaluation.inference_benchmark import benchmark_inference
from src.evaluation.metrics import compute_classification_metrics

__all__ = [
    "benchmark_inference",
    "build_architecture_comparison",
    "compute_classification_metrics",
    "compute_domain_gap",
    "evaluate_model",
    "plot_confusion_matrix",
    "predict_loader",
]
