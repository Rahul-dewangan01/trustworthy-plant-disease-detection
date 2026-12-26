"""Post-hoc temperature scaling fitted on held-out PlantDoc calibration logits."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.utils.helpers import load_json, save_json


def softmax_numpy(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over axis=1."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    return exp_l / np.sum(exp_l, axis=1, keepdims=True)


class TemperatureScaler(nn.Module):
    """Single-parameter temperature scaling for logit calibration."""

    def __init__(self, initial_temperature: float = 1.0) -> None:
        super().__init__()
        init_log_t = float(np.log(max(initial_temperature, 1e-3)))
        self.log_temperature = nn.Parameter(torch.tensor([init_log_t], dtype=torch.float32))

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temperature).clamp(min=0.05, max=20.0).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temp = torch.exp(self.log_temperature).clamp(min=0.05, max=20.0)
        return logits / temp

    def fit(
        self,
        cal_logits: np.ndarray,
        cal_targets: np.ndarray,
        lr: float = 0.01,
        max_iter: int = 100,
    ) -> Dict[str, float]:
        """Optimize temperature on held-out calibration logits using L-BFGS NLL minimization."""
        logits_t = torch.tensor(cal_logits, dtype=torch.float32)
        targets_t = torch.tensor(cal_targets, dtype=torch.long)
        nll_criterion = nn.CrossEntropyLoss()

        before_nll = float(nll_criterion(logits_t, targets_t).item())
        optimizer = optim.LBFGS([self.log_temperature], lr=lr, max_iter=max_iter)

        def _closure():
            optimizer.zero_grad()
            loss = nll_criterion(self.forward(logits_t), targets_t)
            loss.backward()
            return loss

        optimizer.step(_closure)
        with torch.no_grad():
            after_nll = float(nll_criterion(self.forward(logits_t), targets_t).item())

        return {
            "temperature": round(self.temperature, 5),
            "cal_nll_before": round(before_nll, 5),
            "cal_nll_after": round(after_nll, 5),
        }

    def scale_logits(self, logits: np.ndarray) -> np.ndarray:
        """Apply fitted temperature to raw numpy logits."""
        return logits / self.temperature

    def predict_probs(self, logits: np.ndarray) -> np.ndarray:
        """Return calibrated softmax probabilities from raw numpy logits."""
        return softmax_numpy(self.scale_logits(logits))

    def save(self, path: str | Path, extra_metadata: Dict[str, float] | None = None) -> Path:
        payload = {"temperature": self.temperature}
        if extra_metadata:
            payload.update(extra_metadata)
        return save_json(payload, path)

    @classmethod
    def load(cls, path: str | Path) -> "TemperatureScaler":
        data = load_json(path)
        return cls(initial_temperature=float(data["temperature"]))
