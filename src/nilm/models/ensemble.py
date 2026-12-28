"""Weighted probability ensemble for multi-branch NILM classification."""
from __future__ import annotations

import numpy as np


class WeightedEnsemble:
    """Combines probability distributions from heterogeneous models (e.g. LGBM + PyTorch CNN1D)."""

    def __init__(self, weights: dict[str, float]) -> None:
        if not weights:
            raise ValueError("weights must be a non-empty dict.")
        total = float(sum(weights.values()))
        if total <= 0.0:
            raise ValueError("Sum of weights must be positive.")
        self.weights: dict[str, float] = {k: float(v) / total for k, v in weights.items()}

    def fuse(self, proba_by_model: dict[str, np.ndarray]) -> np.ndarray:
        """Return fused `(N, num_classes)` probability matrix."""
        missing = [k for k in self.weights if k not in proba_by_model]
        if missing:
            raise KeyError(f"Missing model probabilities for: {missing}")

        fused: np.ndarray | None = None
        for name, weight in self.weights.items():
            p = np.asarray(proba_by_model[name], dtype=np.float64)
            fused = (weight * p) if fused is None else (fused + weight * p)
        assert fused is not None
        return fused

    def predict(self, proba_by_model: dict[str, np.ndarray]) -> np.ndarray:
        return self.fuse(proba_by_model).argmax(axis=1)
