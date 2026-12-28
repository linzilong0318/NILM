"""Clean LightGBM multiclass wrapper with Unicode-safe serialization."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np


class LGBMClassifier:
    """Multiclass LightGBM wrapper aligned with the NILM tabular feature branch."""

    def __init__(
        self,
        num_classes: int = 20,
        params: dict[str, Any] | None = None,
        n_estimators: int = 50,
        early_stopping_rounds: int = 20,
        seed: int = 42,
    ) -> None:
        self.num_classes = num_classes
        self.n_estimators = n_estimators
        self.early_stopping_rounds = early_stopping_rounds
        self.params: dict[str, Any] = {
            "objective": "multiclass",
            "num_class": num_classes,
            "num_leaves": 15,
            "learning_rate": 0.1,
            "min_child_samples": 10,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "reg_lambda": 1.0,
            "random_state": seed,
            "verbose": -1,
            "force_col_wise": True,
        }
        if params:
            self.params.update(params)
        self.booster: lgb.Booster | None = None
        self.feature_names: list[str] | None = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        feature_names: list[str] | None = None,
    ) -> LGBMClassifier:
        self.feature_names = feature_names
        ds_train = lgb.Dataset(X_train, label=y_train, feature_name=feature_names or "auto")
        valid_sets = []
        callbacks = []
        if X_val is not None and y_val is not None:
            ds_val = lgb.Dataset(X_val, label=y_val, reference=ds_train)
            valid_sets.append(ds_val)
            if self.early_stopping_rounds > 0:
                callbacks.append(lgb.early_stopping(self.early_stopping_rounds, verbose=False))

        self.booster = lgb.train(
            self.params,
            ds_train,
            num_boost_round=self.n_estimators,
            valid_sets=valid_sets or None,
            callbacks=callbacks or None,
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.booster is None:
            raise RuntimeError("LGBMClassifier has not been fitted or loaded.")
        proba = np.asarray(self.booster.predict(X), dtype=np.float64)
        if proba.ndim == 1:
            proba = proba.reshape(1, -1)
        return proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    @property
    def num_trees(self) -> int:
        if self.booster is None:
            return 0
        return int(self.booster.num_trees())

    def feature_importance(self, importance_type: str = "gain") -> np.ndarray:
        if self.booster is None:
            raise RuntimeError("LGBMClassifier has not been fitted or loaded.")
        return np.asarray(self.booster.feature_importance(importance_type=importance_type))

    def save(self, path: str | Path) -> Path:
        if self.booster is None:
            raise RuntimeError("Cannot save an unfitted model.")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        # Use model_to_string() to avoid LightGBM C++ non-ASCII path issues on macOS/Windows
        out.write_text(self.booster.model_to_string(), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> LGBMClassifier:
        model_str = Path(path).read_text(encoding="utf-8")
        booster = lgb.Booster(model_str=model_str)
        obj = cls(num_classes=booster.num_model_per_iteration())
        obj.booster = booster
        return obj
