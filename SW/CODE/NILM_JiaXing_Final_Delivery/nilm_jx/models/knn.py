# -*- coding: utf-8 -*-
"""kNN（标准化 + 欧氏距离，自实现；支持距离加权与分块计算控制内存）。"""
from __future__ import annotations

import numpy as np

from .base import BaseClassifier


class KNNClassifier(BaseClassifier):
    name = "knn"

    def __init__(self, k: int = 5, weights: str = "distance", scale: bool = True,
                 batch: int = 512):
        super().__init__(scale=scale)
        self.k = int(k)
        self.weights = weights
        self.batch = int(batch)
        self.X_ = None
        self.y_enc_ = None

    def _fit(self, X, y_enc):
        self.X_ = X
        self.y_enc_ = y_enc
        return self

    def _predict_proba(self, X):
        n = X.shape[0]
        k = min(self.k, self.X_.shape[0])
        P = np.zeros((n, self.n_classes_))
        Xn = (self.X_ ** 2).sum(axis=1)
        for s in range(0, n, self.batch):
            e = min(s + self.batch, n)
            Xb = X[s:e]
            # 欧氏距离平方（分块，避免 n_test*n_train*F 内存爆）
            d2 = Xn[None, :] - 2.0 * (Xb @ self.X_.T) + (Xb ** 2).sum(axis=1)[:, None]
            np.maximum(d2, 0.0, out=d2)
            idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
            dd = np.take_along_axis(d2, idx, axis=1)
            order = np.argsort(dd, axis=1)
            idx = np.take_along_axis(idx, order, axis=1)
            dd = np.take_along_axis(dd, order, axis=1)
            if self.weights == "distance":
                w = 1.0 / (np.sqrt(dd) + 1e-9)
            else:
                w = np.ones_like(dd)
            lab = self.y_enc_[idx]
            for j in range(k):
                P[s:e, :] += (lab[:, j][:, None] == np.arange(self.n_classes_)[None, :]) * w[:, j][:, None]
        return P

    def _state(self):
        return {"X_": self.X_, "y_enc_": self.y_enc_.astype(np.int64),
                "meta": np.asarray([self.k, 1.0 if self.weights == "distance" else 0.0])}

    def _load_state(self, d):
        self.X_ = d["X_"]
        self.y_enc_ = d["y_enc_"].astype(np.int64)
        self.k = int(d["meta"][0])
        self.weights = "distance" if d["meta"][1] > 0.5 else "uniform"
