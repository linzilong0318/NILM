# -*- coding: utf-8 -*-
"""高斯朴素贝叶斯（自实现，带方差平滑；可选按类先验均衡）。"""
from __future__ import annotations

import numpy as np

from .base import BaseClassifier


class GaussianNBClassifier(BaseClassifier):
    name = "gnb"

    def __init__(self, var_smoothing: float = 1e-3, scale: bool = True, class_prior=None):
        super().__init__(scale=scale)
        self.var_smoothing = float(var_smoothing)
        self.class_prior = class_prior
        self.theta_ = None
        self.var_ = None
        self.priors_ = None

    def _fit(self, X, y_enc):
        K = self.n_classes_
        self.theta_ = np.zeros((K, X.shape[1]))
        self.var_ = np.zeros((K, X.shape[1]))
        eps = self.var_smoothing * (X.var(axis=0).max() + 1e-12)
        for c in range(K):
            Xc = X[y_enc == c]
            self.theta_[c] = Xc.mean(axis=0)
            self.var_[c] = Xc.var(axis=0) + eps
        if self.class_prior is not None:
            pr = np.asarray(self.class_prior, dtype=np.float64)
            self.priors_ = pr / pr.sum()
        else:
            self.priors_ = np.asarray([(y_enc == c).mean() for c in range(K)])
        return self

    def _predict_proba(self, X):
        n = X.shape[0]
        logp = np.zeros((n, self.n_classes_))
        for c in range(self.n_classes_):
            d = X - self.theta_[c]
            logp[:, c] = (-0.5 * np.sum(np.log(2 * np.pi * self.var_[c]))
                          - 0.5 * np.sum(d ** 2 / self.var_[c], axis=1)
                          + np.log(self.priors_[c] + 1e-12))
        logp -= logp.max(axis=1, keepdims=True)
        return np.exp(logp)

    def _state(self):
        return {"theta_": self.theta_, "var_": self.var_, "priors_": self.priors_}

    def _load_state(self, d):
        self.theta_ = d["theta_"]
        self.var_ = d["var_"]
        self.priors_ = d["priors_"]
