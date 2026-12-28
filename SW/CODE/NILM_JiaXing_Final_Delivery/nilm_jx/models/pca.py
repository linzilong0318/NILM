# -*- coding: utf-8 -*-
"""PCA（SVD 自实现）+ 解释方差曲线。

用法
----
p = PCA(n_components=20).fit(X)      # 也可 fit(X, y) 忽略 y
Z = p.transform(X)
r = p.explained_variance_ratio_      # (n_comp,)
Z = p.fit_transform(X)
p.save(path); p2 = PCA().load(path)
"""
from __future__ import annotations

import numpy as np

from .base import StandardScaler, as_2d


class PCA:
    def __init__(self, n_components=None, whiten: bool = False, scale: bool = True):
        self.n_components = n_components
        self.whiten = bool(whiten)
        self.scale = bool(scale)
        self.scaler_ = None
        self.mean_ = None
        self.components_ = None          # (k, F) 主方向（行向量）
        self.explained_variance_ = None  # (k,) 特征值
        self.explained_variance_ratio_ = None
        self.singular_values_ = None
        self.n_features_in_ = None

    def fit(self, X, y=None):
        X = as_2d(X)
        self.n_features_in_ = X.shape[1]
        if self.scale:
            self.scaler_ = StandardScaler().fit(X)
            Xs = self.scaler_.transform(X)
        else:
            Xs = X
        self.mean_ = Xs.mean(axis=0)
        Xc = Xs - self.mean_
        # SVD：Xc = U S Vt；Vt 的行即主方向
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        ev = (S ** 2) / max(Xc.shape[0] - 1, 1)
        k = self.n_components or min(Xc.shape)
        k = int(min(k, S.size))
        self.components_ = Vt[:k]
        self.explained_variance_ = ev[:k]
        self.singular_values_ = S[:k]
        tot = ev.sum() if ev.size else 0.0
        self.explained_variance_ratio_ = ev[:k] / tot if tot > 0 else np.zeros(k)
        return self

    def transform(self, X):
        X = as_2d(X)
        Xs = self.scaler_.transform(X) if self.scaler_ is not None else X
        Z = (Xs - self.mean_) @ self.components_.T
        if self.whiten:
            Z = Z / np.sqrt(np.maximum(self.explained_variance_, 1e-12))
        return Z

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        Z = as_2d(Z)
        if self.whiten:
            Z = Z * np.sqrt(np.maximum(self.explained_variance_, 1e-12))
        Xs = Z @ self.components_ + self.mean_
        return self.scaler_.inverse_transform(Xs) if self.scaler_ is not None else Xs

    def cumulative_ratio(self):
        return np.cumsum(self.explained_variance_ratio_)

    def save(self, path):
        d = {"components_": self.components_,
             "explained_variance_": self.explained_variance_,
             "explained_variance_ratio_": self.explained_variance_ratio_,
             "singular_values_": self.singular_values_, "mean_": self.mean_,
             "meta": np.asarray([self.n_features_in_, self.whiten, self.scale,
                                 len(self.explained_variance_)])}
        if self.scaler_ is not None:
            d["scaler_mean_"] = self.scaler_.mean_
            d["scaler_scale_"] = self.scaler_.scale_
        np.savez_compressed(path, **d)
        return path

    def load(self, path):
        with np.load(path, allow_pickle=True) as z:
            d = {k: z[k] for k in z.keys()}
        self.components_ = d["components_"]
        self.explained_variance_ = d["explained_variance_"]
        self.explained_variance_ratio_ = d["explained_variance_ratio_"]
        self.singular_values_ = d["singular_values_"]
        self.mean_ = d["mean_"]
        meta = d["meta"]
        self.n_features_in_ = int(meta[0])
        self.whiten = bool(meta[1])
        self.scale = bool(meta[2])
        self.n_components = int(meta[3])
        if "scaler_mean_" in d:
            self.scaler_ = StandardScaler()
            self.scaler_.mean_ = d["scaler_mean_"]
            self.scaler_.scale_ = d["scaler_scale_"]
        return self
