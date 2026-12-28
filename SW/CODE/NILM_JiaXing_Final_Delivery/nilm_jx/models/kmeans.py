# -*- coding: utf-8 -*-
"""KMeans（自实现，k-means++ 初始化，多次重启取最优）——供无监督聚类/伪标签用。"""
from __future__ import annotations

import numpy as np

from .base import StandardScaler, as_2d


class KMeans:
    def __init__(self, n_clusters: int = 8, n_init: int = 5, max_iter: int = 200,
                 tol: float = 1e-6, seed: int = 0, scale: bool = True):
        self.n_clusters = int(n_clusters)
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.seed = int(seed)
        self.scale = bool(scale)
        self.scaler_ = None
        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = 0

    def _init_centers(self, X, rng):
        n, F = X.shape
        k = min(self.n_clusters, n)
        centers = np.empty((k, F))
        centers[0] = X[rng.integers(0, n)]
        d2 = ((X - centers[0]) ** 2).sum(axis=1)
        for c in range(1, k):
            p = d2 / max(d2.sum(), 1e-12)
            j = int(rng.choice(n, p=p))
            centers[c] = X[j]
            d2 = np.minimum(d2, ((X - centers[c]) ** 2).sum(axis=1))
        return centers

    def fit(self, X, y=None):
        X = as_2d(X)
        if self.scale:
            self.scaler_ = StandardScaler().fit(X)
            Xs = self.scaler_.transform(X)
        else:
            Xs = X
        rng = np.random.default_rng(self.seed)
        best = None
        for _ in range(self.n_init):
            centers = self._init_centers(Xs, rng)
            last = None
            it = 0
            for it in range(1, self.max_iter + 1):
                d2 = ((Xs[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
                lab = d2.argmin(axis=1)
                inertia = float(d2[np.arange(Xs.shape[0]), lab].sum())
                new = np.empty_like(centers)
                for c in range(centers.shape[0]):
                    m = lab == c
                    new[c] = Xs[m].mean(axis=0) if m.any() else centers[c]
                shift = float(((new - centers) ** 2).sum())
                centers = new
                if last is not None and abs(last - inertia) < self.tol * max(abs(last), 1.0):
                    break
                last = inertia
            if best is None or inertia < best[0]:
                best = (inertia, centers.copy(), lab.copy(), it)
        self.inertia_, self.cluster_centers_, self.labels_, self.n_iter_ = best
        return self

    def transform(self, X):
        X = as_2d(X)
        Xs = self.scaler_.transform(X) if self.scaler_ is not None else X
        return np.sqrt(((Xs[:, None, :] - self.cluster_centers_[None, :, :]) ** 2).sum(axis=2))

    def predict(self, X):
        return self.transform(X).argmin(axis=1)

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_

    def predict_proba(self, X):
        d2 = np.maximum(self.transform(X) ** 2, 1e-12)
        w = 1.0 / d2
        return w / w.sum(axis=1, keepdims=True)

    def save(self, path):
        d = {"cluster_centers_": self.cluster_centers_, "inertia_": np.asarray([self.inertia_])}
        if self.scaler_ is not None:
            d["scaler_mean_"] = self.scaler_.mean_
            d["scaler_scale_"] = self.scaler_.scale_
        np.savez_compressed(path, **d)
        return path

    def load(self, path):
        with np.load(path, allow_pickle=True) as z:
            d = {k: z[k] for k in z.keys()}
        self.cluster_centers_ = d["cluster_centers_"]
        self.inertia_ = float(d["inertia_"][0])
        if "scaler_mean_" in d:
            self.scaler_ = StandardScaler()
            self.scaler_.mean_ = d["scaler_mean_"]
            self.scaler_.scale_ = d["scaler_scale_"]
        return self
