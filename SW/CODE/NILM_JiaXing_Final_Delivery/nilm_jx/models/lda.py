# -*- coding: utf-8 -*-
"""多类 LDA（类内/类间散度矩阵，自实现，带收缩正则）+ 判别投影与最近质心分类。

数学
----
  S_w = sum_c sum_{x in c} (x - mu_c)(x - mu_c)^T     （类内散度）
  S_b = sum_c n_c (mu_c - mu)(mu_c - mu)^T            （类间散度）
  广义特征问题 S_b w = lambda S_w w  -> 用 pinv(S_w) S_b 的特征分解求解。
  S_w 病态时加收缩：S_w <- (1-s) S_w + s * trace(S_w)/F * I
"""
from __future__ import annotations

import numpy as np

from .base import StandardScaler, as_2d


class LDA:
    def __init__(self, n_components=None, shrinkage: float = 0.01, scale: bool = True):
        self.n_components = n_components
        self.shrinkage = float(shrinkage)
        self.scale = bool(scale)
        self.scaler_ = None
        self.classes_ = None
        self.means_ = None          # (K,F) 原始空间类均值
        self.priors_ = None
        self.components_ = None     # (k,F) 判别方向
        self.eigenvalues_ = None
        self.explained_variance_ratio_ = None
        self.proj_means_ = None     # (K,k) 投影空间类均值
        self.n_features_in_ = None

    def fit(self, X, y):
        X = as_2d(X)
        y = np.asarray(y).astype(str)
        self.n_features_in_ = X.shape[1]
        if self.scale:
            self.scaler_ = StandardScaler().fit(X)
            Xs = self.scaler_.transform(X)
        else:
            Xs = X
        self.classes_ = np.unique(y)
        K = self.classes_.size
        F = Xs.shape[1]
        mu = Xs.mean(axis=0)
        Sw = np.zeros((F, F))
        Sb = np.zeros((F, F))
        means = []
        priors = []
        for c in self.classes_:
            Xc = Xs[y == c]
            mc = Xc.mean(axis=0)
            means.append(mc)
            priors.append(Xc.shape[0] / Xs.shape[0])
            d = Xc - mc
            Sw += d.T @ d
            dv = (mc - mu).reshape(-1, 1)
            Sb += Xc.shape[0] * (dv @ dv.T)
        self.means_ = np.asarray(means)
        self.priors_ = np.asarray(priors)
        # 收缩正则
        if self.shrinkage > 0:
            tr = np.trace(Sw) / max(F, 1)
            Sw = (1.0 - self.shrinkage) * Sw + self.shrinkage * tr * np.eye(F)
        M = np.linalg.pinv(Sw) @ Sb
        evals, evecs = np.linalg.eig(M)
        evals = np.real(evals)
        evecs = np.real(evecs)
        order = np.argsort(evals)[::-1]
        evals, evecs = evals[order], evecs[:, order]
        k = self.n_components or min(K - 1, F)
        k = int(min(k, evals.size))
        self.components_ = evecs[:, :k].T                     # (k,F)
        self.eigenvalues_ = np.maximum(evals[:k], 0.0)
        tot = self.eigenvalues_.sum()
        self.explained_variance_ratio_ = (self.eigenvalues_ / tot if tot > 0
                                          else np.zeros(k))
        self.proj_means_ = self.means_ @ self.components_.T
        return self

    def transform(self, X):
        X = as_2d(X)
        Xs = self.scaler_.transform(X) if self.scaler_ is not None else X
        return Xs @ self.components_.T

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)

    def predict(self, X):
        Z = self.transform(X)
        d = ((Z[:, None, :] - self.proj_means_[None, :, :]) ** 2).sum(axis=2)
        return self.classes_[np.argmin(d, axis=1)]

    def predict_proba(self, X):
        Z = self.transform(X)
        d = ((Z[:, None, :] - self.proj_means_[None, :, :]) ** 2).sum(axis=2)
        logp = -d / (2.0 * (np.median(d) + 1e-9))
        logp = logp + np.log(self.priors_ + 1e-12)[None, :]
        logp -= logp.max(axis=1, keepdims=True)
        P = np.exp(logp)
        return P / P.sum(axis=1, keepdims=True)

    def save(self, path):
        d = {"classes_": self.classes_.astype(str), "means_": self.means_,
             "priors_": self.priors_, "components_": self.components_,
             "eigenvalues_": self.eigenvalues_,
             "explained_variance_ratio_": self.explained_variance_ratio_,
             "proj_means_": self.proj_means_,
             "meta": np.asarray([self.n_features_in_, self.shrinkage, self.scale])}
        if self.scaler_ is not None:
            d["scaler_mean_"] = self.scaler_.mean_
            d["scaler_scale_"] = self.scaler_.scale_
        np.savez_compressed(path, **d)
        return path

    def load(self, path):
        with np.load(path, allow_pickle=True) as z:
            d = {k: z[k] for k in z.keys()}
        self.classes_ = np.asarray([str(x) for x in d["classes_"].tolist()])
        self.means_ = d["means_"]
        self.priors_ = d["priors_"]
        self.components_ = d["components_"]
        self.eigenvalues_ = d["eigenvalues_"]
        self.explained_variance_ratio_ = d["explained_variance_ratio_"]
        self.proj_means_ = d["proj_means_"]
        meta = d["meta"]
        self.n_features_in_ = int(meta[0])
        self.shrinkage = float(meta[1])
        self.scale = bool(meta[2])
        if "scaler_mean_" in d:
            self.scaler_ = StandardScaler()
            self.scaler_.mean_ = d["scaler_mean_"]
            self.scaler_.scale_ = d["scaler_scale_"]
        return self
