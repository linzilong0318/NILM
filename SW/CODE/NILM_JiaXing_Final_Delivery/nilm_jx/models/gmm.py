# -*- coding: utf-8 -*-
"""高斯混合模型 GMM（自实现 EM，协方差支持 full/diag）——供无监督/软聚类用。"""
from __future__ import annotations

import numpy as np

from .base import StandardScaler, as_2d


def _logsumexp(a, axis=1):
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


class GaussianMixture:
    def __init__(self, n_components: int = 4, covariance_type: str = "diag",
                 n_init: int = 2, max_iter: int = 150, tol: float = 1e-4,
                 reg: float = 1e-3, seed: int = 0, scale: bool = True):
        self.n_components = int(n_components)
        self.covariance_type = covariance_type
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.reg = float(reg)
        self.seed = int(seed)
        self.scale = bool(scale)
        self.scaler_ = None
        self.weights_ = None
        self.means_ = None
        self.covariances_ = None
        self.lower_bound_ = None

    def _mvn_logpdf(self, X, mean, cov):
        F = X.shape[1]
        if self.covariance_type == "full":
            L = np.linalg.cholesky(cov)
            sol = np.linalg.solve(L, (X - mean).T).T
            logdet = 2.0 * np.sum(np.log(np.diag(L)))
            maha = np.sum(sol ** 2, axis=1)
        else:
            d = np.diag(cov)
            logdet = np.sum(np.log(d))
            maha = np.sum((X - mean) ** 2 / d, axis=1)
        return -0.5 * (F * np.log(2 * np.pi) + logdet + maha)

    def _e_step(self, X):
        n, K = X.shape[0], self.n_components
        logp = np.zeros((n, K))
        for k in range(K):
            logp[:, k] = (np.log(self.weights_[k] + 1e-12)
                          + self._mvn_logpdf(X, self.means_[k], self.covariances_[k]))
        ll = _logsumexp(logp, axis=1)
        resp = np.exp(logp - ll[:, None])
        return resp, float(ll.mean())

    def _m_step(self, X, resp):
        n, F = X.shape
        K = self.n_components
        nk = resp.sum(axis=0) + 1e-10
        self.weights_ = nk / n
        self.means_ = (resp.T @ X) / nk[:, None]
        for k in range(K):
            d = X - self.means_[k]
            if self.covariance_type == "full":
                cov = (resp[:, k][:, None] * d).T @ d / nk[k]
            else:
                cov = (resp[:, k][:, None] * d ** 2).T.sum(axis=1) / nk[k]
                cov = np.diag(cov)
            cov = cov + self.reg * np.eye(F)
            self.covariances_[k] = cov

    def fit(self, X, y=None):
        X = as_2d(X)
        if self.scale:
            self.scaler_ = StandardScaler().fit(X)
            Xs = self.scaler_.transform(X)
        else:
            Xs = X
        n, F = Xs.shape
        K = self.n_components
        rng = np.random.default_rng(self.seed)
        best = None
        for _ in range(self.n_init):
            # k-means++ 式初始化
            idx = rng.choice(n, size=K, replace=False)
            self.means_ = Xs[idx].copy()
            self.weights_ = np.ones(K) / K
            self.covariances_ = np.asarray([np.cov(Xs.T) + self.reg * np.eye(F)
                                            if self.covariance_type == "full"
                                            else np.diag(Xs.var(axis=0) + self.reg)
                                            for _ in range(K)])
            last = -np.inf
            for it in range(1, self.max_iter + 1):
                resp, ll = self._e_step(Xs)
                self._m_step(Xs, resp)
                if abs(ll - last) < self.tol * max(abs(last), 1.0):
                    break
                last = ll
            resp, ll = self._e_step(Xs)
            if best is None or ll > best[0]:
                best = (ll, self.weights_.copy(), self.means_.copy(),
                        np.asarray(self.covariances_).copy(), it)
        (self.lower_bound_, self.weights_, self.means_, self.covariances_, self.n_iter_) = best
        return self

    def predict_proba(self, X):
        X = as_2d(X)
        Xs = self.scaler_.transform(X) if self.scaler_ is not None else X
        resp, _ = self._e_step(Xs)
        return resp

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def score(self, X):
        X = as_2d(X)
        Xs = self.scaler_.transform(X) if self.scaler_ is not None else X
        _, ll = self._e_step(Xs)
        return ll

    def save(self, path):
        d = {"weights_": self.weights_, "means_": self.means_,
             "covariances_": np.asarray(self.covariances_),
             "lower_bound_": np.asarray([self.lower_bound_])}
        if self.scaler_ is not None:
            d["scaler_mean_"] = self.scaler_.mean_
            d["scaler_scale_"] = self.scaler_.scale_
        np.savez_compressed(path, **d)
        return path

    def load(self, path):
        with np.load(path, allow_pickle=True) as z:
            d = {k: z[k] for k in z.keys()}
        self.weights_ = d["weights_"]
        self.means_ = d["means_"]
        self.covariances_ = d["covariances_"]
        self.lower_bound_ = float(d["lower_bound_"][0])
        if "scaler_mean_" in d:
            self.scaler_ = StandardScaler()
            self.scaler_.mean_ = d["scaler_mean_"]
            self.scaler_.scale_ = d["scaler_scale_"]
        return self
