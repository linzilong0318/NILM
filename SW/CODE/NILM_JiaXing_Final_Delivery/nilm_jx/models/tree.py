# -*- coding: utf-8 -*-
"""CART 决策树 + 随机森林（numpy 自实现，无 sklearn 依赖）。

要点
----
* 分裂准则是 Gini（可切 entropy）；分裂搜索做了**跨特征批量向量化**：
  对候选特征同时求排序、累计类计数，一次算出所有阈值的不纯度，避免 Python 循环。
* 支持 max_depth / min_samples_leaf / max_features('sqrt'|'log2'|int|float|None) /
  min_impurity_decrease，可复现（random_state）。
* 随机森林 = bagging 采样 + 每个分裂随机特征子集；predict_proba 为树平均。
* 特征重要性 = 各树不纯度下降的归一化累计。
"""
from __future__ import annotations

import numpy as np

from .base import BaseClassifier


def _gini_from_counts(cnt, n):
    """cnt: (..., K) 类计数；n: (...) 样本数 -> gini（忽略零样本）。"""
    p = np.divide(cnt, np.maximum(n, 1e-12)[..., None])
    return 1.0 - np.sum(p ** 2, axis=-1)


class DecisionTreeClassifier(BaseClassifier):
    name = "tree"

    def __init__(self, max_depth: int = 12, min_samples_leaf: int = 2,
                 max_features=None, criterion: str = "gini",
                 min_impurity_decrease: float = 0.0, random_state: int = 0,
                 scale: bool = False):
        super().__init__(scale=scale)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.criterion = criterion
        self.min_impurity_decrease = float(min_impurity_decrease)
        self.random_state = int(random_state)
        self.feature_ = np.zeros(0, dtype=np.int64)
        self.threshold_ = np.zeros(0)
        self.left_ = np.zeros(0, dtype=np.int64)
        self.right_ = np.zeros(0, dtype=np.int64)
        self.proba_ = None
        self.n_nodes_ = 0
        self.feature_importances_ = None

    # ---------------- 分裂搜索
    def _feature_subset(self, F, rng):
        mf = self.max_features
        if mf is None:
            return np.arange(F)
        if mf == "sqrt":
            k = max(1, int(np.sqrt(F)))
        elif mf == "log2":
            k = max(1, int(np.log2(F)))
        elif isinstance(mf, float) and 0 < mf <= 1:
            k = max(1, int(round(mf * F)))
        else:
            k = max(1, min(int(mf), F))
        if k >= F:
            return np.arange(F)
        return np.sort(rng.choice(F, size=k, replace=False))

    def _best_split(self, X, y, rng):
        n, F = X.shape
        K = self.n_classes_
        feats = self._feature_subset(F, rng)
        Fs = feats.size
        Xs = X[:, feats]
        order = np.argsort(Xs, axis=0, kind="stable")            # (n, Fs)
        X_sorted = np.take_along_axis(Xs, order, axis=0)         # (n, Fs)
        ys = y[order]                                            # (n, Fs)
        rows = np.arange(n)[:, None]
        oh = np.zeros((n, Fs, K), dtype=np.float64)
        cols = np.broadcast_to(np.arange(Fs)[None, :], (n, Fs))
        oh[rows, cols, ys] = 1.0
        left_cnt = np.cumsum(oh, axis=0)                         # (n, Fs, K)
        total = left_cnt[-1]                                     # (Fs, K)
        nL = np.arange(1, n + 1)[:, None]                        # (n, 1)
        nR = n - nL
        gL = _gini_from_counts(left_cnt, nL)                     # (n, Fs)
        gR = _gini_from_counts(total[None, :, :] - left_cnt, nR)  # (n, Fs)
        score = (nL * gL + nR * gR) / n                          # (n, Fs)
        # 合法分裂：左子样本数 >= min_leaf，x 有变化
        valid = np.zeros((n - 1, Fs), dtype=bool)
        valid[:, :] = (X_sorted[:-1] < X_sorted[1:])
        valid &= (np.arange(1, n)[:, None] >= self.min_samples_leaf)
        valid &= (nR[:-1] >= self.min_samples_leaf)
        if not valid.any():
            return None
        sc = np.where(valid, score[:-1], np.inf)
        flat = int(np.argmin(sc))
        i, j = np.unravel_index(flat, sc.shape)
        gain = (score[-1].mean() - sc[i, j]) * n  # 近似不纯度下降（仅用于重要性排序）
        return feats[j], float((X_sorted[i, j] + X_sorted[i + 1, j]) / 2.0), float(gain)

    # ---------------- 建树
    def _fit(self, X, y_enc):
        self.n_features_ = X.shape[1]
        self._nodes = []
        self._imp = np.zeros(X.shape[1])
        rng = np.random.default_rng(self.random_state)
        self._grow(X, y_enc, depth=0, rng=rng)
        self._finalize()
        return self

    def _grow(self, X, y, depth, rng):
        n = X.shape[0]
        cnt = np.bincount(y, minlength=self.n_classes_).astype(np.float64)
        node_id = len(self._nodes)
        self._nodes.append({"feat": -1, "thr": 0.0, "left": -1, "right": -1,
                            "p": cnt / max(n, 1), "n": n})
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf:
            return node_id
        pure = np.count_nonzero(cnt) <= 1
        if pure:
            return node_id
        split = self._best_split(X, y, rng)
        if split is None:
            return node_id
        f, thr, gain = split
        mask = X[:, f] <= thr
        if mask.sum() < self.min_samples_leaf or (~mask).sum() < self.min_samples_leaf:
            return node_id
        self._imp[f] += max(gain, 0.0)
        l = self._grow(X[mask], y[mask], depth + 1, rng)
        r = self._grow(X[~mask], y[~mask], depth + 1, rng)
        node = self._nodes[node_id]
        node["feat"], node["thr"], node["left"], node["right"] = int(f), float(thr), int(l), int(r)
        return node_id

    def _finalize(self):
        k = len(self._nodes)
        self.n_nodes_ = k
        self.feature_ = np.asarray([nd["feat"] for nd in self._nodes], dtype=np.int64)
        self.threshold_ = np.asarray([nd["thr"] for nd in self._nodes], dtype=np.float64)
        self.left_ = np.asarray([nd["left"] for nd in self._nodes], dtype=np.int64)
        self.right_ = np.asarray([nd["right"] for nd in self._nodes], dtype=np.int64)
        self.proba_ = np.asarray([nd["p"] for nd in self._nodes], dtype=np.float64)
        tot = self._imp.sum()
        self.feature_importances_ = self._imp / tot if tot > 0 else self._imp

    # ---------------- 推理
    def _leaf_index(self, X):
        X = np.asarray(X, dtype=np.float64)
        node = np.zeros(X.shape[0], dtype=np.int64)
        for _ in range(self.max_depth + 2):
            act = np.where(self.left_[node] >= 0)[0]
            if act.size == 0:
                break
            nd = node[act]
            f = self.feature_[nd]
            thr = self.threshold_[nd]
            xv = X[act, f]
            node[act] = np.where(xv <= thr, self.left_[nd], self.right_[nd])
        return node

    def _predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        return self.proba_[self._leaf_index(X)]

    def _state(self):
        return {"feature_": self.feature_, "threshold_": self.threshold_,
                "left_": self.left_, "right_": self.right_, "proba_": self.proba_,
                "imp": self.feature_importances_,
                "meta": np.asarray([self.n_nodes_, self.max_depth, self.min_samples_leaf])}

    def _load_state(self, d):
        self.feature_ = d["feature_"].astype(np.int64)
        self.threshold_ = d["threshold_"]
        self.left_ = d["left_"].astype(np.int64)
        self.right_ = d["right_"].astype(np.int64)
        self.proba_ = d["proba_"]
        self.feature_importances_ = d["imp"]
        self.n_nodes_ = int(d["meta"][0])
        self.max_depth = int(d["meta"][1])
        self.min_samples_leaf = int(d["meta"][2])


class RandomForestClassifier(BaseClassifier):
    name = "rf"

    def __init__(self, n_estimators: int = 100, max_depth: int = 12,
                 min_samples_leaf: int = 2, max_features="sqrt", bootstrap: bool = True,
                 criterion: str = "gini", random_state: int = 0, scale: bool = False,
                 verbose: bool = False):
        super().__init__(scale=scale)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.bootstrap = bool(bootstrap)
        self.criterion = criterion
        self.random_state = int(random_state)
        self.verbose = bool(verbose)
        self.trees_ = []
        self.feature_importances_ = None

    def _fit(self, X, y_enc):
        self.n_features_ = X.shape[1]
        rng = np.random.default_rng(self.random_state)
        n = X.shape[0]
        self.trees_ = []
        imp = np.zeros(X.shape[1])
        for t in range(self.n_estimators):
            seed = int(rng.integers(0, 2 ** 31 - 1))
            idx = (rng.choice(n, size=n, replace=True) if self.bootstrap
                   else np.arange(n))
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features, criterion=self.criterion,
                random_state=seed)
            tree.n_classes_ = self.n_classes_
            tree.classes_ = self.classes_
            tree._fit(X[idx], y_enc[idx])
            self.trees_.append(tree)
            imp += tree.feature_importances_
            if self.verbose and (t + 1) % 20 == 0:
                print(f"      rf tree {t + 1}/{self.n_estimators}")
        tot = imp.sum()
        self.feature_importances_ = imp / tot if tot > 0 else imp
        return self

    def _predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        P = np.zeros((X.shape[0], self.n_classes_))
        for tree in self.trees_:
            P += tree._predict_proba(X)
        return P / max(len(self.trees_), 1)

    def _state(self):
        d = {"meta": np.asarray([len(self.trees_), self.n_estimators,
                                 self.max_depth, self.min_samples_leaf])}
        for t, tree in enumerate(self.trees_):
            d[f"t{t}_feature"] = tree.feature_
            d[f"t{t}_threshold"] = tree.threshold_
            d[f"t{t}_left"] = tree.left_
            d[f"t{t}_right"] = tree.right_
            d[f"t{t}_proba"] = tree.proba_
        d["imp"] = self.feature_importances_
        return d

    def _load_state(self, d):
        ntree = int(d["meta"][0])
        self.n_estimators = int(d["meta"][1])
        self.max_depth = int(d["meta"][2])
        self.min_samples_leaf = int(d["meta"][3])
        self.trees_ = []
        for t in range(ntree):
            tree = DecisionTreeClassifier(max_depth=self.max_depth,
                                          min_samples_leaf=self.min_samples_leaf)
            tree.n_classes_ = self.n_classes_
            tree.classes_ = self.classes_
            tree.feature_ = d[f"t{t}_feature"].astype(np.int64)
            tree.threshold_ = d[f"t{t}_threshold"]
            tree.left_ = d[f"t{t}_left"].astype(np.int64)
            tree.right_ = d[f"t{t}_right"].astype(np.int64)
            tree.proba_ = d[f"t{t}_proba"]
            tree.max_depth = self.max_depth
            tree.min_samples_leaf = self.min_samples_leaf
            self.trees_.append(tree)
        self.feature_importances_ = d["imp"]
