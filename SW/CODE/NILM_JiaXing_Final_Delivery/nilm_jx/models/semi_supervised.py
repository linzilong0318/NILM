# -*- coding: utf-8 -*-
"""半监督学习：self-training / 伪标签 / 标签传播（纯 numpy，无 sklearn 依赖）。

环境无 sklearn，因此本模块自带三个轻量分类器作为半监督的"基学习器"：
    SoftmaxRegression : 多类逻辑回归（L2 正则 + Adam），输出 logits/概率，可解释、算力极低
    KNNClassifier     : 距离加权 k 近邻，输出概率
    NearestCentroid   : 最近质心（软概率用负距离 softmax）

半监督方法
    self_training          : 迭代把高置信无标签样本加入训练集
    pseudo_label           : 单轮伪标签（置信度门限）
    label_propagation      : kNN 图上标签传播（迭代 F ← αSF + (1-α)Y，transductive）
    lp_pseudo_labels       : 传播结果转伪标签 → 再训练归纳式分类器

评估
    label_efficiency_experiment : 不同标签比例 × 不同方法 的精度曲线

约定
----
* 所有方法都接受"池化"输入：X_pool 含已标注 + 未标注样本，labeled_ratio 决定标注预算。
* 标准化统计量用整池（含未标注）估计 —— 半监督设定下无标签数据本来就可用，
  这也符合实际部署（先采集再标少量）。
* 随机性由 seed 控制。
"""
from __future__ import annotations

import time

import numpy as np


# ============================================================ 基学习器

class SoftmaxRegression:
    """多类逻辑回归（softmax + L2），Adam 全批梯度下降。"""

    def __init__(self, l2=1e-3, lr=0.05, iters=300, seed=0, verbose=False):
        self.l2 = float(l2)
        self.lr = float(lr)
        self.iters = int(iters)
        self.seed = int(seed)
        self.verbose = verbose
        self.W = None
        self.b = None
        self.classes_ = None

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = np.array(sorted(set(y.tolist())), dtype=object)
        n, d = X.shape
        C = self.classes_.size
        idx = {c: i for i, c in enumerate(self.classes_)}
        Y = np.zeros((n, C))
        for i, v in enumerate(y):
            Y[i, idx[v]] = 1.0
        rng = np.random.default_rng(self.seed)
        self.W = rng.normal(0.0, 1e-3, size=(d, C))
        self.b = np.zeros(C)
        mW = np.zeros_like(self.W)
        vW = np.zeros_like(self.W)
        mb = np.zeros_like(self.b)
        vb = np.zeros_like(self.b)
        b1, b2, eps = 0.9, 0.999, 1e-8
        sw = None if sample_weight is None else np.asarray(sample_weight, float)
        sw = np.ones(n) if sw is None else sw
        sw_sum = sw.sum() + 1e-12
        for t in range(1, self.iters + 1):
            Z = X @ self.W + self.b
            Z = Z - Z.max(axis=1, keepdims=True)
            E = np.exp(Z)
            P = E / (E.sum(axis=1, keepdims=True) + 1e-12)
            G = (P - Y) * sw[:, None] / sw_sum
            gW = X.T @ G + self.l2 * self.W
            gb = G.sum(axis=0)
            mW = b1 * mW + (1 - b1) * gW
            vW = b2 * vW + (1 - b2) * gW ** 2
            mb = b1 * mb + (1 - b1) * gb
            vb = b2 * vb + (1 - b2) * gb ** 2
            mh = mW / (1 - b1 ** t)
            vh = vW / (1 - b2 ** t)
            self.W -= self.lr * mh / (np.sqrt(vh) + eps)
            mh_b = mb / (1 - b1 ** t)
            vh_b = vb / (1 - b2 ** t)
            self.b -= self.lr * mh_b / (np.sqrt(vh_b) + eps)
            if self.verbose and t % 100 == 0:
                print(f"    smx iter {t} loss {-np.mean(np.log(P[np.arange(n), Y.argmax(1)] + 1e-12)):.4f}")
        return self

    def predict_logits(self, X):
        X = np.asarray(X, dtype=np.float64)
        return X @ self.W + self.b

    def predict_proba(self, X):
        Z = self.predict_logits(X)
        Z = Z - Z.max(axis=1, keepdims=True)
        E = np.exp(Z)
        return E / (E.sum(axis=1, keepdims=True) + 1e-12)

    def predict(self, X):
        p = self.predict_proba(X)
        return self.classes_[np.argmax(p, axis=1)]

    @property
    def n_params(self):
        return int(self.W.size + self.b.size) if self.W is not None else 0


class KNNClassifier:
    """距离加权 k 近邻。"""

    def __init__(self, k=7, metric="euclidean", eps=1e-6, predict_k=None):
        self.k = int(k)
        self.eps = float(eps)
        self.predict_k = predict_k
        self.X = None
        self.y = None
        self.classes_ = None

    def fit(self, X, y):
        self.X = np.asarray(X, dtype=np.float64)
        self.y = np.asarray(y)
        self.classes_ = np.array(sorted(set(self.y.tolist())), dtype=object)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        idx = {c: i for i, c in enumerate(self.classes_)}
        k = int(min(self.k, self.X.shape[0]))
        P = np.zeros((X.shape[0], self.classes_.size))
        for i0 in range(0, X.shape[0], 512):
            xb = X[i0:i0 + 512]
            d2 = ((xb[:, None, :] - self.X[None, :, :]) ** 2).sum(axis=2)
            nb = np.argpartition(d2, k - 1, axis=1)[:, :k]
            for r in range(xb.shape[0]):
                j = nb[r]
                w = 1.0 / (np.sqrt(d2[r, j]) + self.eps)
                for jj, ww in zip(j, w):
                    P[i0 + r, idx[self.y[jj]]] += ww
        P /= (P.sum(axis=1, keepdims=True) + 1e-12)
        return P

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    @property
    def n_params(self):
        return int(self.X.size) if self.X is not None else 0


class NearestCentroid:
    """最近质心分类器（负距离 softmax 概率）。"""

    def __init__(self, temp=1.0):
        self.temp = float(temp)
        self.centers = None
        self.classes_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = np.array(sorted(set(y.tolist())), dtype=object)
        self.centers = np.stack([X[y == c].mean(axis=0) for c in self.classes_])
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        d = np.sqrt(((X[:, None, :] - self.centers[None, :, :]) ** 2).sum(axis=2))
        Z = -d / max(self.temp, 1e-9)
        Z -= Z.max(axis=1, keepdims=True)
        E = np.exp(Z)
        return E / (E.sum(axis=1, keepdims=True) + 1e-12)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    @property
    def n_params(self):
        return int(self.centers.size) if self.centers is not None else 0


_CLF_REGISTRY = {
    "softmax": lambda **kw: SoftmaxRegression(**kw),
    "knn": lambda **kw: KNNClassifier(**kw),
    "centroid": lambda **kw: NearestCentroid(**kw),
}


def make_classifier(name="softmax", **kw):
    if name not in _CLF_REGISTRY:
        raise ValueError(f"未知分类器 {name}，可选 {list(_CLF_REGISTRY)}")
    return _CLF_REGISTRY[name](**kw)


# ============================================================ 评价小工具

def accuracy(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float((y_true == y_pred).mean()) if y_true.size else 0.0


def macro_f1(y_true, y_pred):
    """宏平均 F1（只统计真实/预测出现过的类）。"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labs = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    f1s = []
    for c in labs:
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def confidence(clf, X, mode="msp"):
    """分类器置信度。mode: msp(最大概率) / margin(最大-次大) / entropy(负熵)。"""
    P = clf.predict_proba(X)
    P = np.clip(P, 1e-12, 1.0)
    if mode == "msp":
        return P.max(axis=1)
    if mode == "margin":
        Ps = np.sort(P, axis=1)
        if Ps.shape[1] < 2:
            return np.ones(P.shape[0])
        return Ps[:, -1] - Ps[:, -2]
    if mode == "entropy":
        return -(-(P * np.log(P)).sum(axis=1))   # = -H，越大越自信
    raise ValueError(mode)


# ============================================================ 伪标签

def pseudo_label(clf, X_unlab, conf_thr=0.9, conf_mode="msp", max_add=None, seed=0):
    """单轮伪标签：返回 (idx_selected, pseudo_y, conf)。

    置信度低于门限的样本丢弃；超过 max_add 时按置信度从高到低截断。
    """
    X_unlab = np.asarray(X_unlab, dtype=np.float64)
    if X_unlab.shape[0] == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=object), np.zeros(0)
    conf = confidence(clf, X_unlab, mode=conf_mode)
    pred = clf.predict(X_unlab)
    sel = np.where(conf >= conf_thr)[0]
    if max_add is not None and sel.size > max_add:
        sel = sel[np.argsort(-conf[sel])[:int(max_add)]]
    return sel, pred[sel], conf[sel]


def self_training(X_lab, y_lab, X_unlab, clf_factory=None, conf_thr=0.9, conf_mode="msp",
                  rounds=6, max_add_ratio=0.5, seed=0, verbose=False):
    """迭代 self-training。

    clf_factory: 无参可调用对象，每次返回新的未训练分类器
    返回 dict(clf, history[list], n_added)
    """
    if clf_factory is None:
        clf_factory = lambda: SoftmaxRegression(seed=seed)  # noqa: E731
    X_lab = np.asarray(X_lab, dtype=np.float64)
    X_unlab = np.asarray(X_unlab, dtype=np.float64)
    y_lab = np.asarray(y_lab)
    n_un = X_unlab.shape[0]
    hist = []
    cur_X, cur_y = X_lab.copy(), y_lab.copy()
    for r in range(int(rounds)):
        if X_unlab.shape[0] == 0:
            break
        clf = clf_factory()
        clf.fit(cur_X, cur_y)
        max_add = max(1, int(max_add_ratio * n_un)) if n_un else None
        sel, py, pc = pseudo_label(clf, X_unlab, conf_thr=conf_thr, conf_mode=conf_mode,
                                   max_add=max_add, seed=seed)
        hist.append({"round": r + 1, "n_labeled": int(cur_X.shape[0]),
                     "n_pseudo": int(sel.size), "mean_conf": float(pc.mean()) if pc.size else 0.0})
        if sel.size == 0:
            break
        cur_X = np.vstack([cur_X, X_unlab[sel]])
        cur_y = np.concatenate([cur_y, py])
        X_unlab = np.delete(X_unlab, sel, axis=0)
        n_un = X_unlab.shape[0]
    clf = clf_factory()
    clf.fit(cur_X, cur_y)
    return {"clf": clf, "history": hist, "n_added": int(cur_X.shape[0] - X_lab.shape[0])}


# ============================================================ 标签传播

def knn_affinity(X, n_neighbors=8, sigma_scale=1.0, self_loop=False):
    """kNN 高斯核相似度矩阵（对称化 + 行归一化）。

    返回 S（行随机，n×n，稀疏度 ~ k/n）与稀疏结构 (rows, cols, vals)。
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    k = int(min(max(2, n_neighbors), n - 1))
    # 分块算精确 kNN 距离
    rows, cols, vals = [], [], []
    chunk = 512
    for i0 in range(0, n, chunk):
        xb = X[i0:i0 + chunk]
        d2 = ((xb[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)
        idx = np.argpartition(d2, k, axis=1)[:, :k + 1]
        for r in range(xb.shape[0]):
            gi = i0 + r
            cand = idx[r]
            dd = d2[r, cand]
            order = np.argsort(dd)
            cand, dd = cand[order][:k], dd[order][:k]
            rows.extend([gi] * cand.size)
            cols.extend(cand.tolist())
            vals.extend(np.sqrt(np.maximum(dd, 0.0)).tolist())
    rows = np.asarray(rows, np.int64)
    cols = np.asarray(cols, np.int64)
    dist = np.asarray(vals, np.float64)
    # 自适应带宽：sigma = median kNN 距离
    sigma = np.median(dist) * sigma_scale + 1e-9
    w = np.exp(-(dist ** 2) / (2 * sigma ** 2))
    W = np.zeros((n, n))
    np.add.at(W, (rows, cols), w)
    W = np.maximum(W, W.T)
    if self_loop:
        np.fill_diagonal(W, 1.0)
    d = W.sum(axis=1)
    d = np.where(d < 1e-12, 1.0, d)
    S = W / d[:, None]
    return S


def label_propagation(X, labeled_idx, y_lab, n_neighbors=8, alpha=0.9, n_iter=40,
                      sigma_scale=1.0, return_S=False):
    """图上标签传播（迭代式，闭式解的良好近似，内存 O(n^2) 但 n 小）。

    返回 F (n, C) 类别得分矩阵（行归一化概率）。
    """
    X = np.asarray(X, dtype=np.float64)
    y_lab = np.asarray(y_lab)
    classes = np.array(sorted(set(y_lab.tolist())), dtype=object)
    n, C = X.shape[0], classes.size
    S = knn_affinity(X, n_neighbors=n_neighbors, sigma_scale=sigma_scale)
    Y = np.zeros((n, C))
    idx = {c: i for i, c in enumerate(classes)}
    for li, yv in zip(labeled_idx, y_lab):
        Y[int(li), idx[yv]] = 1.0
    F = Y.copy()
    for _ in range(int(n_iter)):
        F = alpha * (S @ F) + (1 - alpha) * Y
    F = np.clip(F, 0.0, None)
    s = F.sum(axis=1, keepdims=True)
    F = F / np.where(s > 0, s, 1.0)
    if return_S:
        return F, classes, S
    return F, classes


def lp_pseudo_labels(F, classes, labeled_idx, conf_thr=0.6):
    """把传播得分转成伪标签（排除已标注下标）。返回 (unlab_idx, pseudo_y, conf)。"""
    n = F.shape[0]
    mask = np.ones(n, dtype=bool)
    mask[np.asarray(labeled_idx, dtype=np.int64)] = False
    idx = np.where(mask)[0]
    conf = F[idx].max(axis=1)
    py = classes[np.argmax(F[idx], axis=1)]
    sel = idx[conf >= conf_thr]
    conf_sel = conf[conf >= conf_thr]
    return sel, py[np.where(conf >= conf_thr)[0]], conf_sel


# ============================================================ 标签效率实验

def stratified_split(y, test_ratio=0.4, seed=0):
    """按类分层的样本级划分，返回 (train_idx, test_idx)。"""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for c in sorted(set(y.tolist())):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_te = int(round(idx.size * test_ratio))
        n_te = min(max(n_te, 1), idx.size - 1) if idx.size > 1 else 0
        te.extend(idx[:n_te].tolist())
        tr.extend(idx[n_te:].tolist())
    return np.array(sorted(tr), dtype=np.int64), np.array(sorted(te), dtype=np.int64)


def budget_labels(y_pool, ratio, min_per_class=1, seed=0):
    """按类均匀抽标签预算：每类 ceil(ratio*n_c)（至少 min_per_class）。返回 labeled 下标。"""
    y_pool = np.asarray(y_pool)
    rng = np.random.default_rng(seed)
    out = []
    for c in sorted(set(y_pool.tolist())):
        idx = np.where(y_pool == c)[0]
        n_l = int(np.ceil(ratio * idx.size))
        n_l = max(min(n_l, idx.size), min(min_per_class, idx.size))
        pick = rng.choice(idx, size=n_l, replace=False)
        out.extend(pick.tolist())
    return np.array(sorted(out), dtype=np.int64)


def group_holdout_split(y, groups, test_ratio=0.3, seed=0):
    """按【片段组】留出测试集（防同片段泄漏）。

    多组类：按组抽 30% 组做测试（保证训练侧至少留 1 组）；
    单组类（本数据 21 类里 10 类只有 1 个片段）：无法做到无泄漏，
    退化为该类样本级划分，并在返回的 stats 里如实统计"测试集中有多少样本的组出现在训练集"。
    """
    y = np.asarray(y)
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for c in sorted(set(y.tolist())):
        idx = np.where(y == c)[0]
        gset = sorted(set(groups[idx].tolist()))
        if len(gset) >= 2:
            gset = list(rng.permutation(gset))
            n_te = min(max(1, int(round(len(gset) * test_ratio))), len(gset) - 1)
            te_g = set(gset[:n_te])
            in_te = np.array([g in te_g for g in groups[idx].tolist()])
            te.extend(idx[in_te].tolist())
            tr.extend(idx[~in_te].tolist())
        else:
            ii = idx.copy()
            rng.shuffle(ii)
            n_te = min(max(1, int(round(ii.size * test_ratio))), ii.size - 1)
            te.extend(ii[:n_te].tolist())
            tr.extend(ii[n_te:].tolist())
    tr = np.array(sorted(tr), dtype=np.int64)
    te = np.array(sorted(te), dtype=np.int64)
    overlap = len(set(groups[te].tolist()) & set(groups[tr].tolist()))
    n_leak = int(np.sum([g in set(groups[tr].tolist()) for g in groups[te].tolist()]))
    stats = {"leaked_test_samples": n_leak, "n_test": int(te.size),
             "leak_ratio": float(n_leak / max(te.size, 1)),
             "overlap_groups": overlap, "n_groups_train": len(set(groups[tr].tolist())),
             "n_groups_test": len(set(groups[te].tolist()))}
    return tr, te, stats


def label_efficiency_experiment(X, y, ratios=(0.05, 0.1, 0.2, 0.3, 0.5, 1.0),
                                methods=("supervised", "self_training", "pseudo_label",
                                         "lp_transductive", "lp_then_softmax"),
                                clf_name="softmax", test_ratio=0.4, seeds=(0, 1),
                                conf_thr=0.9, labels=None, verbose=True,
                                groups=None, split_fn=None):
    """不同标签比例下的半监督精度曲线。

    返回 dict(rows=[{ratio, method, acc, macro_f1, n_labeled, n_pseudo, seed, time_s}],
              meta=...)
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    rows = []
    split_meta = {}
    for seed in seeds:
        if split_fn is not None:
            tr_idx, te_idx, smeta = split_fn(y, seed)
            split_meta[f"seed{seed}"] = smeta
        elif groups is not None:
            tr_idx, te_idx, smeta = group_holdout_split(y, groups, test_ratio=test_ratio,
                                                       seed=seed)
            split_meta[f"seed{seed}"] = smeta
        else:
            tr_idx, te_idx = stratified_split(y, test_ratio=test_ratio, seed=seed)
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te, y_te = X[te_idx], y[te_idx]
        # 整池标准化（无标签数据可用）
        mu, sd = X_tr.mean(axis=0), X_tr.std(axis=0)
        sd = np.where(sd < 1e-9, 1.0, sd)
        Xtr_s = (X_tr - mu) / sd
        Xte_s = (X_te - mu) / sd
        for ratio in ratios:
            lab = budget_labels(y_tr, ratio, seed=seed)
            unl = np.setdiff1d(np.arange(X_tr.shape[0]), lab)
            X_lab, y_lab = Xtr_s[lab], y_tr[lab]
            X_unl = Xtr_s[unl]
            cls = sorted(set(y_tr.tolist()))
            for method in methods:
                t0 = time.perf_counter()
                extra = {}
                if method == "supervised":
                    clf = make_classifier(clf_name, seed=seed)
                    clf.fit(X_lab, y_lab)
                elif method == "self_training":
                    r = self_training(X_lab, y_lab, X_unl,
                                      clf_factory=lambda: make_classifier(clf_name, seed=seed),
                                      conf_thr=conf_thr, rounds=5, seed=seed)
                    clf = r["clf"]
                    extra["n_pseudo"] = r["n_added"]
                elif method == "pseudo_label":
                    base = make_classifier(clf_name, seed=seed)
                    base.fit(X_lab, y_lab)
                    sel, py, pc = pseudo_label(base, X_unl, conf_thr=conf_thr)
                    clf = make_classifier(clf_name, seed=seed)
                    if sel.size:
                        clf.fit(np.vstack([X_lab, X_unl[sel]]), np.concatenate([y_lab, py]))
                    else:
                        clf.fit(X_lab, y_lab)
                    extra["n_pseudo"] = int(sel.size)
                elif method == "lp_transductive":
                    if unl.size == 0:
                        rows.append({"ratio": float(ratio), "method": method,
                                     "acc": float("nan"), "macro_f1": float("nan"),
                                     "n_labeled": int(lab.size), "n_pseudo": 0,
                                     "eval_on": "unlabeled_pool", "seed": seed,
                                     "time_s": 0.0, "skipped": "no_unlabeled_samples"})
                        continue
                    # 直接用传播结果给 pool 中"未标注部分"打标签，只评估未标注部分
                    F, classes = label_propagation(Xtr_s, lab, y_lab, n_neighbors=8, alpha=0.9)
                    pred_unl = classes[np.argmax(F[unl], axis=1)]
                    acc_unl = accuracy(y_tr[unl], pred_unl)
                    f1_unl = macro_f1(y_tr[unl], pred_unl)
                    rows.append({"ratio": float(ratio), "method": method,
                                 "acc": float(acc_unl), "macro_f1": float(f1_unl),
                                 "n_labeled": int(lab.size), "n_pseudo": int(unl.size),
                                 "eval_on": "unlabeled_pool", "seed": seed,
                                 "time_s": time.perf_counter() - t0})
                    if verbose:
                        print(f"    ratio={ratio:<5} {method:<16} acc_pool={acc_unl:.3f} "
                              f"f1={f1_unl:.3f}")
                    continue
                elif method == "lp_then_softmax":
                    F, classes = label_propagation(Xtr_s, lab, y_lab, n_neighbors=8, alpha=0.9)
                    sel, py, pc = lp_pseudo_labels(F, classes, lab, conf_thr=0.6)
                    clf = make_classifier(clf_name, seed=seed)
                    if sel.size:
                        clf.fit(np.vstack([X_lab, Xtr_s[sel]]),
                                np.concatenate([y_lab, py]))
                    else:
                        clf.fit(X_lab, y_lab)
                    extra["n_pseudo"] = int(sel.size)
                elif method == "all_labels":
                    clf = make_classifier(clf_name, seed=seed)
                    clf.fit(Xtr_s, y_tr)
                else:
                    raise ValueError(method)
                pred = clf.predict(Xte_s)
                acc = accuracy(y_te, pred)
                f1 = macro_f1(y_te, pred)
                rows.append({"ratio": float(ratio), "method": method,
                             "acc": float(acc), "macro_f1": float(f1),
                             "n_labeled": int(lab.size), "eval_on": "heldout_test",
                             "seed": seed, "time_s": time.perf_counter() - t0, **extra})
                if verbose:
                    print(f"    ratio={ratio:<5} {method:<16} acc={acc:.3f} f1={f1:.3f} "
                          f"n_lab={lab.size}")
    return {"rows": rows,
            "meta": {"test_ratio": test_ratio, "seeds": list(seeds), "clf": clf_name,
                     "conf_thr": conf_thr, "ratios": list(ratios),
                     "methods": list(methods), "n_samples": int(X.shape[0]),
                     "split_protocol": ("split_fn" if split_fn is not None else
                                        ("group_holdout" if groups is not None
                                         else "sample_stratified")),
                     "split_meta": split_meta,
                     "classes": labels if labels is not None else sorted(set(y.tolist()))}}
