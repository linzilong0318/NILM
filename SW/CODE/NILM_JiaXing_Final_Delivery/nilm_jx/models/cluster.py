# -*- coding: utf-8 -*-
"""无监督聚类与聚类质量评价（纯 numpy，无 sklearn/scipy 依赖）。

提供
----
预处理
    standardize(X)             : z-score 标准化（返回 mean/std 便于推理期复用）
    pca(X, k)                  : 主成分分析（幂迭代/协方差特征分解），用于降维可视化
聚类
    kmeans(X, k, ...)          : k-means++ 初始化 + Lloyd 迭代，多次重启取最优 inertia
    gmm(X, k, ...)             : 高斯混合模型（full/diag 协方差），EM + 正则化，多重启
    agglomerative(X, k, ...)   : 层次聚类（ward / average / complete / single，Lance-Williams）
聚类质量
    silhouette / davies_bouldin / calinski_harabasz   : 内部指标（选 k 用，不需要标签）
    ari / nmi / purity                                : 外部指标（有标签时评估，不需要标签也能算？需要标签）
    cluster_class_table(...)                          : 簇-类列联表 + 每簇主类与纯度
    scan_k(X, ks, ...)                                : 对 k 网格跑三种聚类 + 全部指标

设计约定
--------
* 所有聚类函数只接受二维 float64 数组 X (n, d)，返回 labels 为 int 数组。
* 随机性全部通过 seed 控制，结果可复现。
* 距离统一用欧氏距离；层次聚类在 n 较大时内存 O(n^2)，本模块自带 n 上限保护
  （> max_n 时按 seed 抽取子集拟合，再对全体做最近质心归属）。
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-12


# ============================================================ 预处理

def standardize(X, mean=None, std=None, eps=1e-9):
    """z-score 标准化。给定 mean/std 时按训练期统计量变换（推理期一致）。

    返回 (Xs, mean, std)。
    """
    X = np.asarray(X, dtype=np.float64)
    if mean is None:
        mean = X.mean(axis=0)
    if std is None:
        std = X.std(axis=0)
        std = np.where(std < eps, 1.0, std)
    return (X - mean) / std, mean, std


def pca(X, n_comp=2):
    """PCA：协方差特征分解，返回 (scores, components(k,d), evr(k,))。

    evr 按【总方差】归一（即累计解释方差有意义，不会恒为 1）。
    """
    X = np.asarray(X, dtype=np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    n, d = Xc.shape
    if n <= d:
        G = Xc @ Xc.T / max(n - 1, 1)
        w_all, V = np.linalg.eigh(G)
        idx = np.argsort(w_all)[::-1]
        w_all = np.maximum(w_all[idx], 0.0)
        V = V[:, idx][:, :n_comp]
        w = w_all[:n_comp]
        comps = (V.T @ Xc) / np.sqrt(np.maximum(w, _EPS))[:, None]
        scores = Xc @ comps.T
    else:
        C = Xc.T @ Xc / max(n - 1, 1)
        w_all, V = np.linalg.eigh(C)
        idx = np.argsort(w_all)[::-1]
        w_all = np.maximum(w_all[idx], 0.0)
        w = w_all[:n_comp]
        comps = V[:, idx][:, :n_comp].T
        scores = Xc @ comps.T
    tot = float(w_all.sum())
    evr = w / tot if tot > 0 else w
    return scores, comps, np.asarray(evr, dtype=np.float64)



# ============================================================ 距离

def pairwise_sqdist(X, Y=None):
    """(n,d) 与 (m,d) 的欧氏距离平方矩阵。"""
    X = np.asarray(X, dtype=np.float64)
    if Y is None:
        Y = X
    else:
        Y = np.asarray(Y, dtype=np.float64)
    x2 = (X * X).sum(axis=1)[:, None]
    y2 = (Y * Y).sum(axis=1)[None, :]
    d2 = x2 + y2 - 2.0 * (X @ Y.T)
    np.maximum(d2, 0.0, out=d2)
    return d2


def _assign_nearest(X, centers, return_dist=False):
    d2 = pairwise_sqdist(X, centers)
    lab = np.argmin(d2, axis=1)
    if return_dist:
        return lab, np.sqrt(d2[np.arange(d2.shape[0]), lab])
    return lab


# ============================================================ KMeans

def _kmeanspp(X, k, rng):
    """k-means++ 初始中心。"""
    n = X.shape[0]
    centers = np.empty((k, X.shape[1]), dtype=np.float64)
    centers[0] = X[rng.integers(n)]
    d2 = pairwise_sqdist(X, centers[:1])[:, 0]
    for j in range(1, k):
        p = d2 / max(d2.sum(), _EPS)
        idx = int(rng.choice(n, p=p)) if d2.sum() > 0 else int(rng.integers(n))
        centers[j] = X[idx]
        d2 = np.minimum(d2, pairwise_sqdist(X, centers[j:j + 1])[:, 0])
    return centers


def kmeans(X, k, n_init=10, max_iter=300, tol=1e-7, seed=0, init="kmeans++"):
    """k-means。返回 dict(labels, centers, inertia, n_iter, seed)。

    labels : (n,) int
    inertia: 簇内平方和（越小越好）
    """
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    k = int(min(max(int(k), 1), n))
    rng = np.random.default_rng(seed)
    best = None
    for it in range(int(n_init)):
        if init == "random":
            centers = X[rng.choice(n, k, replace=False)]
        else:
            centers = _kmeanspp(X, k, rng)
        labels = np.zeros(n, dtype=np.int64)
        inertia = np.inf
        n_iter = 0
        for n_iter in range(1, int(max_iter) + 1):
            d2 = pairwise_sqdist(X, centers)
            new_labels = np.argmin(d2, axis=1).astype(np.int64)
            prev_inertia = inertia
            inertia = float(d2[np.arange(n), new_labels].sum())
            if np.array_equal(new_labels, labels):
                labels = new_labels
                break
            labels = new_labels
            # 更新中心（空簇用最远点重置）
            for j in range(k):
                m = labels == j
                if m.any():
                    centers[j] = X[m].mean(axis=0)
                else:
                    far = int(np.argmax(d2[np.arange(n), labels]))
                    centers[j] = X[far]
            if n_iter > 2 and prev_inertia - inertia < tol * max(abs(prev_inertia), 1.0):
                break
        cur = {"labels": labels, "centers": centers.copy(), "inertia": inertia,
               "n_iter": n_iter, "seed": seed + it}
        if best is None or cur["inertia"] < best["inertia"]:
            best = cur
    return best


# ============================================================ GMM

def _logsumexp2(A, axis=1):
    m = np.max(A, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return (m + np.log(np.sum(np.exp(A - m), axis=axis, keepdims=True) + _EPS)).squeeze(axis)


def gmm(X, k, n_init=3, max_iter=150, reg=1e-3, covariance="full", tol=1e-6, seed=0):
    """高斯混合模型 EM。

    参数
    ----
    reg         : 协方差正则化（相对尺度，防奇异）
    covariance  : 'full' | 'diag'
                  diag 走一维方差快速路径（无 O(d^3) 求逆），高维特征（>40 维）首选；
                  full 用完整协方差（低维 PCA 空间更合适）。
    返回 dict(labels, means, covs, weights, log_likelihood, resp, n_iter, seed, covariance)
    """
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    k = int(min(max(int(k), 1), n))
    rng = np.random.default_rng(seed)
    diag = covariance == "diag"
    best = None
    for init_i in range(int(n_init)):
        km = kmeans(X, k, n_init=1, max_iter=100, seed=int(rng.integers(1 << 30)))
        means = km["centers"].copy()
        labels = km["labels"]
        weights = np.zeros(k)
        covs = []
        gvar = X.var(axis=0) + reg
        for j in range(k):
            m = labels == j
            nj = int(m.sum())
            weights[j] = max(nj, 1) / n
            if diag:
                v = X[m].var(axis=0) + reg * gvar if nj > d + 2 else gvar.copy()
                covs.append(np.maximum(v, 1e-8))
            else:
                if nj > d + 2:
                    Cj = np.atleast_2d(np.cov(X[m].T, bias=False))
                else:
                    Cj = np.diag(gvar)
                Cj = Cj + reg * (np.trace(Cj) / d + 1e-6) * np.eye(d)
                covs.append(Cj)
        weights = np.maximum(weights, 1e-6)
        weights /= weights.sum()

        prev_ll, ll, resp = -np.inf, -np.inf, None
        n_iter = 0
        for n_iter in range(1, int(max_iter) + 1):
            logp = np.empty((n, k))
            if diag:
                for j in range(k):
                    v = np.maximum(covs[j], 1e-8)
                    diff2 = (X - means[j]) ** 2 / v
                    logp[:, j] = (np.log(weights[j] + _EPS)
                                  - 0.5 * (d * np.log(2 * np.pi) + np.log(v).sum()
                                           + diff2.sum(axis=1)))
            else:
                for j in range(k):
                    Cj = covs[j]
                    sign, logdet = np.linalg.slogdet(Cj)
                    if sign <= 0:
                        Cj = Cj + 1e-4 * np.eye(d)
                        covs[j] = Cj
                        sign, logdet = np.linalg.slogdet(Cj)
                    Ci = np.linalg.pinv(Cj)
                    diff = X - means[j]
                    maha = np.einsum("ij,jk,ik->i", diff, Ci, diff, optimize=True)
                    logp[:, j] = (np.log(weights[j] + _EPS)
                                  - 0.5 * (d * np.log(2 * np.pi) + logdet + maha))
            lse = _logsumexp2(logp, axis=1)
            ll = float(np.sum(lse))
            resp = np.exp(logp - lse[:, None])
            Nk = resp.sum(axis=0) + _EPS
            weights = Nk / n
            means = (resp.T @ X) / Nk[:, None]
            for j in range(k):
                diff = X - means[j]
                if diag:
                    v = (resp[:, j][:, None] * diff * diff).sum(axis=0) / Nk[j]
                    covs[j] = np.maximum(v + reg * (v.mean() + 1e-6), 1e-8)
                else:
                    Cj = (resp[:, j][:, None] * diff).T @ diff / Nk[j]
                    Cj = np.atleast_2d(Cj) + reg * (np.trace(Cj) / d + 1e-6) * np.eye(d)
                    covs[j] = Cj
            if abs(ll - prev_ll) < tol * max(abs(prev_ll), 1.0):
                break
            prev_ll = ll
        labels = np.argmax(resp, axis=1).astype(np.int64)
        cur = {"labels": labels, "means": means, "covs": [c.copy() for c in covs],
               "weights": weights.copy(), "log_likelihood": ll, "resp": resp,
               "n_iter": n_iter, "seed": seed + init_i, "covariance": covariance}
        if best is None or ll > best["log_likelihood"]:
            best = cur
    return best



# ============================================================ 层次聚类

def _plain_dist(X):
    return np.sqrt(pairwise_sqdist(X))


def _root_labels(parent):
    """并查集根 -> 连续簇编号。"""
    n = parent.size
    roots = np.empty(n, dtype=np.int64)
    for i in range(n):
        r = i
        guard = 0
        while parent[r] != r and guard < n:
            r = parent[r]
            guard += 1
        roots[i] = r
    uniq = {r: j for j, r in enumerate(sorted(set(roots.tolist())))}
    return np.array([uniq[r] for r in roots], dtype=np.int64)


def cut_labels(merges, n, k):
    """从一次完整层次聚类（跑到 2 簇）的合并序列里切出任意 k 的划分。"""
    parent = np.arange(n)
    for a, b in merges[:max(n - int(k), 0)]:
        parent[b] = a
    return _root_labels(parent)


def agglomerative(X, k=2, linkage="ward", max_n=2500, seed=0, return_log=False):
    """自底向上层次聚类（Lance-Williams 通用更新）。

    linkage: 'ward' | 'average' | 'complete' | 'single'
    返回 dict(labels, merge_dist(list), n_merged[, merges])

    复杂度 O(n^2) 空间 / O(n^2) 时间量级（每个合并向量化更新一列），
    n > max_n 时先抽样拟合再把全量样本按最近质心归属（保持 O(n*d*k)）。
    return_log=True 时额外返回 merges=[(a,b), ...]，可用 cut_labels 切出任意 k（省重复计算）。
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    k = int(min(max(int(k), 1), n - 1)) if n > 1 else 1
    if n <= k:
        return {"labels": np.arange(n, dtype=np.int64), "merge_dist": [], "n_merged": 0}
    rng = np.random.default_rng(seed)
    if n > max_n:
        sub = np.sort(rng.choice(n, max_n, replace=False))
        sub_res = agglomerative(X[sub], k, linkage=linkage, max_n=max_n, seed=seed)
        centers = np.array([X[sub][sub_res["labels"] == j].mean(axis=0)
                            for j in range(k) if np.any(sub_res["labels"] == j)])
        lab = _assign_nearest(X, centers)
        return {"labels": lab, "merge_dist": sub_res["merge_dist"],
                "n_merged": sub_res["n_merged"], "subsample": max_n}

    sq = linkage == "ward"
    D = pairwise_sqdist(X) if sq else _plain_dist(X)
    D = D.astype(np.float64)
    np.fill_diagonal(D, np.inf)
    size = np.ones(n, dtype=np.float64)
    active = np.ones(n, dtype=bool)
    parent = np.arange(n)
    merge_dist = []
    merges = []
    for _ in range(n - k):
        # 找最近的一对
        idx = np.argmin(D)
        a, b = divmod(idx, n)
        if not (active[a] and active[b]) or a == b:
            # 被停用元素污染，退化扫描
            Dm = np.where(active[:, None] & active[None, :], D, np.inf)
            idx = np.argmin(Dm)
            a, b = divmod(idx, n)
        dab = D[a, b]
        merge_dist.append(float(np.sqrt(max(dab, 0.0)) if sq else dab))
        merges.append((int(a), int(b)))
        da = D[a, :].copy()
        db = D[b, :].copy()
        na, nb = size[a], size[b]
        if linkage == "ward":
            newd = ((na + size) * da + (nb + size) * db - size * dab) / (na + nb + size)
        elif linkage == "average":
            newd = (na * da + nb * db) / (na + nb)
        elif linkage == "complete":
            newd = np.maximum(da, db)
        elif linkage == "single":
            newd = np.minimum(da, db)
        else:
            raise ValueError(f"未知 linkage: {linkage}")
        newd[a] = np.inf
        newd[b] = np.inf
        keep = active.copy()
        keep[b] = False
        newd[~keep] = np.inf
        D[a, :] = newd
        D[:, a] = newd
        D[b, :] = np.inf
        D[:, b] = np.inf
        size[a] = na + nb
        active[b] = False
        parent[b] = a
    labels = cut_labels(merges, n, k)
    out = {"labels": labels, "merge_dist": merge_dist, "n_merged": n - k}
    if return_log:
        out["merges"] = merges
    return out


# ============================================================ 内部指标

def silhouette(X, labels, sample_size=None, seed=0):
    """平均轮廓系数 [-1,1]，越大越好。

    向量化实现：先算子样本距离矩阵，再按簇求组内/最近组间平均距离（无 Python 逐点循环）。
    O(n^2 d) 距离 + O(n^2 k) 聚合，n 大时抽样。
    """
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    n = X.shape[0]
    uniq = np.unique(labels)
    if uniq.size < 2 or uniq.size >= n:
        return 0.0
    idx = np.arange(n)
    if sample_size is not None and n > sample_size:
        idx = np.random.default_rng(seed).choice(n, int(sample_size), replace=False)
    Xs = X[idx]
    ls = labels[idx]
    uniq = np.unique(ls)          # 抽样后可能某些簇没有样本，重新统计存在的簇
    if uniq.size < 2 or uniq.size >= Xs.shape[0]:
        return 0.0
    m = Xs.shape[0]
    D = np.sqrt(pairwise_sqdist(Xs))
    cidx = {c: j for j, c in enumerate(uniq)}
    own = np.array([cidx[c] for c in ls], dtype=np.int64)
    n_c = np.zeros(uniq.size, dtype=np.float64)
    for j, c in enumerate(uniq):
        n_c[j] = float(np.sum(ls == c))
    means = np.empty((m, uniq.size))
    for j, c in enumerate(uniq):
        mask = ls == c
        means[:, j] = D[:, mask].mean(axis=1) if mask.any() else np.inf
    a = np.where(n_c[own] > 1,
                 means[np.arange(m), own] * n_c[own] / np.maximum(n_c[own] - 1, 1),
                 0.0)
    means[np.arange(m), own] = np.inf
    b = means.min(axis=1)
    denom = np.maximum(np.maximum(a, b), _EPS)
    sil = (b - a) / denom
    sil = np.where(np.isfinite(b), sil, 0.0)
    return float(sil.mean())



def davies_bouldin(X, labels):
    """Davies-Bouldin 指数，越小越好。"""
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    uniq = np.unique(labels)
    if uniq.size < 2:
        return np.inf
    centers, scat = [], []
    for c in uniq:
        m = labels == c
        if not m.any():
            continue
        mu = X[m].mean(axis=0)
        centers.append(mu)
        scat.append(float(np.sqrt(((X[m] - mu) ** 2).sum(axis=1)).mean()))
    centers = np.asarray(centers)
    scat = np.asarray(scat)
    Dc = np.sqrt(pairwise_sqdist(centers))
    np.fill_diagonal(Dc, np.inf)
    R = (scat[:, None] + scat[None, :]) / np.maximum(Dc, _EPS)
    return float(np.mean(np.max(R, axis=1)))


def calinski_harabasz(X, labels):
    """Calinski-Harabasz 指数（方差比），越大越好。"""
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    n = X.shape[0]
    uniq = np.unique(labels)
    k = uniq.size
    if k < 2 or k >= n:
        return 0.0
    mu = X.mean(axis=0)
    B = 0.0
    W = 0.0
    for c in uniq:
        m = labels == c
        nc = int(m.sum())
        muc = X[m].mean(axis=0)
        B += nc * float(((muc - mu) ** 2).sum())
        W += float(((X[m] - muc) ** 2).sum())
    if W <= _EPS:
        return 0.0
    return float((B / (k - 1)) / (W / (n - k)))


# ============================================================ 外部指标

def _contingency(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    ut = {v: i for i, v in enumerate(sorted(set(y_true.tolist())))}
    up = {v: i for i, v in enumerate(sorted(set(y_pred.tolist())))}
    C = np.zeros((len(ut), len(up)), dtype=np.int64)
    for a, b in zip(y_true, y_pred):
        C[ut[a], up[b]] += 1
    return C


def ari(y_true, y_pred):
    """调整兰德指数，1=完美一致，0≈随机。"""
    C = _contingency(y_true, y_pred).astype(np.float64)
    n = C.sum()
    if n < 2:
        return 0.0
    comb = lambda x: x * (x - 1) / 2.0  # noqa: E731
    sum_ij = comb(C).sum()
    sum_a = comb(C.sum(axis=1)).sum()
    sum_b = comb(C.sum(axis=0)).sum()
    exp = sum_a * sum_b / comb(n)
    mx = 0.5 * (sum_a + sum_b)
    denom = mx - exp
    if abs(denom) < _EPS:
        return 0.0
    return float((sum_ij - exp) / denom)


def _entropy(p):
    p = np.asarray(p, dtype=np.float64)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum()) if p.size else 0.0


def nmi(y_true, y_pred, average="arithmetic"):
    """归一化互信息（arithmetic 归一化，与 sklearn 默认一致）。"""
    C = _contingency(y_true, y_pred).astype(np.float64)
    n = C.sum()
    if n < 1:
        return 0.0
    pi = C.sum(axis=1) / n
    pj = C.sum(axis=0) / n
    pij = C / n
    hi = _entropy(pi)
    hj = _entropy(pj)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = pij > 0
        mi = float((pij[m] * np.log(pij[m] / (pi[:, None] * pj[None, :])[m])).sum())
    mi = max(mi, 0.0)
    if hi + hj <= _EPS:
        return 0.0
    if average == "geometric":
        return float(mi / np.sqrt(hi * hj)) if hi * hj > 0 else 0.0
    if average == "max":
        return float(mi / max(hi, hj))
    if average == "min":
        return float(mi / max(min(hi, hj), _EPS))
    return float(2 * mi / (hi + hj))


def purity(y_true, y_pred):
    """簇纯度：每个簇取真实类众数，正确数 / 总数。"""
    C = _contingency(y_true, y_pred)
    return float(C.max(axis=0).sum() / max(C.sum(), 1))


def cluster_class_table(y_true, y_pred):
    """簇-类对应表：每个簇的样本数、主类、纯度、该主类的召回。"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    C = _contingency(y_true, y_pred)
    classes = np.array(sorted(set(y_true.tolist())), dtype=object)
    clusters = np.array(sorted(set(y_pred.tolist())), dtype=object)
    rows = []
    for j, cl in enumerate(clusters):
        col = C[:, j]
        maj_i = int(np.argmax(col))
        n_j = int(col.sum())
        rows.append({
            "cluster": int(cl),
            "n": n_j,
            "majority_class": str(classes[maj_i]),
            "purity": float(col[maj_i] / max(n_j, 1)),
            "class_recall": float(col[maj_i] / max(C[maj_i, :].sum(), 1)),
            "class_support": int(C[maj_i, :].sum()),
            "n_classes_in_cluster": int((col > 0).sum()),
        })
    rows.sort(key=lambda r: -r["n"])
    return rows


# ============================================================ 选 k 扫描

def scan_k(X, ks, methods=("kmeans", "gmm", "hier"), seed=0, silhouette_sample=800,
           y_true=None, hier_linkage="ward", gmm_cov=None, hier_max_n=2200):
    """对 k 网格跑指定聚类算法并计算全部指标。

    优化：层次聚类只建一次全层次树（跑到 2 簇），再用 cut_labels 切任意 k，
    避免每个 k 重算 O(n^2)；GMM 在 d>40 时默认用 diag 协方差（避免 O(d^3) 求逆）。

    返回 list[dict]（每个 k × method 一行）：
        k, method, inertia, silhouette, davies_bouldin, calinski_harabasz,
        n_clusters_found, fit_time_s, (有 y_true 时) ari, nmi, purity
    """
    import time
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    if gmm_cov is None:
        gmm_cov = "diag" if d > 40 else "full"
    # 层次聚类：一次建树
    hier_merges, Xh = None, X
    if "hier" in methods:
        if n > hier_max_n:
            sub = np.sort(np.random.default_rng(seed).choice(n, hier_max_n, replace=False))
            Xh = X[sub]
        r0 = agglomerative(Xh, 2, linkage=hier_linkage, seed=seed, return_log=True)
        hier_merges = r0["merges"]
    out = []
    ks = [int(k) for k in ks if 2 <= int(k) < n]
    for k in ks:
        for method in methods:
            t0 = time.perf_counter()
            if method == "kmeans":
                r = kmeans(X, k, n_init=10, seed=seed)
                labels, inertia, Xu = r["labels"], r["inertia"], X
            elif method == "gmm":
                r = gmm(X, k, n_init=2, max_iter=120, covariance=gmm_cov, seed=seed)
                labels, inertia, Xu = r["labels"], -r["log_likelihood"], X
            elif method == "hier":
                labels = cut_labels(hier_merges, Xh.shape[0], k)
                inertia, Xu = float("nan"), Xh
            else:
                raise ValueError(method)
            dt = time.perf_counter() - t0
            row = {
                "k": k, "method": method,
                "inertia": float(inertia) if np.isfinite(inertia) else None,
                "silhouette": silhouette(Xu, labels, sample_size=silhouette_sample, seed=seed),
                "davies_bouldin": davies_bouldin(Xu, labels),
                "calinski_harabasz": calinski_harabasz(Xu, labels),
                "n_clusters_found": int(np.unique(labels).size),
                "fit_time_s": dt,
            }
            if method == "gmm":
                row["gmm_cov"] = gmm_cov
            if y_true is not None:
                if Xu is X:
                    row.update({"ari": ari(y_true, labels), "nmi": nmi(y_true, labels),
                                "purity": purity(y_true, labels)})
                else:
                    row["ari"] = None
            out.append(row)
    return out



def best_k_by(rows, metric="silhouette", method=None):
    """按某个内部指标挑最优 k（silhouette/calinski_harabasz 取最大，davies_bouldin 取最小）。"""
    cand = [r for r in rows if (method is None or r["method"] == method)
            and r.get(metric) is not None and np.isfinite(r[metric])]
    if not cand:
        return None
    rev = metric != "davies_bouldin"
    return sorted(cand, key=lambda r: r[metric], reverse=rev)[0]


# ============================================================ 最近质心推理

def nearest_centroid_predict(X, centers, metric="euclidean"):
    """把样本归到最近质心（层次聚类子采样后的回填也用它）。"""
    return _assign_nearest(np.asarray(X, dtype=np.float64), np.asarray(centers, dtype=np.float64))
