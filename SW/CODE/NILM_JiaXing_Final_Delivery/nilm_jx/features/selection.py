# -*- coding: utf-8 -*-
"""特征选择（自实现，不依赖 sklearn）：方差过滤 / Fisher 判别比 / 互信息 / RFE / 稳定性。

约定
----
* 所有函数输入 X=(n,F) 数值矩阵、y=(n,) 类别名；返回 JSON 友好结构便于落盘。
* Fisher 与互信息是**过滤式**（不看模型）；RFE 是**包裹式**（用给定基学习器迭代剔除）。
* 稳定性用 Jaccard 系数衡量不同随机种子下选中集合的一致性：
    J(A,B) = |A∩B| / |A∪B|，1 表示完全一致。
"""
from __future__ import annotations

import numpy as np


# ============================================================ 基础工具

def _as_xy(X, y):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).astype(str)
    if X.ndim != 2:
        raise ValueError("X 必须是二维矩阵")
    if X.shape[0] != y.size:
        raise ValueError("X 与 y 样本数不一致")
    return X, y


def jaccard(a, b) -> float:
    a = np.asarray(a).astype(bool)
    b = np.asarray(b).astype(bool)
    u = np.logical_or(a, b).sum()
    if u == 0:
        return 0.0
    return float(np.logical_and(a, b).sum() / u)


def rank_topk(scores, k: int) -> np.ndarray:
    """按分数从大到小取前 k 个 -> bool 掩码。"""
    scores = np.asarray(scores, dtype=np.float64)
    k = int(min(max(k, 1), scores.size))
    order = np.argsort(scores)[::-1]
    mask = np.zeros(scores.size, dtype=bool)
    mask[order[:k]] = True
    return mask


def importance_vector(model):
    """从模型里取特征重要性（树/森林用不纯度下降，线性模型用 |系数|）。"""
    for attr in ("feature_importances_", "coef_"):
        v = getattr(model, attr, None)
        if v is not None:
            v = np.asarray(v, dtype=np.float64)
            if v.ndim > 1:
                v = np.abs(v).sum(axis=0)
            return np.abs(v).ravel()
    raise ValueError("模型既无 feature_importances_ 也无 coef_，无法用于 RFE")


# ============================================================ 1) 方差过滤

def variance_filter(X, threshold: float = 1e-8):
    """剔除近零方差特征。返回 dict(mask, variances, dropped_names)。"""
    X, _ = _as_xy(X, np.zeros(X.shape[0]))
    var = X.var(axis=0)
    mask = var > threshold
    return {"mask": mask, "variances": var, "n_keep": int(mask.sum())}


# ============================================================ 2) Fisher 判别比

def fisher_score(X, y):
    """Fisher 判别比（类间/类内方差比），越大越可分。

    score_j = sum_c n_c (mu_cj - mu_j)^2 / sum_c n_c sigma_cj^2
    """
    X, y = _as_xy(X, y)
    mu = X.mean(axis=0)
    between = np.zeros(X.shape[1])
    within = np.zeros(X.shape[1])
    for c in np.unique(y):
        Xc = X[y == c]
        nc = Xc.shape[0]
        mc = Xc.mean(axis=0)
        between += nc * (mc - mu) ** 2
        within += nc * Xc.var(axis=0)
    return between / (within + 1e-12)


# ============================================================ 3) 互信息（直方图估计）

def mutual_information(X, y, n_bins: int = 8, normalized: bool = True):
    """逐特征互信息（离散化直方图估计）。

    normalized=True 时除以 min(H(X_bin), H(Y))，落在 [0,1]，便于跨特征比较。
    """
    X, y = _as_xy(X, y)
    classes = np.unique(y)
    yi = np.searchsorted(classes, y)
    K = classes.size
    n = X.shape[0]
    out = np.zeros(X.shape[1])
    for f in range(X.shape[1]):
        xf = X[:, f]
        qs = np.linspace(0, 1, n_bins + 1)[1:-1]
        edges = np.unique(np.quantile(xf, qs))
        if edges.size == 0:
            out[f] = 0.0
            continue
        xb = np.digitize(xf, edges)
        B = int(xb.max()) + 1
        joint = np.zeros((B, K))
        np.add.at(joint, (xb, yi), 1.0)
        pxy = joint / n
        px = pxy.sum(axis=1)
        py = pxy.sum(axis=0)
        nz = pxy > 0
        mi = float(np.sum(pxy[nz] * np.log(pxy[nz] / (px[:, None] * py[None, :])[nz])))
        if normalized:
            hx = -float(np.sum(px[px > 0] * np.log(px[px > 0])))
            hy = -float(np.sum(py[py > 0] * np.log(py[py > 0])))
            denom = min(hx, hy)
            out[f] = mi / denom if denom > 0 else 0.0
        else:
            out[f] = mi
    return out


# ============================================================ 4) RFE

def rfe(X, y, estimator_factory, n_features_to_select: int = 20, step=None,
        verbose: bool = False):
    """递归特征消除（包裹式）。

    参数
    ----
    estimator_factory : 无参可调用 -> 新基学习器（需实现 fit + feature_importances_/coef_）
    n_features_to_select : 目标维数
    step : 每次剔除个数；None -> max(1, F//10)；float<1 -> 按比例

    返回 dict(selected_mask, ranking, path=[(n_features, js) ...])
    ranking: 1 = 最终入选，数值越大表示越早被剔除。
    """
    X, y = _as_xy(X, y)
    F = X.shape[1]
    remaining = list(range(F))
    ranking = np.zeros(F, dtype=np.int64)
    rank_val = F + 1
    path = []
    while len(remaining) > max(1, n_features_to_select):
        est = estimator_factory()
        est.fit(X[:, remaining], y)
        imp = importance_vector(est)
        if step is None:
            n_remove = max(1, len(remaining) // 10)
        elif isinstance(step, float) and 0 < step < 1:
            n_remove = max(1, int(round(len(remaining) * step)))
        else:
            n_remove = max(1, int(step))
        n_remove = min(n_remove, len(remaining) - max(1, n_features_to_select))
        order = np.argsort(imp)[:n_remove]
        for k in order:
            ranking[remaining[int(k)]] = rank_val
            rank_val -= 1
        remove = set(remaining[int(k)] for k in order)
        remaining = [r for r in remaining if r not in remove]
        path.append({"n_features": len(remaining), "kept": list(map(int, remaining))})
        if verbose:
            print(f"      RFE -> {len(remaining)} 维")
    for r in remaining:
        ranking[r] = 1
    mask = ranking == 1
    return {"selected_mask": mask, "ranking": ranking, "path": path,
            "n_features": int(mask.sum())}


# ============================================================ 5) 稳定性

def selection_stability(select_fn, X, y, seeds=(0, 1, 2, 3, 4)) -> dict:
    """不同随机种子下选择集合的一致性。

    select_fn(X, y, seed) -> bool 掩码（或选中下标数组）
    返回 dict(masks, mean_jaccard, min_jaccard, seed)
    """
    masks = []
    for s in seeds:
        m = np.asarray(select_fn(X, y, s))
        if m.dtype != bool:
            mm = np.zeros(X.shape[1], dtype=bool)
            mm[np.asarray(m, dtype=int)] = True
            m = mm
        masks.append(m)
    js = []
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            js.append(jaccard(masks[i], masks[j]))
    js = np.asarray(js) if js else np.asarray([1.0])
    return {"masks": [m.astype(int).tolist() for m in masks],
            "mean_jaccard": float(js.mean()),
            "min_jaccard": float(js.min()),
            "max_jaccard": float(js.max()),
            "n_seeds": len(seeds)}


# ============================================================ 6) 组合流程

def select_features(X, y, feat_names, k: int = 20, estimator_factory=None,
                    seeds=(0, 1, 2, 3, 4), mi_bins: int = 8, rfe_step: int = 8,
                    verbose: bool = True) -> dict:
    """完整选择流程：方差过滤 -> Fisher / 互信息排序 -> RFE -> 交集与稳定性。

    返回 JSON 友好 dict（可直接落盘 metrics/steady_feature_selection.json）：
        var / fisher / mi / rfe / masks / stability / summary
    """
    X, y = _as_xy(X, y)
    feat_names = list(feat_names)
    F = X.shape[1]
    out = {"n_samples": int(X.shape[0]), "n_features": int(F), "k": int(k)}
    # ---- 方差
    vf = variance_filter(X)
    var_mask = vf["mask"]
    out["variance"] = {"threshold": 1e-8,
                       "n_keep": int(var_mask.sum()),
                       "dropped": [feat_names[i] for i in range(F) if not var_mask[i]]}
    work = np.where(var_mask)[0]
    Xw = X[:, work]
    names_w = [feat_names[i] for i in work]

    # ---- Fisher / MI（只在高方差子集上算）
    fisher = fisher_score(Xw, y)
    mi = mutual_information(Xw, y, n_bins=mi_bins, normalized=True)
    out["fisher"] = {"top": _topk_list(fisher, names_w, min(30, len(names_w))),
                     "scores": {names_w[i]: float(fisher[i]) for i in range(len(names_w))}}
    out["mutual_info"] = {"bins": mi_bins,
                          "top": _topk_list(mi, names_w, min(30, len(names_w))),
                          "scores": {names_w[i]: float(mi[i]) for i in range(len(names_w))}}

    # ---- RFE
    if estimator_factory is None:
        from ..models.tree import DecisionTreeClassifier
        estimator_factory = lambda: DecisionTreeClassifier(max_depth=10, min_samples_leaf=3,
                                                           max_features="sqrt",
                                                           random_state=0)
    rfe_res = rfe(Xw, y, estimator_factory, n_features_to_select=min(k, len(names_w)),
                  step=rfe_step, verbose=False)
    out["rfe"] = {"n_features": rfe_res["n_features"],
                  "selected": [names_w[i] for i in range(len(names_w))
                               if rfe_res["selected_mask"][i]],
                  "ranking": {names_w[i]: int(rfe_res["ranking"][i])
                              for i in range(len(names_w))}}

    # ---- 掩码合一（对齐到全特征空间）
    def _expand(mask_w):
        m = np.zeros(F, dtype=bool)
        m[work[np.asarray(mask_w, dtype=bool)]] = True
        return m

    fisher_top = _expand(rank_topk(fisher, k))
    mi_top = _expand(rank_topk(mi, k))
    rfe_sel = _expand(rfe_res["selected_mask"])
    inter3 = fisher_top & mi_top & rfe_sel
    union3 = fisher_top | mi_top | rfe_sel
    out["masks"] = {
        "variance": var_mask.astype(int).tolist(),
        "fisher_topk": fisher_top.astype(int).tolist(),
        "mi_topk": mi_top.astype(int).tolist(),
        "rfe": rfe_sel.astype(int).tolist(),
        "intersection3": inter3.astype(int).tolist(),
        "union3": union3.astype(int).tolist(),
    }
    out["selected_names"] = {
        "fisher_topk": [feat_names[i] for i in range(F) if fisher_top[i]],
        "mi_topk": [feat_names[i] for i in range(F) if mi_top[i]],
        "rfe": [feat_names[i] for i in range(F) if rfe_sel[i]],
        "intersection3": [feat_names[i] for i in range(F) if inter3[i]],
        "union3": [feat_names[i] for i in range(F) if union3[i]],
    }
    out["summary"] = {k: int(v.sum()) for k, v in [
        ("variance", var_mask), ("fisher_topk", fisher_top), ("mi_topk", mi_top),
        ("rfe", rfe_sel), ("intersection3", inter3), ("union3", union3)]}

    # ---- 稳定性（不同种子下 Fisher/MI 与 RFE 的一致性）
    def _fisher_fn(Xa, ya, seed):
        return rank_topk(fisher_score(Xa, ya), k)

    def _mi_fn(Xa, ya, seed):
        return rank_topk(mutual_information(Xa, ya, n_bins=mi_bins), k)

    def _rfe_fn(Xa, ya, seed):
        est = estimator_factory()
        try:
            est.random_state = int(seed)
        except Exception:  # noqa: BLE001
            pass
        r = rfe(Xa, ya, lambda: est, n_features_to_select=min(k, Xa.shape[1]),
                step=rfe_step)
        return r["selected_mask"]

    stab = {"fisher_topk": selection_stability(_fisher_fn, Xw, y, seeds),
            "mi_topk": selection_stability(_mi_fn, Xw, y, seeds),
            "rfe": selection_stability(_rfe_fn, Xw, y, seeds)}
    # 只在已选特征上做 Jaccard（Fisher/MI 完全确定性，种子不影响 -> 1.0）
    out["stability"] = {k: {"mean_jaccard": v["mean_jaccard"],
                            "min_jaccard": v["min_jaccard"],
                            "max_jaccard": v["max_jaccard"]}
                        for k, v in stab.items()}
    if verbose:
        print(f"    方差过滤: {F} -> {int(var_mask.sum())}")
        print(f"    Fisher top{k} 选中 {int(fisher_top.sum())} 维; 互信息 top{k} "
              f"{int(mi_top.sum())} 维; RFE {int(rfe_sel.sum())} 维; "
              f"三者交集 {int(inter3.sum())} 维")
        print(f"    稳定性 Jaccard: Fisher {stab['fisher_topk']['mean_jaccard']:.2f} "
              f"MI {stab['mi_topk']['mean_jaccard']:.2f} "
              f"RFE {stab['rfe']['mean_jaccard']:.2f}")
    return out


def _topk_list(scores, names, k):
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(scores)[::-1][:k]
    return [{"name": names[i], "score": float(scores[i])} for i in order]
