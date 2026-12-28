# -*- coding: utf-8 -*-
"""开放集识别（open-set recognition）与拒识判据。

任务背景：闭集分类器部署后必然遇到"训练时没见过的负载类"，
必须能判定"未知"而不是强行归到某个已知类。本模块实现 5 类拒识分数：

    1) MSP          : 最大 softmax 概率（Hendrycks & Gimpel 基线）
    2) Entropy      : 预测分布负熵（越大越"确定"）
    3) Energy       : 自由能分数 -T·logsumexp(z/T)（Liu et al. 2020），
                      不依赖 softmax 归一化，对 logits 尺度更稳健
    4) Prototype    : 到最近类原型（类均值）的马氏距离（负值→分数，越大越像已知类）
    5) AE-recon     : 自编码器重构误差（负 MSE）与"重构熵"
                      —— 重构熵 H_r = -Σ p_d log p_d，p_d = r_d²/Σr²
                      刻画"重构残差在特征维上的弥散程度"，是重构质量的形状判据

配套：
    au_detection 相关指标：AUROC / TPR@FPR=5% / FPR@TPR=95%
    开集指标：开集准确率（含拒识）、未知类召回（拒识率）、OSCR
    torch MLP 分类器（用于对比能量分数与提供"识别模型"资源测量对象）

环境：numpy + torch(cpu)，无 sklearn。
"""
from __future__ import annotations

import numpy as np


# ============================================================ 概率/分数

def _softmax(Z):
    Z = np.asarray(Z, dtype=np.float64)
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / (E.sum(axis=1, keepdims=True) + 1e-12)


def logsumexp_rows(Z):
    Z = np.asarray(Z, dtype=np.float64)
    m = Z.max(axis=1, keepdims=True)
    return (m + np.log(np.exp(Z - m).sum(axis=1, keepdims=True) + 1e-12))[:, 0]


def msp_score(logits):
    """最大 softmax 概率。"""
    return _softmax(logits).max(axis=1)


def entropy_score(logits):
    """负熵（越大越属于已知类）。"""
    P = np.clip(_softmax(logits), 1e-12, 1.0)
    return (P * np.log(P)).sum(axis=1)


def energy_score(logits, T=1.0):
    """自由能 -T·logsumexp(z/T)（越大越属于已知类）。"""
    return -T * logsumexp_rows(np.asarray(logits, dtype=np.float64) / T)


def margin_score(logits):
    Ps = np.sort(_softmax(logits), axis=1)
    return Ps[:, -1] - Ps[:, -2] if Ps.shape[1] > 1 else Ps[:, -1]


# ============================================================ 原型 / 距离

def class_prototypes(X, y):
    """类原型（均值）+ 全局共享协方差（正则化）+ 各类样本数。"""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    classes = np.array(sorted(set(y.tolist())), dtype=object)
    means = np.stack([X[y == c].mean(axis=0) for c in classes])
    n, d = X.shape
    Xc = X - X.mean(axis=0)
    Cov = (Xc.T @ Xc) / max(n - 1, 1)
    Cov = Cov + np.eye(d) * (np.trace(Cov) / d * 1e-2 + 1e-9)
    return classes, means, Cov


def mahalanobis_scores(X, means, Cov, per_class_cov=None):
    """到最近类原型的马氏距离，返回负距离（越大越像已知类）。

    per_class_cov: 可选 list[Cov_k]；给出则各类用自身协方差（LDA 风格），
                   否则用共享协方差（更稳，小样本首选）。
    """
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    inv = np.linalg.pinv(Cov)
    D = np.empty((n, means.shape[0]))
    for j in range(means.shape[0]):
        diff = X - means[j]
        if per_class_cov is not None and per_class_cov[j] is not None:
            iv = np.linalg.pinv(per_class_cov[j])
        else:
            iv = inv
        D[:, j] = np.einsum("ij,jk,ik->i", diff, iv, diff, optimize=True)
    return -np.sqrt(np.maximum(D.min(axis=1), 0.0))


def knn_distance_score(X, X_ref, k=5, exclude_self=False):
    """到参考集最近 k 个样本的平均距离（负值→分数，越大越像已知类）。"""
    X = np.asarray(X, dtype=np.float64)
    R = np.asarray(X_ref, dtype=np.float64)
    k = int(min(max(1, k), R.shape[0]))
    out = np.empty(X.shape[0])
    chunk = 256
    for i0 in range(0, X.shape[0], chunk):
        xb = X[i0:i0 + chunk]
        d2 = ((xb[:, None, :] - R[None, :, :]) ** 2).sum(axis=2)
        part = np.partition(d2, k - 1, axis=1)[:, :k]
        out[i0:i0 + xb.shape[0]] = -np.sqrt(np.maximum(part.mean(axis=1), 0.0))
    return out


# ============================================================ 手写 Adam（规避 torch.optim 环境缺陷）

class ManualAdam:
    """torch.optim 在本环境不可用（torch.optim → torch._dynamo → sympy → mpmath 缺失），
    因此用 20 行手写 Adam 替代；与 torch.optim.Adam 数学等价（含 Adam 偏差校正）。
    只依赖 torch tensor 的 .grad / .data，不触发 dynamo/compile 相关导入。
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.params = [p for p in params if getattr(p, "requires_grad", True)]
        self.lr = float(lr)
        self.b1, self.b2 = betas
        self.eps = float(eps)
        self.wd = float(weight_decay)
        self.m = [None] * len(self.params)
        self.v = [None] * len(self.params)
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()

    def step(self):
        import torch
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            if self.wd:
                g = g + self.wd * p.data
            if self.m[i] is None:
                self.m[i] = torch.zeros_like(p.data)
                self.v[i] = torch.zeros_like(p.data)
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p.data -= self.lr * mh / (torch.sqrt(vh) + self.eps)


# ============================================================ 自编码器（torch）

class TorchAE:
    """极简全连接自编码器（对称瓶颈），用于重构类拒识判据 + 资源测量。"""

    def __init__(self, hidden=(64, 16), lr=5e-3, epochs=300, l2=1e-4, seed=0, verbose=False):
        self.hidden = tuple(int(h) for h in hidden)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.l2 = float(l2)
        self.seed = int(seed)
        self.verbose = verbose
        self.net = None
        self.mu = None
        self.sd = None

    def _build(self, d):
        import torch
        import torch.nn as nn
        torch.manual_seed(self.seed)
        dims = (d,) + self.hidden
        enc = []
        for a, b in zip(dims[:-1], dims[1:]):
            enc += [nn.Linear(a, b), nn.Tanh()]
        dec = []
        rdims = tuple(reversed(dims))
        for i, (a, b) in enumerate(zip(rdims[:-1], rdims[1:])):
            dec.append(nn.Linear(a, b))
            if i < len(rdims) - 2:
                dec.append(nn.Tanh())
        self.net = nn.Sequential(*enc, *dec)
        return self.net

    def fit(self, X, verbose=None):
        import torch
        X = np.asarray(X, dtype=np.float64)
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd = np.where(self.sd < 1e-9, 1.0, self.sd)
        Xs = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        net = self._build(X.shape[1])
        opt = ManualAdam(net.parameters(), lr=self.lr, weight_decay=self.l2)
        lossf = torch.nn.MSELoss()
        v = self.verbose if verbose is None else verbose
        for ep in range(1, self.epochs + 1):
            net.train()
            opt.zero_grad()
            out = net(Xs)
            loss = lossf(out, Xs)
            loss.backward()
            opt.step()
            if v and ep % 50 == 0:
                print(f"    AE ep{ep} mse={loss.item():.5f}")
        self.train_mse = float(loss.item())
        return self

    def reconstruct(self, X):
        import torch
        X = np.asarray(X, dtype=np.float64)
        Xs = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        self.net.eval()
        with torch.no_grad():
            out = self.net(Xs).numpy().astype(np.float64)
        return out * self.sd + self.mu

    def recon_residual(self, X):
        X = np.asarray(X, dtype=np.float64)
        return X - self.reconstruct(X)

    @property
    def n_params(self):
        import torch
        return int(sum(p.numel() for p in self.net.parameters())) if self.net is not None else 0

    def state_dict_np(self):
        import torch
        return {k: v.detach().cpu().numpy() for k, v in
                (self.net.state_dict().items() if self.net is not None else [])}


def recon_error_score(ae, X):
    """负重构 MSE（越大越像已知类）。"""
    r = ae.recon_residual(X)
    return -np.mean(r ** 2, axis=1)


def recon_entropy(ae, X):
    """重构残差弥散熵 H_r = -Σ p_d log p_d, p_d = r_d²/Σ r_d²。

    已知类：残差小且近似白噪声 → H_r 接近 log(d) 附近波动；
    未知类：AE 无法用训练集子空间解释 → 残差集中在大能量维 → H_r 偏低（或偏高，需实测）。
    返回 (H_r, orient_advice)：orient_advice 提示建议的分数方向。
    """
    r = ae.recon_residual(X)
    e = r ** 2
    s = e.sum(axis=1, keepdims=True)
    p = e / np.where(s > 0, s, 1.0)
    H = -(p * np.log(p + 1e-12)).sum(axis=1)
    return H


# ============================================================ torch MLP 分类器

class TorchMLPClassifier:
    """2 隐层 MLP 分类器（torch CPU）。提供 logits（能量分数需要）。"""

    def __init__(self, hidden=(128, 64), lr=3e-3, epochs=200, l2=1e-4, seed=0, verbose=False):
        self.hidden = tuple(int(h) for h in hidden)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.l2 = float(l2)
        self.seed = int(seed)
        self.verbose = verbose
        self.net = None
        self.classes_ = None
        self.mu = None
        self.sd = None

    def fit(self, X, y):
        import torch
        import torch.nn as nn
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = np.array(sorted(set(y.tolist())), dtype=object)
        idx = {c: i for i, c in enumerate(self.classes_)}
        yy = np.array([idx[v] for v in y], dtype=np.int64)
        torch.manual_seed(self.seed)
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd = np.where(self.sd < 1e-9, 1.0, self.sd)
        Xs = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        yt = torch.tensor(yy, dtype=torch.long)
        dims = (X.shape[1],) + self.hidden + (self.classes_.size,)
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)
        opt = ManualAdam(self.net.parameters(), lr=self.lr, weight_decay=self.l2)
        lossf = torch.nn.CrossEntropyLoss()
        for ep in range(1, self.epochs + 1):
            self.net.train()
            opt.zero_grad()
            loss = lossf(self.net(Xs), yt)
            loss.backward()
            opt.step()
            if self.verbose and ep % 50 == 0:
                print(f"    MLP ep{ep} ce={loss.item():.4f}")
        return self

    def predict_logits(self, X):
        import torch
        X = np.asarray(X, dtype=np.float64)
        Xs = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        self.net.eval()
        with torch.no_grad():
            return self.net(Xs).numpy().astype(np.float64)

    def predict_proba(self, X):
        return _softmax(self.predict_logits(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_logits(X), axis=1)]

    @property
    def n_params(self):
        import torch
        return int(sum(p.numel() for p in self.net.parameters())) if self.net is not None else 0


# ============================================================ 指标

def auroc(scores_pos, scores_neg):
    """AUROC（scores_pos=已知类分数，scores_neg=未知类分数；分数越大越像已知类）。

    用 Mann-Whitney U 秩统计实现（含并列的平均秩）。
    """
    pos = np.asarray(scores_pos, dtype=np.float64)
    neg = np.asarray(scores_neg, dtype=np.float64)
    n_p, n_n = pos.size, neg.size
    if n_p == 0 or n_n == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(allv.size)
    ranks[order] = np.arange(1, allv.size + 1)
    # 并列秩平均
    sv = allv[order]
    i = 0
    while i < sv.size:
        j = i
        while j + 1 < sv.size and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    r_pos = ranks[:n_p].sum()
    auc = (r_pos - n_p * (n_p + 1) / 2.0) / (n_p * n_n)
    return float(auc)


def threshold_at_tpr(scores_pos, target_tpr=0.95):
    """取使已知类接受率 = target_tpr 的门限（分数≥门限视为已知类）。"""
    s = np.sort(np.asarray(scores_pos, dtype=np.float64))
    if s.size == 0:
        return float("nan")
    q = np.quantile(s, 1.0 - target_tpr)
    return float(q)


def detection_metrics(scores_pos, scores_neg, target_tpr=0.95, target_fpr=0.05):
    """拒识检测指标。"""
    pos = np.asarray(scores_pos, dtype=np.float64)
    neg = np.asarray(scores_neg, dtype=np.float64)
    auc = auroc(pos, neg)
    thr95 = threshold_at_tpr(pos, target_tpr)
    tpr_at = float((pos >= thr95).mean()) if pos.size else float("nan")
    fpr_at = float((neg >= thr95).mean()) if neg.size else float("nan")
    # FPR@TPR=95% 的门限由已知类确定；另一常用口径是 TPR@FPR=5%
    thr_neg = np.quantile(neg, 1.0 - target_fpr) if neg.size else float("nan")
    tpr_at_fpr = float((pos >= thr_neg).mean()) if pos.size else float("nan")
    return {"auroc": auc, "thr_at_tpr95": thr95,
            "tpr_at_own_thr": tpr_at, "fpr_at_own_thr": fpr_at,
            "unknown_recall": 1.0 - fpr_at,      # 未知类被正确拒识的比例
            "fpr_at_tpr95": fpr_at,
            "tpr_at_fpr5": tpr_at_fpr}


def open_set_metrics(scores_known, y_known_true, y_known_pred,
                     scores_unknown, target_tpr=0.95):
    """开集准确率 / OSCR / 未知类召回。

    开集准确率（OSA）：
      已知类测试样本：接受 且 分类正确 才算对
      未知类测试样本：被拒识才算对
    分母为全部测试样本（已知 + 未知）。
    OSCR 采用同口径的"接受正确 + 拒识未知"比例（Open Set Classification Rate 的简化版）。
    """
    pos = np.asarray(scores_known, dtype=np.float64)
    neg = np.asarray(scores_unknown, dtype=np.float64)
    y_true = np.asarray(y_known_true)
    y_pred = np.asarray(y_known_pred)
    thr = threshold_at_tpr(pos, target_tpr)
    accepted = pos >= thr
    rej_unknown = neg < thr
    acc_known = float((y_true == y_pred).mean()) if y_true.size else float("nan")
    corr_acc = (y_true == y_pred) & accepted
    acc_known_accepted = float(corr_acc.sum() / max(accepted.sum(), 1))
    n_total = pos.size + neg.size
    osa = float((corr_acc.sum() + rej_unknown.sum()) / max(n_total, 1))
    return {"threshold": thr,
            "closed_set_acc_on_known": acc_known,
            "known_accept_rate": float(accepted.mean()) if pos.size else float("nan"),
            "known_acc_among_accepted": acc_known_accepted,
            "open_set_accuracy": osa,
            "oscr": osa,
            "unknown_recall": float(rej_unknown.mean()) if neg.size else float("nan"),
            "n_known": int(pos.size), "n_unknown": int(neg.size)}


def per_class_unknown_recall(scores_unknown, y_unknown, threshold):
    """每个未知类各自的拒识率（未知类召回）。"""
    s = np.asarray(scores_unknown, dtype=np.float64)
    y = np.asarray(y_unknown)
    out = {}
    for c in sorted(set(y.tolist())):
        m = y == c
        out[str(c)] = {"n": int(m.sum()), "reject_rate": float((s[m] < threshold).mean())}
    return out


def roc_curve(scores_pos, scores_neg, n_points=200):
    """ROC 曲线（返回 fpr, tpr, 阈值序列）。"""
    pos = np.asarray(scores_pos, dtype=np.float64)
    neg = np.asarray(scores_neg, dtype=np.float64)
    allv = np.concatenate([pos, neg])
    thrs = np.unique(np.quantile(allv, np.linspace(0, 1, int(n_points))))
    fpr, tpr = [], []
    for t in thrs[::-1]:
        tpr.append(float((pos >= t).mean()))
        fpr.append(float((neg >= t).mean()))
    return np.asarray(fpr), np.asarray(tpr), thrs[::-1]



def open_set_report(scores_pos, y_true, y_pred, target_tpr=0.95):
    """给单个分数的一站式报告（已知类测试集 + 未知类测试集分数）。"""
    return open_set_metrics(scores_pos, y_true, y_pred, np.asarray([], dtype=float), target_tpr)
