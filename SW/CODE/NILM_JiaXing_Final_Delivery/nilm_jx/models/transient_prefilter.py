# -*- coding: utf-8 -*-
"""暂态预识别（early-exit）模型与置信度门限评估（T3）。

核心思想（刘卓会议要点 2/3）
---------------------------
事件到达后先用**只依赖暂态特征**的轻量分类器给出类别概率：
    max_prob >= τ  且  (top1 - top2) >= δ
则直接判类并**跳过整个稳态特征提取 + 稳态模型**（early-exit）；
否则落到稳态通道精判。门限 (τ, δ) 控制「覆盖率 ↔ 准确率」的取舍。

本模块只依赖 numpy + torch，无 sklearn。
- SoftmaxRegression : numpy 实现的多项逻辑回归（极轻量，端侧友好）
- MLPNet            : torch 轻量 MLP（2 隐层）
- 训练/评估/门限曲线/时延测量工具函数

对外接口
--------
    zscore_fit / zscore_apply
    SoftmaxRegression.fit / predict_proba
    train_mlp / predict_proba_mlp
    stratified_folds(y, k, seed)
    early_exit_curve(proba_t, proba_s, y, taus, deltas)
    latency_ms(fn, n_rep)
"""
from __future__ import annotations

import time

import numpy as np


# ================================================================ 标准化
def zscore_fit(X):
    X = np.asarray(X, np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    return mu, sd


def zscore_apply(X, mu, sd):
    return (np.asarray(X, np.float64) - mu) / sd


# ================================================================ numpy 多项逻辑回归
class SoftmaxRegression:
    """全批量梯度下降 + 动量 + L2 的 softmax 回归（numpy，无依赖）。"""

    def __init__(self, n_cls, lr=0.5, epochs=600, l2=1e-3, class_weight=True, seed=0):
        self.n_cls = int(n_cls)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.l2 = float(l2)
        self.class_weight = class_weight
        self.seed = int(seed)
        self.W = None
        self.b = None

    def fit(self, X, y):
        X = np.asarray(X, np.float64)
        y = np.asarray(y, int)
        n, d = X.shape
        rng = np.random.default_rng(self.seed)
        W = rng.normal(0, 1e-3, (d, self.n_cls))
        b = np.zeros(self.n_cls)
        vW, vb = np.zeros_like(W), np.zeros_like(b)
        Y = np.zeros((n, self.n_cls))
        Y[np.arange(n), y] = 1.0
        if self.class_weight:
            cnt = np.bincount(y, minlength=self.n_cls).astype(np.float64)
            w = n / (self.n_cls * np.maximum(cnt, 1.0))
            sw = w[y]
        else:
            sw = np.ones(n)
        sw = sw / sw.sum()
        for _ in range(self.epochs):
            Z = X @ W + b
            Z -= Z.max(axis=1, keepdims=True)
            P = np.exp(Z)
            P /= P.sum(axis=1, keepdims=True)
            G = (P - Y) * sw[:, None]
            gW = X.T @ G + self.l2 * W
            gb = G.sum(axis=0)
            vW = 0.9 * vW - self.lr * gW
            vb = 0.9 * vb - self.lr * gb
            W = W + vW
            b = b + vb
        self.W, self.b = W, b
        return self

    def predict_proba(self, X):
        Z = np.asarray(X, np.float64) @ self.W + self.b
        Z -= Z.max(axis=1, keepdims=True)
        P = np.exp(Z)
        return P / P.sum(axis=1, keepdims=True)


# ================================================================ torch MLP
def _torch():
    import torch
    torch.set_num_threads(1)
    return torch


class ManualAdam:
    """手写 Adam（**不用 torch.optim**）。

    原因：本机 torch 2.6.0+cpu 的 torch.optim 会经 torch._compile 触发 torch._dynamo，
    而 torch._dynamo -> sympy -> mpmath 缺失（本环境无外网、无法 pip 安装）。
    手写参数更新完全绕开该路径，实测 autograd 与 conv2d 反向均正常。
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, wd=0.0):
        self.params = [p for p in params if p.requires_grad]
        self.lr, self.eps, self.wd = lr, eps, wd
        self.b1, self.b2 = betas
        self.m = [__import__("torch").zeros_like(p) for p in self.params]
        self.v = [__import__("torch").zeros_like(p) for p in self.params]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad = None

    def step(self):
        import torch
        self.t += 1
        b1t = 1.0 - self.b1 ** self.t
        b2t = 1.0 - self.b2 ** self.t
        with torch.no_grad():
            for k, p in enumerate(self.params):
                if p.grad is None:
                    continue
                g = p.grad
                if self.wd > 0:
                    g = g + self.wd * p
                self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
                self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * (g * g)
                p -= self.lr * (self.m[k] / b1t) / ((self.v[k] / b2t).sqrt() + self.eps)


class MLPNet:
    """轻量 MLP 包装（torch）。"""

    def __init__(self, d_in, n_cls, hidden=(64, 32), p_drop=0.3, seed=0,
                 epochs=400, lr=3e-3, wd=1e-3, bs=32, patience=60):
        self.d_in = int(d_in)
        self.n_cls = int(n_cls)
        self.hidden = tuple(hidden)
        self.p_drop = float(p_drop)
        self.seed = int(seed)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.wd = float(wd)
        self.bs = int(bs)
        self.patience = int(patience)
        self.net = None
        self.mu = None
        self.sd = None

    def _build(self):
        torch = _torch()
        import torch.nn as nn
        layers, prev = [], self.d_in
        for h in self.hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(self.p_drop)]
            prev = h
        layers += [nn.Linear(prev, self.n_cls)]
        return nn.Sequential(*layers)

    def fit(self, X, y, X_val=None, y_val=None):
        torch = _torch()
        import torch.nn as nn
        torch.manual_seed(self.seed)
        X = np.asarray(X, np.float64)
        y = np.asarray(y, int)
        self.mu, self.sd = zscore_fit(X)
        Xs = zscore_apply(X, self.mu, self.sd).astype(np.float32)
        if X_val is not None:
            Xv = zscore_apply(X_val, self.mu, self.sd).astype(np.float32)
            yv = np.asarray(y_val, int)
        net = self._build()
        opt = ManualAdam(net.parameters(), lr=self.lr, wd=self.wd)
        cnt = np.bincount(y, minlength=self.n_cls).astype(np.float32)
        cw = len(y) / (self.n_cls * np.maximum(cnt, 1.0))
        lossf = nn.CrossEntropyLoss(weight=torch.tensor(cw))
        Xt = torch.tensor(Xs)
        yt = torch.tensor(y, dtype=torch.long)
        n = Xs.shape[0]
        rng = np.random.default_rng(self.seed)
        best, best_state, bad = -1.0, None, 0
        for ep in range(self.epochs):
            net.train()
            order = rng.permutation(n)
            for s in range(0, n, self.bs):
                idx = order[s: s + self.bs]
                opt.zero_grad()
                loss = lossf(net(Xt[idx]), yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            if X_val is not None:
                net.eval()
                with torch.no_grad():
                    pred = net(torch.tensor(Xv)).argmax(dim=1).numpy()
                score = float((pred == yv).mean())
                if score > best + 1e-6:
                    best, bad = score, 0
                    best_state = {k: v.clone() for k, v in net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
        if best_state is not None:
            net.load_state_dict(best_state)
        self.net = net
        return self

    def predict_proba(self, X):
        torch = _torch()
        Xs = zscore_apply(X, self.mu, self.sd).astype(np.float32)
        self.net.eval()
        with torch.no_grad():
            logit = self.net(torch.tensor(Xs))
            p = torch.softmax(logit, dim=1).numpy()
        return p


def predict_proba_mlp(model, X):
    return model.predict_proba(X)


# ================================================================ 交叉验证切分
def stratified_folds(y, k=5, seed=0):
    """返回 list of (train_idx, test_idx)，分层抽样。"""
    y = np.asarray(y, int)
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for j, ii in enumerate(idx):
            folds[j % k].append(ii)
    out = []
    all_idx = np.arange(y.size)
    for j in range(k):
        te = np.array(sorted(folds[j]), int)
        tr = np.setdiff1d(all_idx, te)
        out.append((tr, te))
    return out


# ================================================================ 早退曲线
def early_exit_curve(proba_t, proba_s, y, taus, deltas, n_cls=None):
    """给定暂态 proba 与稳态 proba，计算 (τ,δ) 网格下的覆盖率与准确率。

    proba_t : (n, C) 暂态模型 out-of-fold 概率
    proba_s : (n, C) 稳态模型 out-of-fold 概率（作为 fallback）
    y       : (n,) 真类
    返回 list of dict（每行一个 (τ,δ) 组合）
    """
    y = np.asarray(y, int)
    pt = np.asarray(proba_t, np.float64)
    ps = np.asarray(proba_s, np.float64)
    n = y.size
    top1 = pt.argmax(axis=1)
    srt = np.sort(pt, axis=1)
    p1 = srt[:, -1]
    p2 = srt[:, -2] if srt.shape[1] > 1 else np.zeros(n)
    margin = p1 - p2
    pred_s = ps.argmax(axis=1)
    rows = []
    for tau in taus:
        for delta in deltas:
            go = (p1 >= tau) & (margin >= delta)
            cov = float(go.mean())
            if go.any():
                acc_cov = float((top1[go] == y[go]).mean())
            else:
                acc_cov = 0.0
            final = np.where(go, top1, pred_s)
            acc_all = float((final == y).mean())
            rows.append({"tau": float(tau), "delta": float(delta),
                         "coverage": cov, "n_early": int(go.sum()),
                         "acc_covered": acc_cov, "acc_final": acc_all})
    return rows


def per_class_exit_table(proba_t, proba_s, y, tau, delta, labels):
    """每类在给定门限下的早退率与早退正确率，用于判断「哪些类适合早退」。"""
    y = np.asarray(y, int)
    pt = np.asarray(proba_t, np.float64)
    srt = np.sort(pt, axis=1)
    p1 = srt[:, -1]
    p2 = srt[:, -2] if srt.shape[1] > 1 else np.zeros(len(y))
    go = (p1 >= tau) & ((p1 - p2) >= delta)
    top1 = pt.argmax(axis=1)
    out = {}
    for c, name in enumerate(labels):
        m = y == c
        if not m.any():
            continue
        mc = m & go
        out[name] = {
            "n": int(m.sum()),
            "n_early": int(mc.sum()),
            "early_rate": float(mc.sum() / max(m.sum(), 1)),
            "early_acc": float((top1[mc] == y[mc]).mean()) if mc.any() else 0.0,
            "base_acc": float((top1[m] == y[m]).mean()),
        }
    return out


# ================================================================ 时延
def latency_ms(fn, n_rep=200, warmup=20, batch=1):
    """测量单次调用的真实耗时（ms/样本）。fn() 不带参数，返回任意。"""
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(n_rep):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / n_rep / max(batch, 1)