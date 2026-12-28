# -*- coding: utf-8 -*-
"""模型基类 + 标准化 + 通用工具（纯 numpy/torch）。

统一接口（T2/T3/T4 共用，务必保持向后兼容）
----------------------------------------
class BaseClassifier:
    fit(X, y, Xw=None)      -> self         # Xw: 可选波形张量 (n,C,L) 供 1D-CNN
    predict(X, Xw=None)     -> (n,) 类别名
    predict_proba(X, Xw=None) -> (n,K) 概率（列顺序 == self.classes_）
    score(X, y, Xw=None)    -> 准确率
    save(path) / load(path) -> 落盘为单个 npz（含类名、classes_、标准化器、模型参数）
    classes_                : (K,) 类别名数组
    n_features_             : 输入特征维数

约定
----
* 子类只需实现 _fit(X, y_enc)、_predict_proba(X) 与 _state()/_load_state(d)。
* y 可以是字符串或整数；本基类统一做 label encoding，对外始终输出原始类别名。
* 需要标准化的模型设 scale=True：**在 fit 内部**拟合 StandardScaler（只用训练折），
  避免 CV 泄漏；线上推理时复用同一个 scaler_。
* 所有模型均可用默认参数无参构造，因此 load_model(path) 能重建。
"""
from __future__ import annotations

import numpy as np


# ============================================================ 工具

def as_2d(X):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    if X.ndim != 2:
        raise ValueError(f"期望二维特征矩阵，收到 shape={X.shape}")
    return X


def encode_labels(y):
    """-> (classes(K,), y_enc(n,) int64)"""
    y = np.asarray(y)
    classes = np.unique(y.astype(str))
    idx = {c: i for i, c in enumerate(classes)}
    y_enc = np.asarray([idx[str(v)] for v in y], dtype=np.int64)
    return classes.astype(str), y_enc


def normalize_proba(P):
    P = np.asarray(P, dtype=np.float64)
    P = np.clip(P, 0.0, None)
    s = P.sum(axis=1, keepdims=True)
    bad = (s <= 0).ravel()
    P = P / np.where(s > 0, s, 1.0)
    if bad.any():
        P[bad] = 1.0 / P.shape[1]
    return P


def accuracy_score(y_true, y_pred):
    y_true = np.asarray(y_true).astype(str)
    y_pred = np.asarray(y_pred).astype(str)
    return float((y_true == y_pred).mean()) if y_true.size else 0.0


# ============================================================ 标准化

class StandardScaler:
    """z-score 标准化（自实现，模型内部使用；也可单独复用）。"""

    def __init__(self, with_mean: bool = True, with_std: bool = True, eps: float = 1e-8):
        self.with_mean = bool(with_mean)
        self.with_std = bool(with_std)
        self.eps = float(eps)
        self.mean_ = None
        self.scale_ = None

    def fit(self, X, y=None):
        X = as_2d(X)
        self.mean_ = X.mean(axis=0) if self.with_mean else np.zeros(X.shape[1])
        sd = X.std(axis=0) if self.with_std else np.ones(X.shape[1])
        self.scale_ = np.where(sd < self.eps, 1.0, sd)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = as_2d(X)
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        Z = as_2d(Z)
        return Z * self.scale_ + self.mean_

    def save(self, path):
        np.savez_compressed(path, mean_=self.mean_, scale_=self.scale_,
                            flags=np.array([self.with_mean, self.with_std, self.eps]))
        return path

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=True) as z:
            obj = cls(bool(z["flags"][0]), bool(z["flags"][1]), float(z["flags"][2]))
            obj.mean_ = z["mean_"]
            obj.scale_ = z["scale_"]
        return obj


# ============================================================ 手写优化器
# 说明：本机 torch.optim.Optimizer 初始化会触发 torch._dynamo -> sympy，而该环境
# 的 sympy 缺少 mpmath 依赖，故不使用 torch.optim，改为手写 Adam 参数更新。

def torch_manual_adam(params, grads, state, lr: float = 1e-3, beta1: float = 0.9,
                      beta2: float = 0.999, eps: float = 1e-8,
                      weight_decay: float = 0.0):
    """就地执行一步 Adam 更新。

    params : list[torch.nn.Parameter]
    grads  : 与 params 对齐的梯度（None 表示该参数无梯度）
    state  : dict，保存 m/v/t，跨步复用
    """
    import torch
    m = state.setdefault("m", [torch.zeros_like(p) for p in params])
    v = state.setdefault("v", [torch.zeros_like(p) for p in params])
    state["t"] = int(state.get("t", 0)) + 1
    t = state["t"]
    with torch.no_grad():
        for k, p in enumerate(params):
            g = grads[k]
            if g is None:
                continue
            if weight_decay > 0:
                g = g + weight_decay * p
            m[k].mul_(beta1).add_(g, alpha=1.0 - beta1)
            v[k].mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
            mhat = m[k] / (1.0 - beta1 ** t)
            vhat = v[k] / (1.0 - beta2 ** t)
            p.add_(mhat / (vhat.sqrt() + eps), alpha=-lr)


# ============================================================ 基类

MODEL_REGISTRY = {}


class BaseClassifier:
    """所有分类器的统一父类（接口说明见模块 docstring）。"""

    name = "base"

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        MODEL_REGISTRY[cls.__name__] = cls

    def __init__(self, scale: bool = True):
        self.scale = bool(scale)
        self.scaler_ = None
        self.classes_ = None
        self.n_features_ = None
        self.n_classes_ = None

    # ---------------- 子类实现
    def _fit(self, X, y_enc):
        raise NotImplementedError

    def _predict_proba(self, X):
        raise NotImplementedError

    def _state(self):
        """返回 dict[str, ndarray]，供 save()。"""
        return {}

    def _load_state(self, d):
        pass

    # ---------------- 预处理
    def _prep_fit(self, X):
        X = as_2d(X)
        self.n_features_ = X.shape[1]
        if self.scale:
            self.scaler_ = StandardScaler().fit(X)
            return self.scaler_.transform(X)
        self.scaler_ = None
        return X

    def _prep(self, X):
        X = as_2d(X)
        if self.n_features_ is not None and X.shape[1] != self.n_features_:
            raise ValueError(f"特征维数不匹配: 训练 {self.n_features_} vs 输入 {X.shape[1]}")
        return self.scaler_.transform(X) if self.scaler_ is not None else X

    # ---------------- 公共接口
    def fit(self, X, y, Xw=None):
        self.classes_, y_enc = encode_labels(y)
        self.n_classes_ = int(self.classes_.size)
        self._fit(self._prep_fit(X), y_enc)
        return self

    def predict_proba(self, X, Xw=None):
        P = self._predict_proba(self._prep(X))
        return normalize_proba(P)

    def predict(self, X, Xw=None):
        P = self.predict_proba(X, Xw=Xw)
        return self.classes_[np.argmax(P, axis=1)]

    def score(self, X, y, Xw=None):
        return accuracy_score(y, self.predict(X, Xw=Xw))

    # ---------------- 落盘
    def save(self, path):
        d = {"__class__": np.asarray(self.__class__.__name__),
             "classes_": np.asarray(self.classes_, dtype=str),
             "n_features_": np.asarray([self.n_features_ or 0]),
             "scale": np.asarray([bool(self.scale)])}
        if self.scaler_ is not None:
            d["scaler_mean_"] = self.scaler_.mean_
            d["scaler_scale_"] = self.scaler_.scale_
        d.update(self._state())
        np.savez_compressed(path, **d)
        return path

    def load(self, path):
        with np.load(path, allow_pickle=True) as z:
            d = {k: z[k] for k in z.keys()}
        self.classes_ = np.asarray([str(x) for x in d["classes_"].tolist()])
        self.n_classes_ = int(self.classes_.size)
        self.n_features_ = int(d["n_features_"][0])
        self.scale = bool(d["scale"][0])
        if "scaler_mean_" in d:
            self.scaler_ = StandardScaler()
            self.scaler_.mean_ = d["scaler_mean_"]
            self.scaler_.scale_ = d["scaler_scale_"]
        self._load_state(d)
        return self


def load_model(path):
    """从 npz 重建任意已注册模型（类名写在文件里）。"""
    with np.load(path, allow_pickle=True) as z:
        name = str(z["__class__"])
    cls = MODEL_REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"未知模型类 {name}; 已注册: {sorted(MODEL_REGISTRY)}")
    return cls().load(path)
