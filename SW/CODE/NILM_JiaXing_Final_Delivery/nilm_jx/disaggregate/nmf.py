# -*- coding: utf-8 -*-
"""方法C：非负矩阵分解（NMF，乘性更新 Lee-Seung）。

原理
----
观测矩阵 X(n, F)：每 1 s 一行，列 = [P_bus, P_U, P_V, P_W, I_U(1..9), I_V(1..9), I_W(1..9)]
（全部非负：功率 W + 分相谐波电流幅值 A）。

X ≈ H W，H(n, K) 为时间系数（负荷贡献），W(K, F) 为基向量（负荷"特征剖面"）。
K = 6 对应 6 条支路；W 的初始值由【单负载先验】构造（每个分量 = 该支路主导类别的
功率/谐波剖面），从而把"分量 -> 支路"的置换在初始化时固定下来（避免 BSS 置换不确定性）。

分解功率：P_hat[:, k] = H[:, k] * W[k, 0]（0 列为 P_bus），并可选按比例缩放到 P_bus
（保持电量守恒）。

另有"随机初始化 + 置换匹配"对照（NMF-rnd），用于说明先验初始化的作用。
"""
from __future__ import annotations

import time
import numpy as np

from . import prior_library, circuit_prior, N_HARM


def build_matrix(feat: dict, n_harm: int = 9):
    """构造 NMF 观测矩阵 X(n, F) 与列名。"""
    P_ph = np.asarray(feat["P_ph"], float)
    H = np.asarray(feat["H"], np.complex128)[:, :, :n_harm]
    amps = np.abs(H)                                  # (n,3,n_harm)
    p_bus = P_ph.sum(axis=1, keepdims=True)
    cols = ["P_bus", "P_U", "P_V", "P_W"]
    X = [p_bus, P_ph[:, [0]], P_ph[:, [1]], P_ph[:, [2]]]
    for pi, ph in enumerate("UVW"):
        for h in range(n_harm):
            X.append(amps[:, pi, h: h + 1])
            cols.append(f"I{ph}{h+1}")
    X = np.concatenate(X, axis=1)
    X = np.maximum(X, 0.0)
    return X, cols, amps


def _prior_basis(cols, amps_mean, priors, circuit, n_harm=9):
    """用单负载先验构造 W 初值（K=6，分量 k <-> 支路 k+1）。"""
    arr, meta = prior_library()
    labels = [str(x) for x in arr["labels"]]
    fp = np.asarray(arr["fp"], np.complex128)
    W = np.zeros((6, len(cols)))
    for b in range(1, 7):
        # 该支路上的主导类别（先验功率最大者）
        cand = [i for i, l in enumerate(labels) if circuit.get(l, 0) == b]
        if not cand:
            continue
        best = max(cand, key=lambda i: float(meta["agg"][labels[i]]["P"]))
        lab = labels[best]
        P = float(meta["agg"][lab]["P"])
        ph = "U" if b in (1, 2) else ("V" if b in (3, 4) else "W")
        pi = "UVW".index(ph)
        W[b - 1, cols.index("P_bus")] = P
        W[b - 1, cols.index(f"P_{ph}")] = P
        for h in range(n_harm):
            key = f"I{ph}{h+1}"
            if key in cols:
                W[b - 1, cols.index(key)] = abs(fp[best, h])
    # 缩放成与 X 同量级
    scale = float(np.median(amps_mean[:, 0]) + 1e-9) / max(float(np.median(W[:, 4])), 1e-9)
    W *= max(scale, 1e-6)
    W = np.maximum(W, 1e-6)
    return W


def nmf_mu(X, W, n_iter=400, tol=1e-7, verbose=False):
    """乘性更新（Lee-Seung）求解 X ≈ H W，H(n,K) >= 0, W(K,F) >= 0。"""
    X = np.asarray(X, float)
    W = np.asarray(W, float).copy()
    n, F = X.shape
    K = W.shape[0]
    H = np.full((n, K), 1.0 / K)
    prev = np.inf
    for it in range(n_iter):
        # H <- H * (X W^T) / (H W W^T)
        num = X @ W.T
        den = H @ (W @ W.T) + 1e-12
        H *= num / den
        # W <- W * (H^T X) / (H^T H W)
        num = H.T @ X
        den = (H.T @ H) @ W + 1e-12
        W *= num / den
        if it % 20 == 0:
            err = float(np.linalg.norm(X - H @ W) / (np.linalg.norm(X) + 1e-12))
            if abs(prev - err) < tol:
                break
            prev = err
    err = float(np.linalg.norm(X - H @ W) / (np.linalg.norm(X) + 1e-12))
    return H, W, err, it + 1


def run(feat: dict, n_harm: int = 9, n_iter: int = 400, conserve: bool = True,
        random_init: bool = False, seed: int = 0, verbose: bool = True):
    """NMF 分解 -> P_hat(n,6)。"""
    t0 = time.time()
    X, cols, amps = build_matrix(feat, n_harm=n_harm)
    circuit = circuit_prior()
    p_bus = X[:, 0]
    if random_init:
        rng = np.random.default_rng(seed)
        scale = float(np.percentile(X.mean(axis=0), 50) + 1e-9)
        W0 = rng.random((6, X.shape[1])) * scale
    else:
        W0 = _prior_basis(cols, amps, None, circuit, n_harm=n_harm)
    H, W, err, n_it = nmf_mu(X, W0, n_iter=n_iter)
    # 分量功率（P_bus 列贡献）
    Pc = H * W[None, :, 0]                   # (n, K)
    if conserve:
        tot = Pc.sum(axis=1, keepdims=True)
        scale = np.where(tot > 1e-9, p_bus[:, None] / np.maximum(tot, 1e-12), 0.0)
        Pc = Pc * scale
    runtime = time.time() - t0
    if verbose:
        print("  [C] NMF K=6 F=%d it=%d 重建相对残差=%.3f 耗时 %.1fs" % (
            X.shape[1], n_it, err, runtime))
    return {"P_hat": Pc, "H": H, "W": W, "recon_err": err, "n_iter": n_it,
            "runtime_s": runtime, "cols": cols, "random_init": random_init}
