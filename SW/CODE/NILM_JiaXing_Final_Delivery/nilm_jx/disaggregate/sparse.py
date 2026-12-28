# -*- coding: utf-8 -*-
"""方法B：分相谐波相量稀疏编码（FISTA 自实现，L1 + 非负）。

原理
----
同相内各负荷电流在相量域【严格可加】：i_ph(t) = Σ_k i_k(t)，故 1..H 次谐波
电流相量满足 x_h(t) = Σ_k s_k(t) d_{h,k}，d_k 为第 k 类负荷的【谐波电流指纹】
（单位化，来自单负载片段，已旋转到该相电压基波参考系）。

对每个 1 s 时间窗、每一相求解
        min_s  0.5||x - D s||_2^2 + λ||s||_1     s.t. s >= 0
用 FISTA（Nesterov 加速近端梯度）实现，λ = lam_frac * ||D^H x||_inf。
各负荷功率 P_k = s_k * P_ref_k（P_ref_k 为指纹对应的工作点功率）。
为避免"跨相混叠"，字典按相组织：U 相只能用 1/2 号支路上的负荷，V 相 3/4 号，
W 相 5/6 号（电路先验来自单负载录制通道）。

输出 P_hat(n,6)：按电路先验把各类功率汇总到支路。
"""
from __future__ import annotations

import time
import numpy as np

from . import prior_library, circuit_prior, N_HARM


# ================================================================ 字典

def build_phase_dict(phase: str, priors=None, circuit=None, fp=None, n_harm: int = N_HARM):
    """构造某一相的谐波指纹字典。

    返回 (labels, Dc, Pref, nrm)：
        Dc  (K, n_harm) complex 单位化指纹
        Pref (K,) 工作点功率（W）
        nrm (K,)  列范数（用于把系数还原成物理幅值）
    """
    arr, meta = prior_library()
    labels_all = [str(x) for x in arr["labels"]]
    if circuit is None:
        circuit = circuit_prior()
    if fp is None:
        fp = np.asarray(arr["fp"], np.complex128)
    branches = {1, 2} if phase == "U" else ({3, 4} if phase == "V" else {5, 6})
    idx = [i for i, l in enumerate(labels_all) if circuit.get(l, 0) in branches]
    labels = [labels_all[i] for i in idx]
    D = fp[idx][:, :n_harm].copy()
    Pref = np.array([float(meta["agg"][l]["P"]) for l in labels])
    # 单位化（复向量 2-范数），保留 nrm 以便还原
    nrm = np.linalg.norm(D, axis=1)
    nrm = np.maximum(nrm, 1e-12)
    return labels, D / nrm[:, None], Pref, nrm


# ================================================================ FISTA

def _lipschitz(D):
    """谱范数平方（幂迭代，20 次足够）。"""
    v = np.random.default_rng(0).normal(size=D.shape[1])
    v /= np.linalg.norm(v) + 1e-12
    L = 1.0
    for _ in range(20):
        u = D.T @ (D @ v)
        L = float(np.linalg.norm(u))
        if L < 1e-12:
            return 1e-12
        v = u / L
    return max(L, 1e-12)


def fista_lasso(D, x, lam: float, n_iter: int = 300, nonneg: bool = True,
                tol: float = 1e-7, L=None):
    """FISTA 求解 min_s 0.5||x - D s||^2 + lam||s||_1  (s>=0 时退化为非负 Lasso)。

    D: (m,K) 实矩阵；x: (m,) 实向量。
    返回 (s, obj, n_iter_used)
    """
    m, K = D.shape
    if L is None:
        L = _lipschitz(D)
    s = np.zeros(K)
    z = s.copy()
    t = 1.0
    Dt = D.T
    for it in range(n_iter):
        g = Dt @ (D @ z - x)
        s_new = z - g / L
        # 近端算子：soft-threshold + 非负截断
        thr = lam / L
        s_new = np.sign(s_new) * np.maximum(np.abs(s_new) - thr, 0.0)
        if nonneg:
            s_new = np.maximum(s_new, 0.0)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        z = s_new + ((t - 1.0) / t_new) * (s_new - s)
        if np.linalg.norm(s_new - s) < tol * (np.linalg.norm(s) + 1e-12):
            s = s_new
            break
        s = s_new
        t = t_new
    obj = 0.5 * float(np.sum((x - D @ s) ** 2)) + lam * float(np.sum(np.abs(s)))
    return s, obj, it + 1


# ================================================================ 主流程

def _stack_complex(Dc, xc):
    """复方程 -> 实方程（实部/虚部堆叠）。Dc (K,h)，xc (h,)。返回 (m,K), (m,)"""
    D = np.concatenate([Dc.real.T, Dc.imag.T], axis=0)     # (2h, K)
    x = np.concatenate([xc.real, xc.imag], axis=0)
    return D, x


def fista_lasso_batch(D, X, lam_frac: float = 0.10, n_iter: int = 300,
                      nonneg: bool = True, tol: float = 1e-9):
    """批量 FISTA：对 X 的每一列独立求解 min_s 0.5||x-D s||^2 + lam||s||_1。

    D (m,K)；X (m,B)；lam 逐列取 lam_frac * ||D^T x_j||_inf（自适应）。
    返回 S (K,B)
    """
    m, K = D.shape
    B = X.shape[1]
    L = _lipschitz(D)
    DTX = D.T @ X
    lam = lam_frac * np.max(np.abs(DTX), axis=0)
    lam = np.maximum(lam, 1e-12)
    S = np.zeros((K, B))
    Z = S.copy()
    t = 1.0
    for it in range(n_iter):
        G = D.T @ (D @ Z) - DTX
        Sn = Z - G / L
        # 逐列 soft-threshold
        Sn = np.sign(Sn) * np.maximum(np.abs(Sn) - (lam / L)[None, :], 0.0)
        if nonneg:
            Sn = np.maximum(Sn, 0.0)
        tn = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        Z = Sn + ((t - 1.0) / tn) * (Sn - S)
        delta = np.linalg.norm(Sn - S)
        S = Sn
        t = tn
        if delta < tol * (np.linalg.norm(S) + 1e-12):
            break
    return S


def run(feat: dict, priors=None, circuit=None, lam_frac: float = 0.10,
        n_iter: int = 300, conserve: bool = True, use_harm: int = N_HARM,
        verbose: bool = True):
    """分相谐波稀疏编码分解。

    参数
    ----
    feat : build_phase_features 的返回（含 H(n,3,15), P_ph(n,3)）
    lam_frac : λ = lam_frac * ||D^H x||_inf
    conserve : True 时把各类功率按相比例缩放到实测相功率（保持电量守恒）

    返回 dict(P_hat(n,6), P_class(n,K_lab), labels, fit_resid, runtime_s, ...)
    """
    t0 = time.time()
    arr, meta = prior_library()
    if circuit is None:
        circuit = circuit_prior()
    H = np.asarray(feat["H"], np.complex128)[:, :, :use_harm]
    P_ph = np.asarray(feat["P_ph"], float)
    n = H.shape[0]
    all_labels = [str(x) for x in arr["labels"]]
    lab_idx = {l: i for i, l in enumerate(all_labels)}
    P_class = np.zeros((n, len(all_labels)))
    fit_resid = np.zeros((n, 3))
    nnz = np.zeros((n, 3), int)
    dicts = {}
    for pi, phase in enumerate(("U", "V", "W")):
        labels, Dc, Pref, nrm = build_phase_dict(phase, circuit=circuit, n_harm=use_harm)
        dicts[phase] = (labels, Dc, Pref, nrm)
        D, _ = _stack_complex(Dc, np.zeros(use_harm, np.complex128))
        # 批量构造实方程右端 X (2h, n)
        X = np.concatenate([H[:, pi, :].real.T, H[:, pi, :].imag.T], axis=0)
        S = fista_lasso_batch(D, X, lam_frac=lam_frac, n_iter=n_iter, nonneg=True)
        # 还原物理幅值 s_phys = s / nrm，功率 P_k = s_phys * Pref_k
        Pk_all = (S / nrm[:, None]) * Pref[:, None]          # (K, n)
        if conserve:
            tot = Pk_all.sum(axis=0)[None, :]
            sc = np.where(tot > 1e-9, P_ph[:, pi][None, :] / np.maximum(tot, 1e-12), 0.0)
            Pk_all = Pk_all * sc
        for k, lab in enumerate(labels):
            P_class[:, lab_idx[lab]] += Pk_all[k]
        # 拟合残差 / 非零数
        rec = Dc.T @ S                                       # (h, n)
        num = np.linalg.norm(H[:, pi, :].T - rec, axis=0)
        den = np.linalg.norm(H[:, pi, :].T, axis=0) + 1e-12
        fit_resid[:, pi] = num / den
        nnz[:, pi] = (S > 1e-9).sum(axis=0)
    P_hat = np.zeros((n, 6))
    for lab in all_labels:
        br = circuit.get(lab)
        if br:
            P_hat[:, br - 1] += P_class[:, lab_idx[lab]]
    runtime = time.time() - t0
    if verbose:
        print("  [B] 稀疏编码 n=%d 相=3 谐波<=%d 耗时 %.1fs，平均残差 %.3f，平均非零 %.2f" % (
            n, use_harm, runtime, float(fit_resid.mean()), float(nnz.mean())))
    return {"P_hat": P_hat, "P_class": P_class, "labels": all_labels,
            "fit_resid": fit_resid, "nnz_mean": float(nnz.mean()),
            "runtime_s": runtime, "lam_frac": lam_frac, "consume": conserve}
