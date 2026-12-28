# -*- coding: utf-8 -*-
"""方法D：波形合成近似（会议 A+ 方法：互相关对齐 + 幅值归一化 + PEF 相位修正）。

原理
----
把每个单负载的【实测整周期电流波形】当作模板，按三步合成多负载电流：
  1) 互相关对齐：把模板基波与目标电压基波做循环互相关，取使相关最大的循环移位 τ_k
     （消除不同采集批次的采样相位偏差）；
  2) 幅值归一化：模板除以自身工作点电流（a_k = 1 对应 P_ref_k），合成电流
     i_syn(θ) = Σ_k a_k · i_k(θ − τ_k)；
  3) PEF 相位修正：把每个模板电流旋转到【目标相电压基波】参考系（保留各自 PF 角），
     使不同负荷的功率因数在叠加时不被抵消。
幅值系数 a_k 用非负最小二乘（投影梯度）拟合实测整周期波形得到——这就是
"快速近似分解"：只需 1 个周期波形 + 少量乘法，端侧算力极低。

评估（与实测多负载波形对比）：
  * 功率误差（W / %）与电量误差
  * THD 误差（百分点）
  * V-I 轨迹几何量差（signal.vi_geometry：面积/长短轴/长宽比/闭合度/对称度）
  * 逐类幅值 -> 支路功率 -> 与支路真值的逐秒/电量误差
  * 耗时（每窗微秒级）
"""
from __future__ import annotations

import time
import numpy as np

from .. import config as C
from ..utils import signal as S
from . import prior_library, circuit_prior, N_HARM, class_templates

N_OUT = C.SPC          # 128 点整周期


# ================================================================ 模板

def _harmonic_vec(cyc: np.ndarray, n_harm: int = N_HARM):
    """128 点整周期波形 -> 1..n_harm 复相量（RMS，标准约定）。"""
    x = np.asarray(cyc, float)
    n = x.size
    X = np.fft.rfft(x - x.mean())
    out = np.zeros(n_harm, np.complex128)
    for h in range(1, n_harm + 1):
        out[h - 1] = X[h] * 2.0 / n / np.sqrt(2.0)   # RMS
    return out


def _cycle_from_harm(ph: np.ndarray, n_out: int = N_OUT):
    """1..H 复相量 -> n_out 点整周期波形（与 _harmonic_vec 互逆）。"""
    ph = np.asarray(ph, np.complex128)
    H = ph.size
    X = np.zeros(n_out // 2 + 1, np.complex128)
    X[1:H + 1] = ph * n_out * np.sqrt(2.0) / 2.0
    return np.fft.irfft(X, n_out)


def build_templates(n_harm: int = N_HARM, n_out: int = N_OUT):
    """从先验库构造每类的整周期模板（电压/电流，已 PEF 对齐到自身电压）。

    返回 {cls: {"v": (n_out,), "i": (n_out,), "ifp": (n_harm,), "Pref": W}}
    """
    arr, meta = prior_library()
    labels = [str(x) for x in arr["labels"]]
    fp = np.asarray(arr["fp"], np.complex128)[:, :n_harm]
    Pref = np.array([float(meta["agg"][l]["P"]) for l in labels])
    out = {}
    for k, lab in enumerate(labels):
        i_cyc = _cycle_from_harm(fp[k], n_out)
        # 归一化：模板 = 单位工作点电流（幅值 1 对应 Pref_k）
        nrm = np.sqrt(np.mean(i_cyc ** 2)) + 1e-12
        i_cyc = i_cyc / nrm
        v_cyc = np.sqrt(2.0) * 233.0 * np.cos(2 * np.pi * np.arange(n_out) / n_out)
        out[lab] = {"v": v_cyc, "i": i_cyc, "ifp": fp[k], "Pref": float(Pref[k]),
                    "irms_ref": float(nrm)}
    return out


# ================================================================ 对齐 / 拟合

def align_lag(template_cyc: np.ndarray, target_fund_cos: np.ndarray):
    """循环互相关求模板相对目标基波的移位（采样点，整数）。

    template_cyc: (n,) 模板电流波形；target_fund_cos: (n,) 目标电压基波（cos 参考）。
    返回使 |corr| 最大的移位 tau。
    """
    n = template_cyc.size
    t = template_cyc - template_cyc.mean()
    t = t / (np.linalg.norm(t) + 1e-12)
    r = target_fund_cos / (np.linalg.norm(target_fund_cos) + 1e-12)
    cc = np.fft.irfft(np.fft.rfft(t) * np.conj(np.fft.rfft(r)), n)
    return int(np.argmax(cc))


def nnls_pg(D, x, n_iter: int = 200, tol: float = 1e-10):
    """非负最小二乘（投影梯度）：min ||D a - x||^2, a >= 0。D(m,K) x(m,)"""
    D = np.asarray(D, float)
    x = np.asarray(x, float)
    K = D.shape[1]
    L = float(np.linalg.norm(D, 2) ** 2) + 1e-12
    a = np.ones(K) * 1e-3
    for _ in range(n_iter):
        g = D.T @ (D @ a - x)
        a_new = np.maximum(a - g / L, 0.0)
        if np.linalg.norm(a_new - a) < tol * (np.linalg.norm(a) + 1e-12):
            a = a_new
            break
        a = a_new
    return a


# ================================================================ 主流程

def run(feat: dict, priors=None, circuit=None, n_harm: int = N_HARM,
        n_out: int = N_OUT, sub_sample: int = 1, conserve: bool = True,
        verbose: bool = True):
    """波形合成近似分解。

    对每一相、每个 1 s 窗：
      1) 由 15 次谐波重构实测整周期电流波形 x(θ)（PEF 参考系，电压为 √2·Vrms·cosθ）；
      2) 把该相字典里各类模板按 align_lag 对齐后拼成字典矩阵；
      3) nnls_pg 求幅值 a_k -> 功率 P_k = a_k * P_ref_k；
      4) 合成波形 i_syn，与 x 比较功率/THD/V-I 几何量。
    返回 P_hat(n,6)、波形对比表、耗时。
    """
    t0 = time.time()
    arr, meta = prior_library()
    if circuit is None:
        circuit = circuit_prior()
    labels_all = [str(x) for x in arr["labels"]]
    lab_idx = {l: i for i, l in enumerate(labels_all)}
    tmpl = build_templates(n_harm=n_harm, n_out=n_out)
    H = np.asarray(feat["H"], np.complex128)[:, :, :n_harm]
    Vrms = np.asarray(feat["Vrms"], float)
    P_ph = np.asarray(feat["P_ph"], float)
    n = H.shape[0]
    P_class = np.zeros((n, len(labels_all)))
    rows, lags = [], {}
    theta = 2 * np.pi * np.arange(n_out) / n_out
    ref_cos = np.cos(theta)
    resid = np.zeros((n, 3))
    for pi, phase in enumerate(("U", "V", "W")):
        brs = {1, 2} if phase == "U" else ({3, 4} if phase == "V" else {5, 6})
        labs = [l for l in labels_all if circuit.get(l, 0) in brs]
        if not labs:
            continue
        # ---- 1)+3) 模板互相关对齐 + PEF 相位修正（每相只做一次）
        Dc = np.zeros((n_out, len(labs)))
        for j, lab in enumerate(labs):
            it = tmpl[lab]["i"].copy()
            it = it / (np.sqrt(np.mean(it ** 2)) + 1e-12)     # 幅值归一化（单位 RMS）
            tau = align_lag(it, ref_cos)                       # 互相关对齐
            Dc[:, j] = np.roll(it, tau)
            lags[f"{phase}:{lab}"] = int(tau)
        L = float(np.linalg.norm(Dc, 2) ** 2) + 1e-12
        # ---- 2) 实测整周期电流波形（PEF 参考系），批量构造 X(n_out, n)
        idxs = np.arange(0, n, max(1, sub_sample))
        Xm = np.zeros((n_out, idxs.size))
        for c, i in enumerate(idxs):
            if np.any(np.abs(H[i, pi]) > 1e-9):
                Xm[:, c] = _cycle_from_harm(H[i, pi], n_out)
        # ---- 4) 批量非负最小二乘（投影梯度）
        A = np.full((len(labs), idxs.size), 1e-3)
        for _ in range(150):
            G = Dc.T @ (Dc @ A - Xm)
            A_new = np.maximum(A - G / L, 0.0)
            if np.linalg.norm(A_new - A) < 1e-9 * (np.linalg.norm(A) + 1e-12):
                A = A_new
                break
            A = A_new
        Isyn = Dc @ A
        # ---- 5) 幅值 -> 有功（Vrms*I*PF），可选按实测相功率守恒
        ph_ang = np.array([np.angle(tmpl[l]["ifp"][0]) for l in labs])
        Pk_all = Vrms[idxs, pi][None, :] * A * np.cos(ph_ang)[:, None]
        Pk_all = np.maximum(Pk_all, 0.0)
        if conserve:
            tot = Pk_all.sum(axis=0)[None, :]
            scale = np.where(tot > 1e-9, P_ph[idxs, pi][None, :] / np.maximum(tot, 1e-12), 0.0)
            Pk_all = Pk_all * scale
        for j, lab in enumerate(labs):
            P_class[idxs, lab_idx[lab]] += Pk_all[j]
        # ---- 6) 波形指标（抽样 12 个窗口）
        v_i = np.sqrt(2.0) * Vrms[idxs, pi][None, :] * ref_cos[:, None]
        Pme = (v_i * Xm).mean(axis=0)
        Psy = (v_i * Isyn).mean(axis=0)
        num = np.linalg.norm(Xm - Isyn, axis=0)
        den = np.linalg.norm(Xm, axis=0) + 1e-12
        resid[idxs, pi] = num / den
        step = max(1, idxs.size // 12)
        for c in range(0, idxs.size, step):
            i = int(idxs[c])
            x = Xm[:, c]; v = v_i[:, c]; syn = Isyn[:, c]
            gp = S.vi_geometry(x, v)
            gs = S.vi_geometry(syn, v)
            rows.append({
                "t_idx": i, "phase": phase,
                "P_meas_w": float(Pme[c]), "P_syn_w": float(Psy[c]),
                "P_err_pct": float((Psy[c] - Pme[c]) / max(abs(Pme[c]), 1.0) * 100),
                "thd_meas": S.thd(np.abs(_harmonic_vec(x, n_harm))),
                "thd_syn": S.thd(np.abs(_harmonic_vec(syn, n_harm))),
                "vi_area_err": gs["vi_area"] - gp["vi_area"],
                "vi_major_err": gs["vi_major"] - gp["vi_major"],
                "vi_minor_err": gs["vi_minor"] - gp["vi_minor"],
                "vi_aspect_err": gs["vi_aspect"] - gp["vi_aspect"],
                "vi_length_rel": (gs["vi_length"] - gp["vi_length"]) /
                                 max(gp["vi_length"], 1e-12),
                "vi_closure_err": gs["vi_closure"] - gp["vi_closure"],
                "vi_symmetry_err": gs["vi_symmetry"] - gp["vi_symmetry"],
                "waveform_rel_resid": float(num[c] / den[c]),
                "n_act": int((A[:, c] > 1e-3).sum()),
            })
    P_hat = np.zeros((n, 6))
    for lab in labels_all:
        br = circuit.get(lab)
        if br:
            P_hat[:, br - 1] += P_class[:, lab_idx[lab]]
    runtime = time.time() - t0
    if verbose:
        print("  [D] 波形合成: n=%d 相=3 耗时 %.2fs，平均波形相对残差 %.3f" % (
            n, runtime, float(resid.mean())))
    return {"P_hat": P_hat, "P_class": P_class, "labels": labels_all, "rows": rows,
            "resid": resid, "runtime_s": runtime, "n_out": n_out, "sub_sample": sub_sample,
            "lags": lags}
