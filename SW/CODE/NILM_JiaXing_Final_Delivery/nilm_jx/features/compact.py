# -*- coding: utf-8 -*-
"""轻量紧凑特征（资源受限边端算法）。

- `compact_features(v, i)`：21 维低资源候选特征（原 104 → 21），不含 6400 点 FFT/STFT/小波/Hilbert；
  主模型在各数据集上取 Fisher Top-16 作为分类输入。
- `phase_features(v, i)`：27 维“含谐波相位”扩展特征 = 21 维紧凑特征 + 6 个低资源扩展量
  （h2_cos, h3_cos, h3_sin, h5_sin, vi_minor, vi_aspect），用于：
    * 20 维含谐波相位备选模型（Fisher Top-20）对比；
    * 主方案 16 维分类器 + 20 维相位守门（开放集拒识）联合决策。
  谐波相位只来自已有 128 点整周期 DFT 的复相位，不增加 FFT/内存开销；V-I 短轴/纵横比来自已有 2×2 协方差。

所有特征与 `steady.window_features` 对应列同口径（float64），供离线预测、训练与 C 静态实现参考。
"""
from __future__ import annotations

import numpy as np

from .. import config as C
from ..utils import signal as S
from . import spectro as SP

COMPACT_FEATURE_NAMES = [
    "logQ", "pf", "abs_pf", "q_over_s", "form_i",
    "h3_ratio", "h5_ratio", "h7_ratio", "h9_ratio", "h11_ratio", "h13_ratio", "h15_ratio",
    "thd_i",
    "zero_frac", "halfwave", "conduction_angle",
    "vi_major", "vi_q1", "vi_q2", "vi_q3", "vi_q4",
]
PHASE_EXTRA_FEATURES = ["h2_cos", "h3_cos", "h3_sin", "h5_sin", "vi_minor", "vi_aspect"]
PHASE_FEATURE_NAMES = COMPACT_FEATURE_NAMES + PHASE_EXTRA_FEATURES
COMPACT_INDEX = {n: k for k, n in enumerate(COMPACT_FEATURE_NAMES)}
PHASE_INDEX = {n: k for k, n in enumerate(PHASE_FEATURE_NAMES)}


def _extract_27(v: np.ndarray, i: np.ndarray, fs: int = C.FS) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    i = np.asarray(i, dtype=np.float64)
    n = min(v.size, i.size)
    v, i = v[:n], i[:n]
    out = np.zeros(len(PHASE_FEATURE_NAMES), dtype=np.float64)
    if n <= 0:
        return out
    # 先清理非有限值，避免 NaN/Inf 在均值/DFT 中扩散并产生 RuntimeWarning；
    # C 端对非有限输入严格拒绝，Python 参考实现保持输出有限且成对一致（正常有限输入不受影响）。
    v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    i = np.nan_to_num(i, nan=0.0, posinf=0.0, neginf=0.0)
    Vrms = S.rms(v)
    Irms = S.rms(i)
    P = float(np.mean(v * i))
    S_ = float(Vrms * Irms)
    Q = float(np.sqrt(max(S_ * S_ - P * P, 0.0)))
    pf = float(P / S_) if S_ > 1e-9 else 0.0
    vc = v - v.mean()
    ic = i - i.mean()
    i_abs = np.abs(ic)
    i_peak = float(i_abs.max()) if n else 0.0

    out[COMPACT_INDEX["logQ"]] = float(np.log10(abs(Q) + 0.1))
    out[COMPACT_INDEX["pf"]] = pf
    out[COMPACT_INDEX["abs_pf"]] = abs(pf)
    out[COMPACT_INDEX["q_over_s"]] = float(abs(Q) / (S_ + 1e-12))
    out[COMPACT_INDEX["form_i"]] = float(Irms / (i_abs.mean() + 1e-12)) if n else 0.0

    ca = SP.cycle_average(vc, ic)
    if ca["ok"]:
        avg_ic = np.asarray(ca["ic"], dtype=np.float64)
        amps, phases = SP._dft_single_cycle(avg_ic, 15)
        a1 = max(float(amps[0]), 1e-12)
        for k in (3, 5, 7, 9, 11, 13, 15):
            out[COMPACT_INDEX[f"h{k}_ratio"]] = float(amps[k - 1] / a1)
        out[COMPACT_INDEX["thd_i"]] = float(np.sqrt(np.sum(amps[1:] ** 2)) / a1)
        mxa = float(np.abs(avg_ic).max()) + 1e-12
        out[COMPACT_INDEX["conduction_angle"]] = float(np.mean(np.abs(avg_ic) > 0.1 * mxa))
        # 半波不对称度：整周期平均电流按基波半周期（SPC/2=64 点）移位后相加，
        # 0=完全半波对称（仅奇次谐波），>0=含偶次谐波/半波不对称（与窗长无关）。
        m_half = avg_ic.size // 2
        out[COMPACT_INDEX["halfwave"]] = float(
            np.mean(np.abs(avg_ic[:m_half] + avg_ic[m_half:2 * m_half])) / (S.rms(ic) + 1e-12))
        # 谐波相位（相对基波时移不变定义，与 spectro.harmonic_feats 一致）
        for k in (2, 3, 5):
            dphi = float(phases[k - 1] - k * phases[0])
            if k == 2:
                out[PHASE_INDEX["h2_cos"]] = float(np.cos(dphi))
            elif k == 3:
                out[PHASE_INDEX["h3_cos"]] = float(np.cos(dphi))
                out[PHASE_INDEX["h3_sin"]] = float(np.sin(dphi))
            elif k == 5:
                out[PHASE_INDEX["h5_sin"]] = float(np.sin(dphi))
    else:
        out[COMPACT_INDEX["conduction_angle"]] = 0.0

    if n:
        out[COMPACT_INDEX["zero_frac"]] = float(
            np.mean(i_abs < 0.02 * (i_peak + 1e-12)))
    if n >= 16:
        g = S.vi_geometry(ic / (S.rms(ic) + 1e-12), vc / (S.rms(vc) + 1e-12))
        out[COMPACT_INDEX["vi_major"]] = float(g["vi_major"])
        out[COMPACT_INDEX["vi_q1"]] = float(g["q1"])
        out[COMPACT_INDEX["vi_q2"]] = float(g["q2"])
        out[COMPACT_INDEX["vi_q3"]] = float(g["q3"])
        out[COMPACT_INDEX["vi_q4"]] = float(g["q4"])
        out[PHASE_INDEX["vi_minor"]] = float(g["vi_minor"])
        out[PHASE_INDEX["vi_aspect"]] = float(g["vi_aspect"])
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(out, -1e6, 1e6)


def compact_features(v: np.ndarray, i: np.ndarray, fs: int = C.FS) -> np.ndarray:
    """21 维低资源紧凑特征（float64，顺序 = COMPACT_FEATURE_NAMES）。"""
    return _extract_27(v, i, fs)[:len(COMPACT_FEATURE_NAMES)]


def phase_features(v: np.ndarray, i: np.ndarray, fs: int = C.FS) -> np.ndarray:
    """27 维含谐波相位扩展特征（顺序 = PHASE_FEATURE_NAMES；前 21 维与 compact_features 完全一致）。"""
    return _extract_27(v, i, fs)
