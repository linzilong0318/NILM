# -*- coding: utf-8 -*-
"""稳态频谱 / 时频 / 波形形态特征原语（纯 numpy，无 scipy）。

模块分工
--------
* 本模块：给定一个**已经过稳态判据筛选、且已去直流**的窗内电压/电流数组，
  计算谐波、频带能量、小波频带、STFT、频谱形态、包络、波形形态、V-I 几何等
  "无量纲 / 幅值归一"的特征。
* features/steady.py：窗扫描、稳态判据、功率族特征、特征拼装与数据集构建。

归一化原则（关键）
------------------
所有形状类特征都对幅值做了归一，避免模型只学到"功率大小"：
  * 谐波幅值 -> 相对基波 h_k/h_1；相位 -> 相对基波的**时移不变**相位差
    dphi_k = angle(X_k) - k*angle(X_1)（再取 cos/sin）。
  * 频带 / 小波 / STFT 能量 -> 能量占比。
  * 包络 -> 相对 I_rms；V-I 几何 -> 用 I_rms、V_rms 双归一。
  * 频谱形态 -> 频率轴用 f/f_nyq 归一，幅度取能量分布。
唯一保留幅值量纲的特性是功率族（log10 压缩）与 logI，便于区分同类不同功率档，
是否使用由特征选择阶段决定。
"""
from __future__ import annotations

import numpy as np

from .. import config as C
from ..utils import signal as S

NYQ = C.FS / 2.0


def _f(x, default=0.0):
    """转 float 并把 nan/inf 变成 default。"""
    x = float(x)
    return x if np.isfinite(x) else float(default)


def skewness(x: np.ndarray) -> float:
    """三阶标准化矩（自实现，避免依赖 scipy）。"""
    x = np.asarray(x, dtype=np.float64)
    if x.size < 3:
        return 0.0
    m = x.mean()
    sd = x.std()
    if sd <= 1e-12:
        return 0.0
    return float(np.mean(((x - m) / sd) ** 3))


# ============================================================ 谐波（自实现 DFT）

def cycle_average(v: np.ndarray, i: np.ndarray, n_out: int = C.SPC):
    """用电压上升沿过零点切分，返回整周期平均波形与逐周期矩阵。

    返回 dict：
        ic/ vc      : (n_out,) 电流/电压平均周期波形
        i_mat/v_mat : (n_cyc, n_out) 逐周期矩阵
        n_cyc       : 周期数
        spc         : 实测每周波采样点数
        ok          : 是否成功切出周期
    """
    v = np.asarray(v, dtype=np.float64)
    i = np.asarray(i, dtype=np.float64)
    n = min(v.size, i.size)
    v, i = v[:n], i[:n]
    starts, spc = S.cycle_start_indices(v)
    if starts.size < 2:
        return {"ic": np.zeros(n_out), "vc": np.zeros(n_out),
                "i_mat": np.zeros((0, n_out)), "v_mat": np.zeros((0, n_out)),
                "n_cyc": 0, "spc": float(spc), "ok": False}
    im = S.resample_cycles(i, starts, spc, n_out)
    vm = S.resample_cycles(v, starts, spc, n_out)
    keep = np.abs(im).sum(axis=1) > 0
    im, vm = im[keep], vm[keep]
    if im.shape[0] < 1:
        return {"ic": np.zeros(n_out), "vc": np.zeros(n_out),
                "i_mat": np.zeros((0, n_out)), "v_mat": np.zeros((0, n_out)),
                "n_cyc": 0, "spc": float(spc), "ok": False}
    return {"ic": im.mean(axis=0), "vc": vm.mean(axis=0),
            "i_mat": im, "v_mat": vm, "n_cyc": int(im.shape[0]),
            "spc": float(spc), "ok": True}


def _dft_single_cycle(x: np.ndarray, n_harm: int):
    """单周期平均波形的整数谐波 DFT：返回 (amps, phases, x1_angle, xdc)。"""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    X = np.fft.rfft(x - x.mean())
    # 单边幅值：周期信号第 k 次谐波幅值 = 2|X_k|/N
    amps = np.zeros(n_harm)
    phases = np.zeros(n_harm)
    for k in range(1, n_harm + 1):
        if k < X.size:
            amps[k - 1] = 2.0 * np.abs(X[k]) / n
            phases[k - 1] = float(np.angle(X[k]))
    return amps, phases


def harmonic_feats(ic: np.ndarray, n_harm: int = 15):
    """电流谐波特征：相对基波幅值比 + 相对基波相位（cos/sin 表示）+ THD + 奇偶次比。

    相位使用**时移不变**定义 dphi_k = angle(X_k) - k*angle(X_1)，
    因此与窗的起止位置无关，可跨窗比较。
    """
    out = {}
    ic = np.asarray(ic, dtype=np.float64)
    if ic.size < 16:
        for k in range(2, n_harm + 1):
            out[f"h{k}_ratio"] = 0.0
            out[f"h{k}_cos"] = 0.0
            out[f"h{k}_sin"] = 0.0
        out["thd_i"] = 0.0
        out["odd_even"] = 0.0
        return out
    amps, phases = _dft_single_cycle(ic, n_harm)
    a1 = max(amps[0], 1e-12)
    for k in range(2, n_harm + 1):
        out[f"h{k}_ratio"] = _f(amps[k - 1] / a1)
        dphi = phases[k - 1] - k * phases[0]
        out[f"h{k}_cos"] = _f(np.cos(dphi))
        out[f"h{k}_sin"] = _f(np.sin(dphi))
    # THD（相对基波 RMS 比，0~1 量级）
    out["thd_i"] = _f(np.sqrt(np.sum(amps[1:] ** 2)) / a1)
    # 奇偶次比：奇次(3,5,...) / 偶次(2,4,...) 的能量比
    odd = amps[2::2]           # k=3,5,7,...
    even = amps[1::2]          # k=2,4,6,...
    out["odd_even"] = _f(np.sqrt(np.sum(odd ** 2)) / (np.sqrt(np.sum(even ** 2)) + 1e-12))
    return out


# ============================================================ 频带能量

DEFAULT_BANDS = [(0.0, 50.0), (50.0, 150.0), (150.0, 350.0),
                 (350.0, 750.0), (750.0, 1500.0), (1500.0, NYQ + 1.0)]


def band_feats(i: np.ndarray, bands=None, fs: int = C.FS):
    """整窗 FFT 频带能量占比（0-50/50-150/.../1500-Nyq）+ 谱熵。"""
    bands = bands or DEFAULT_BANDS
    f, a = S.spectrum(i, fs=fs)
    out = {}
    if a.size < 4:
        for k in range(len(bands)):
            out[f"band{k + 1}"] = 0.0
        out["spec_entropy"] = 0.0
        return out
    e = a ** 2
    tot = float(e.sum()) + 1e-15
    for k, (lo, hi) in enumerate(bands):
        m = (f >= lo) & (f < hi)
        out[f"band{k + 1}"] = _f(e[m].sum() / tot)
    p = e / tot
    p = p[p > 0]
    out["spec_entropy"] = _f(-np.sum(p * np.log(p)) / np.log(max(p.size, 2)))
    return out


def shape_feats(i: np.ndarray, fs: int = C.FS):
    """频谱形态：谱质心/带宽/偏度/平坦度/滚降（频率轴 f/nyq 归一）。"""
    f, a = S.spectrum(i, fs=fs)
    if a.size < 4:
        return {"sc_centroid": 0.0, "sc_bandwidth": 0.0, "sc_skew": 0.0,
                "sc_flat": 0.0, "sc_rolloff": 0.0}
    d = S.spectral_shape(a, f / NYQ)
    return {k: _f(v) for k, v in d.items()}


def wavelet_feats(i: np.ndarray, level: int = 5, wavelet: str = "db4"):
    """小波 5 层频带能量占比 [d1,d2,d3,d4,d5,a5]。"""
    ratio, _ = S.wavelet_energy(i, level=level, wavelet=wavelet)
    names = [f"w_d{k + 1}" for k in range(level)] + [f"w_a{level}"]
    out = {}
    for k, nm in enumerate(names):
        out[nm] = _f(ratio[k] if k < ratio.size else 0.0)
    return out


def stft_feats(i: np.ndarray, fs: int = C.FS, win: int = 256, hop: int = 128):
    """STFT 频带能量占比 + 帧能量调制指数（幅值起伏）。"""
    out = {}
    M = S.stft_mag(i, fs=fs, win=win, hop=hop)
    if M.size == 0:
        for k in range(5):
            out[f"stft_b{k + 1}"] = 0.0
        out["stft_mod"] = 0.0
        return out
    P = M ** 2
    f = np.fft.rfftfreq(win, 1.0 / fs)
    avg = P.mean(axis=0)
    bands = [(0, 50), (50, 150), (150, 350), (350, 750), (750, NYQ + 1)]
    tot = float(avg.sum()) + 1e-15
    for k, (lo, hi) in enumerate(bands):
        m = (f >= lo) & (f < hi)
        out[f"stft_b{k + 1}"] = _f(avg[m].sum() / tot)
    fe = P.sum(axis=1)
    mu = float(fe.mean())
    out["stft_mod"] = _f(float(fe.std()) / (mu + 1e-12))
    return out


# ============================================================ 包络 / 波形形态

def envelope_feats(i: np.ndarray):
    """Hilbert 包络统计，按 I_rms 归一。"""
    ir = S.rms(i) + 1e-12
    d = S.env_stats(i)
    return {
        "env_mean_rel": _f(d["env_mean"] / ir),
        "env_cv": _f(d["env_cv"]),
        "env_p95_rel": _f(d["env_p95"] / ir),
    }


def waveform_feats(v: np.ndarray, i: np.ndarray, ca: dict | None = None):
    """波形形态（依赖整周期平均波形）：

    crest_i/form_i/dc_ratio/zero_frac/halfwave/conduction_angle/peak_phase/
    cycle_rms_cv/cycle_p_cv/crest_v/v_rms_pu
    """
    out = {}
    v = np.asarray(v, dtype=np.float64)
    i = np.asarray(i, dtype=np.float64)
    n = min(v.size, i.size)
    v, i = v[:n], i[:n]
    ir = S.rms(i)
    vr = S.rms(v)
    i_abs = np.abs(i)
    out["crest_i"] = _f(i_abs.max() / (ir + 1e-12)) if i.size else 0.0
    out["form_i"] = _f(ir / (i_abs.mean() + 1e-12)) if i.size else 0.0
    out["dc_ratio"] = _f(i.mean() / (ir + 1e-12)) if i.size else 0.0
    out["zero_frac"] = _f(np.mean(i_abs < 0.02 * (i_abs.max() + 1e-12))) if i.size else 0.0
    out["crest_v"] = _f(np.abs(v).max() / (vr + 1e-12)) if v.size else 0.0
    out["v_rms_pu"] = _f(vr / 230.0)

    # 整周期平均波形：导通角 / 峰值相位 / 周期稳定性（可复用外部已算好的 ca）
    if ca is None:
        ca = cycle_average(v, i)
    # 半波对称性：整周期平均电流按基波半周期（SPC/2）移位后相加的均值 / I_rms
    # （0=完全半波对称，>0=含偶次谐波/半波不对称；与窗长无关）
    out["halfwave"] = 0.0
    if ca["ok"]:
        ic_c = np.asarray(ca["ic"], dtype=np.float64)
        m_half = ic_c.size // 2
        out["halfwave"] = _f(np.mean(np.abs(ic_c[:m_half] + ic_c[m_half:2 * m_half])) / (ir + 1e-12))
    out["conduction_angle"] = 0.0
    out["peak_phase"] = 0.0
    out["cycle_rms_cv"] = 0.0
    out["cycle_p_cv"] = 0.0
    out["cyc_ok"] = 1.0 if ca["ok"] else 0.0
    if ca["ok"]:
        ic = ca["ic"]
        iabs = np.abs(ic)
        mx = iabs.max() + 1e-12
        out["conduction_angle"] = _f(np.mean(iabs > 0.1 * mx))
        out["peak_phase"] = _f(float(np.argmax(iabs)) / ic.size)
        rms_c = [S.rms(row) for row in ca["i_mat"]]
        rms_c = np.asarray(rms_c, dtype=np.float64)
        out["cycle_rms_cv"] = _f(rms_c.std() / (rms_c.mean() + 1e-12))
        vm = ca["v_mat"]
        m = min(vm.shape[0], ca["i_mat"].shape[0])
        pc = np.mean(vm[:m] * ca["i_mat"][:m], axis=1)
        out["cycle_p_cv"] = _f(pc.std() / (np.abs(pc).mean() + 1e-12))
    return out


# ============================================================ V-I 几何

def vi_feats(v: np.ndarray, i: np.ndarray):
    """V-I 轨迹几何（把 i/I_rms、v/V_rms 双归一后计算，无量纲）。"""
    ir = S.rms(i) + 1e-12
    vr = S.rms(v) + 1e-12
    g = S.vi_geometry(np.asarray(i, float) / ir, np.asarray(v, float) / vr)
    return {
        "vi_major": _f(g["vi_major"]),
        "vi_minor": _f(g["vi_minor"]),
        "vi_aspect": _f(g["vi_aspect"]),
        "vi_angle": _f(g["vi_angle"] / 180.0),
        "vi_symmetry": _f(g["vi_symmetry"]),
        "vi_q1": _f(g["q1"]),
        "vi_q2": _f(g["q2"]),
        "vi_q3": _f(g["q3"]),
        "vi_q4": _f(g["q4"]),
    }


# ============================================================ 汇总
# 所有函数返回 dict，键名即特征名（顺序由 steady.py 的统一清单决定）
