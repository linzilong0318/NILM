# -*- coding: utf-8 -*-
"""信号基础原语（纯 numpy，无 scipy 依赖）。

全部函数都是无状态工具，被 features / preprocess / disaggregate 复用：
  * 去趋势、去直流、野值修复、滑动平滑
  * 过零检测 / 整周期切分 / 周期平均波形
  * 周期功率 P/Q/S/PF、RMS、THD、谐波幅相
  * FFT 频谱、频带能量、短时傅里叶（STFT）
  * 多分辨率（Haar/Daubechies-4）小波分解频带能量（自实现）
  * V-I 轨迹二维直方图与栅格化
"""
from __future__ import annotations

import numpy as np

from .. import config as C


# ============================================================ 基础清洗

def detrend(x: np.ndarray, order: int = 1) -> np.ndarray:
    """多项式去趋势（默认去线性趋势）。"""
    x = np.asarray(x, dtype=np.float64)
    if x.size < order + 2:
        return x - x.mean()
    idx = np.arange(x.size, dtype=np.float64)
    coef = np.polyfit(idx, x, order)
    return x - np.polyval(coef, idx)


def remove_dc(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x - np.mean(x)


def hampel(x: np.ndarray, k: int = 7, n_sigma: float = 4.0) -> np.ndarray:
    """Hampel 滤波去野值（滑动中位数 + MAD），返回修复后的副本。"""
    x = np.asarray(x, dtype=np.float64).copy()
    n = x.size
    if n < 2 * k + 1:
        return x
    pad = np.pad(x, (k, k), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * k + 1)
    med = np.median(win, axis=1)
    mad = np.median(np.abs(win - med[:, None]), axis=1)
    sigma = 1.4826 * mad
    bad = np.abs(x - med) > n_sigma * np.maximum(sigma, 1e-9)
    x[bad] = med[bad]
    return x


def moving_average(x: np.ndarray, win: int) -> np.ndarray:
    """居中滑动平均（边界复制），保持长度不变。"""
    x = np.asarray(x, dtype=np.float64)
    if win <= 1 or x.size == 0:
        return x.copy()
    win = int(min(win, x.size))
    pad = win // 2
    xp = np.pad(x, (pad, win - 1 - pad), mode="edge")
    ker = np.ones(win) / win
    return np.convolve(xp, ker, mode="valid")


def robust_sigma(x: np.ndarray) -> float:
    """1.4826 * MAD，抗野值标准差估计。"""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


# ============================================================ 整周期切分

def find_zero_crossings(v: np.ndarray, rising: bool = True) -> np.ndarray:
    """返回电压上升沿（或下降沿）过零点的线性插值位置（浮点索引）。"""
    v = np.asarray(v, dtype=np.float64)
    if v.size < 3:
        return np.zeros(0)
    s = v[:-1] * v[1:]
    if rising:
        idx = np.where((v[:-1] <= 0) & (v[1:] > 0))[0]
    else:
        idx = np.where((v[:-1] >= 0) & (v[1:] < 0))[0]
    if idx.size == 0:
        return np.zeros(0)
    denom = v[idx + 1] - v[idx]
    frac = np.where(np.abs(denom) > 1e-12, -v[idx] / np.where(np.abs(denom) > 1e-12, denom, 1.0), 0.0)
    return idx + np.clip(frac, 0.0, 1.0)


def cycle_start_indices(v: np.ndarray, samples_per_cycle: int = C.SPC):
    """返回每个工频周期起始采样点（整数索引，基于上升沿过零）。"""
    zc = find_zero_crossings(v, rising=True)
    if zc.size < 3:
        # 退化：按固定周期栅格切分
        n = v.size // samples_per_cycle
        return np.arange(n) * samples_per_cycle, samples_per_cycle
    # 用中位周期估计实际每周波采样数（时钟偏差鲁棒）
    d = np.diff(zc)
    d = d[(d > samples_per_cycle * 0.5) & (d < samples_per_cycle * 1.5)]
    spc = float(np.median(d)) if d.size else float(samples_per_cycle)
    # 每个过零点作为周期起点，取整
    starts = np.floor(zc[:-1]).astype(int)
    starts = starts[(starts >= 0) & (starts < v.size)]
    return starts, spc


def resample_cycles(x: np.ndarray, starts: np.ndarray, spc_float: float, n_out: int = C.SPC):
    """按起点数组把信号重采样成 (n_cycle, n_out) 的整周期矩阵。"""
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros((starts.size, n_out), dtype=np.float64)
    for j, s in enumerate(starts):
        e = s + spc_float
        idx = np.arange(s, int(np.ceil(e)) + 1)
        idx = idx[(idx >= 0) & (idx < x.size)]
        if idx.size < 2:
            continue
        pos = np.linspace(s, e, n_out, endpoint=False)
        out[j] = np.interp(pos, idx.astype(np.float64), x[idx])
    return out


def cycle_matrix(x: np.ndarray, v: np.ndarray, n_out: int = C.SPC):
    """用电压过零点把 x 切成整周期矩阵 (n_cycle, n_out)，并返回平均周期。"""
    starts, spc = cycle_start_indices(v)
    if starts.size == 0:
        return np.zeros((0, n_out)), float(spc)
    mat = resample_cycles(x, starts, spc, n_out)
    keep = np.abs(mat).sum(axis=1) > 0
    return mat[keep], float(spc)


# ============================================================ 功率 / RMS

def rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0


def cycle_power(v: np.ndarray, i: np.ndarray):
    """逐个整周期的 P/Q/S/PF。返回 dict of (n_cycle,) arrays。"""
    vm, _ = cycle_matrix(v, v)
    im, _ = cycle_matrix(i, v)
    n = min(vm.shape[0], im.shape[0])
    if n == 0:
        z = np.zeros(0)
        return {"P": z, "Q": z, "S": z, "PF": z}
    vm, im = vm[:n], im[:n]
    P = np.mean(vm * im, axis=1)
    Vr = np.sqrt(np.mean(vm ** 2, axis=1))
    Ir = np.sqrt(np.mean(im ** 2, axis=1))
    S = Vr * Ir
    Q = np.sqrt(np.maximum(S ** 2 - P ** 2, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        PF = np.where(S > 1e-9, P / S, 0.0)
    return {"P": P, "Q": Q, "S": S, "PF": PF, "Vrms": Vr, "Irms": Ir}


def power_dq(v: np.ndarray, i: np.ndarray):
    """基于 Hilbert 近似的单相无功（电压相位延后 90°）——用 FFT 相移实现。"""
    v = np.asarray(v, float)
    i = np.asarray(i, float)
    n = min(v.size, i.size)
    if n < 8:
        return 0.0, 0.0, 0.0
    v, i = v[:n], i[:n]
    v90 = _hilbert90(v)
    P = float(np.mean(v * i))
    Q = float(np.mean(v90 * i))
    S = float(np.sqrt(P ** 2 + Q ** 2))
    return P, Q, S


def _hilbert90(x: np.ndarray) -> np.ndarray:
    """FFT 实现 90° 相移（Hilbert 变换的实部近似）。"""
    n = x.size
    X = np.fft.fft(x)
    h = np.zeros(n)
    if n % 2 == 0:
        h[0] = 1.0
        h[n // 2] = 1.0
        h[1:n // 2] = 2.0
    else:
        h[0] = 1.0
        h[1:(n + 1) // 2] = 2.0
    return np.imag(np.fft.ifft(X * h))


# ============================================================ 频谱 / 谐波

def spectrum(x: np.ndarray, fs: int = C.FS):
    """幅度谱（单边，归一化到峰值幅值）。返回 (freqs, amps)。"""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n < 4:
        return np.zeros(0), np.zeros(0)
    X = np.fft.rfft(x - x.mean())
    amps = 2.0 * np.abs(X) / n
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    return freqs, amps


def harmonic_phasors(x: np.ndarray, fs: int = C.FS, f0: float = C.F_MAINS, n_harm: int = 15,
                     n_cycles: int | None = None):
    """工频整数周期 DFT 提取谐波复相量（同步采样，抑制频谱泄漏）。

    返回 (amps, phases, hz)：amps[h-1] 为 h 次谐波幅值（RMS），phases 为弧度。
    """
    x = np.asarray(x, dtype=np.float64)
    spc = fs / f0                       # 每周期采样点（理论 128）
    if n_cycles is None:
        n_cycles = int(x.size // spc)
    n_use = int(round(n_cycles * spc))
    if n_use < spc or n_use > x.size:
        n_use = int(x.size // spc) * int(round(spc))
    if n_use < spc:
        return np.zeros(n_harm), np.zeros(n_harm), np.zeros(n_harm)
    xs = x[:n_use] - x[:n_use].mean()
    t = np.arange(n_use, dtype=np.float64) / fs
    amps = np.zeros(n_harm)
    phases = np.zeros(n_harm)
    hz = (np.arange(n_harm) + 1) * f0
    # 用最小二乘拟合正弦/余弦系数（对非整数周期也稳健）
    for k in range(1, n_harm + 1):
        w = 2 * np.pi * k * f0 * t
        cs, sn = np.cos(w), np.sin(w)
        # 正交投影
        a = 2.0 / n_use * np.dot(xs, cs)
        b = 2.0 / n_use * np.dot(xs, sn)
        amps[k - 1] = np.hypot(a, b) / np.sqrt(2.0)   # RMS
        phases[k - 1] = np.arctan2(a, b)              # x ≈ A cos(... ) 相位
    return amps, phases, hz


def thd(amps: np.ndarray) -> float:
    """总谐波畸变率（相对基波），%"""
    amps = np.asarray(amps, dtype=np.float64)
    if amps.size < 2 or amps[0] <= 1e-12:
        return 0.0
    return float(100.0 * np.sqrt(np.sum(amps[1:] ** 2)) / amps[0])


def band_energy(freqs: np.ndarray, amps: np.ndarray, bands):
    """按频带累计能量占比。bands: [(lo, hi), ...]"""
    e = amps ** 2
    tot = float(e.sum()) + 1e-15
    out = []
    for lo, hi in bands:
        m = (freqs >= lo) & (freqs < hi)
        out.append(float(e[m].sum() / tot))
    return np.asarray(out)


def stft_mag(x: np.ndarray, fs: int = C.FS, win: int = 256, hop: int | None = None):
    """短时傅里叶幅度谱矩阵 (n_frame, win//2+1)。"""
    x = np.asarray(x, dtype=np.float64)
    hop = hop or win // 2
    if x.size < win:
        return np.zeros((0, win // 2 + 1))
    n_frame = 1 + (x.size - win) // hop
    w = np.hanning(win)
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop][:n_frame]
    spec = np.fft.rfft(frames * w, axis=1)
    return np.abs(spec)


# ============================================================ 小波（自实现）

_DB4_LO = np.array([0.230377813308855, 0.714846570552542, 0.630880767929591,
                    -0.027983769416984, -0.187034811718881, 0.030841381835987,
                    0.032883011666983, -0.010597401784997])


def _dwt_step(x: np.ndarray, lo: np.ndarray):
    hi = lo[::-1] * np.array([(-1) ** k for k in range(len(lo))])
    n = x.size // 2
    approx = np.convolve(x, lo, mode="same")[::2][:n]
    detail = np.convolve(x, hi, mode="same")[::2][:n]
    return approx, detail


def wavelet_energy(x: np.ndarray, level: int = 5, wavelet: str = "db4"):
    """离散小波多分辨率分解的频带能量占比（相对能量）。

    返回 (energy_ratio[level+1], total_energy)，顺序 [d1,d2,...,dL,aL]。
    """
    x = np.asarray(x, dtype=np.float64)
    lo = _DB4_LO if wavelet == "db4" else np.array([0.5, 0.5])
    cur = x - x.mean()
    details = []
    for _ in range(level):
        if cur.size < 8:
            details.append(np.zeros(1))
            continue
        cur, d = _dwt_step(cur, lo)
        details.append(d)
    bands = details + [cur]
    e = np.array([float(np.sum(b ** 2)) for b in bands])
    tot = float(e.sum()) + 1e-15
    return e / tot, tot


def freq_bands_default(fs: int = C.FS):
    """默认频带划分（Hz）：0-50/50-150/150-350/350-750/750-1500/1500-3200"""
    nyq = fs / 2
    edges = [0, 50, 150, 350, 750, 1500, 3200]
    edges = [e for e in edges if e < nyq] + [nyq]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


# ============================================================ V-I 轨迹

def vi_trajectory(i: np.ndarray, v: np.ndarray, grid: int = 64,
                  i_range=None, v_range=None):
    """把 V-I 轨迹栅格化为二维直方图（计数图），用于 2D-CNN 输入。

    返回 (img[grid,grid] float32 归一化, meta dict)
    """
    i = np.asarray(i, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    n = min(i.size, v.size)
    i, v = i[:n], v[:n]
    if i_range is None:
        imax = np.percentile(np.abs(i), 99.5) if n else 1.0
        i_range = (-imax * 1.1 - 1e-6, imax * 1.1 + 1e-6)
    if v_range is None:
        vmax = np.percentile(np.abs(v), 99.5) if n else 1.0
        v_range = (-vmax * 1.05 - 1e-6, vmax * 1.05 + 1e-6)
    hist, _, _ = np.histogram2d(
        i, v, bins=grid,
        range=[[i_range[0], i_range[1]], [v_range[0], v_range[1]]],
    )
    img = np.log1p(hist.T).astype(np.float32)   # 行=y(电压)，列=x(电流)
    m = float(img.max())
    if m > 0:
        img /= m
    return img, {"i_range": i_range, "v_range": v_range, "grid": grid}


def vi_geometry(i: np.ndarray, v: np.ndarray):
    """V-I 轨迹几何特征（不依赖图像，直接由点云统计）。

    包含：面积(=功率)、点云协方差主轴长/短轴、旋转角、闭合度、对称度、
          四象限占比、轨迹总长度、中心偏移。
    """
    i = np.asarray(i, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    n = min(i.size, v.size)
    i, v = i[:n], v[:n]
    feats = {}
    if n < 16:
        return {k: 0.0 for k in (
            "vi_area", "vi_major", "vi_minor", "vi_aspect", "vi_angle",
            "vi_length", "vi_cx", "vi_cy", "vi_closure", "vi_symmetry",
            "q1", "q2", "q3", "q4")}
    P = float(np.mean(v * i))
    feats["vi_area"] = P
    x = i - 0.0
    y = v - 0.0
    cx, cy = float(np.mean(x)), float(np.mean(y))
    cov = np.cov(np.vstack([x, y]))
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    major = float(np.sqrt(max(evals[0], 0)))
    minor = float(np.sqrt(max(evals[1], 0)))
    feats["vi_major"] = major
    feats["vi_minor"] = minor
    feats["vi_aspect"] = float(minor / (major + 1e-12))
    ang = float(np.degrees(np.arctan2(evecs[1, 0], evecs[0, 0])))
    feats["vi_angle"] = ang
    feats["vi_length"] = float(np.sum(np.hypot(np.diff(x), np.diff(y))))
    feats["vi_cx"] = cx
    feats["vi_cy"] = cy
    # 闭合度：起终点距离 / 轨迹长度
    d_end = float(np.hypot(x[-1] - x[0], y[-1] - y[0]))
    feats["vi_closure"] = d_end / (feats["vi_length"] + 1e-12)
    # 对称度：i>0 与 i<0 面积比
    a_pos = float(np.sum(np.maximum(i, 0)))
    a_neg = float(np.sum(np.maximum(-i, 0)))
    feats["vi_symmetry"] = float(min(a_pos, a_neg) / (max(a_pos, a_neg) + 1e-12))
    # 四象限占比
    q = np.sign(i) * 2 + np.sign(v)
    tot = float(n)
    feats["q1"] = float(np.sum((i > 0) & (v > 0))) / tot
    feats["q2"] = float(np.sum((i < 0) & (v > 0))) / tot
    feats["q3"] = float(np.sum((i < 0) & (v < 0))) / tot
    feats["q4"] = float(np.sum((i > 0) & (v < 0))) / tot
    return feats


# ============================================================ 频域形态

def spectral_shape(amps: np.ndarray, freqs: np.ndarray | None = None):
    """频谱形态特征：谱质心、谱带宽、谱偏度、谱平坦度、谱滚降。"""
    a = np.asarray(amps, dtype=np.float64)
    if a.size < 4:
        return {k: 0.0 for k in ("sc_centroid", "sc_bandwidth", "sc_skew", "sc_flat", "sc_rolloff")}
    e = a ** 2
    tot = e.sum() + 1e-15
    p = e / tot
    f = np.arange(a.size, dtype=np.float64) if freqs is None else np.asarray(freqs, float)
    centroid = float(np.sum(f * p))
    bw = float(np.sqrt(np.sum(((f - centroid) ** 2) * p)))
    skew = float(np.sum(((f - centroid) ** 3) * p) / (bw ** 3 + 1e-12))
    flat = float(np.exp(np.mean(np.log(a + 1e-12))) / (np.mean(a) + 1e-12))
    cum = np.cumsum(p)
    roll = float(f[np.searchsorted(cum, 0.85)]) if cum.size else 0.0
    return {"sc_centroid": centroid, "sc_bandwidth": bw, "sc_skew": skew,
            "sc_flat": flat, "sc_rolloff": roll}


def env_stats(x: np.ndarray):
    """包络统计（Hilbert 幅值）：均值/标准差/峰度/波动率。"""
    x = np.asarray(x, dtype=np.float64)
    if x.size < 16:
        return {"env_mean": 0.0, "env_std": 0.0, "env_cv": 0.0, "env_p95": 0.0}
    X = np.fft.fft(x - x.mean())
    n = x.size
    h = np.zeros(n)
    h[0] = 1
    if n % 2 == 0:
        h[n // 2] = 1
        h[1:n // 2] = 2
    else:
        h[1:(n + 1) // 2] = 2
    env = np.abs(np.fft.ifft(X * h))
    mu = float(env.mean())
    sd = float(env.std())
    return {"env_mean": mu, "env_std": sd, "env_cv": sd / (mu + 1e-12),
            "env_p95": float(np.percentile(env, 95))}
