"""11 维事件差分特征提取（与 nilm_c_v4 LGBM-only 模型一致）。

输入不是稳态绝对特征，而是事件前/后两个稳态窗的原始 V/I：
    pre 窗:  [event-1.2s, event-1.0s)
    post 窗: [event+1.0s,  event+1.2s)

处理流程:
    1. pre/post 分别按电压上升过零点对齐；
    2. i_diff = sign * (i_post - i_pre)，on: sign=+1，off: sign=-1；
    3. 在 (v_post, i_diff) 上计算 0.2s 差分特征；
    4. 只输出模型使用的 11 维。

注意:
    - 输入电压/电流单位可以是 ADC counts，也可以是同一标定下的物理量；
      但必须与训练数据保持同一尺度，否则 h3_abs/h5_abs/h8_abs/v_rms/
      p_active 会分布偏移。
    - p_active 是原始 V*I 的 counts^2 量纲，不是物理 W。
    - phase3/phase5 依赖电压过零对齐，未对齐时无意义。
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

FS = 7200
F0 = 50.0
PERIOD = 144          # 7200 / 50
BIN = 720             # 0.1 s = 5 个工频周期
N_HARM = 10

FEATURE_NAMES = [
    'h3_abs',              # 3 次谐波电流绝对幅值
    'phase3',              # 3 次谐波相位 (rad)
    'vi_major_axis_angle',  # V-I 主轴角 (rad)
    'phase5',              # 5 次谐波相位 (rad)
    'h5_abs',              # 5 次谐波电流绝对幅值
    'y1_imag_norm',        # 基波导纳虚部归一化
    'p_active',            # 基波有功特征 (counts^2)
    'v_rms',               # 电压 RMS
    'h8_abs',              # 8 次谐波电流绝对幅值
    'hr3',                 # 3 次谐波含有率
    'hr10',                # 10 次谐波含有率
]


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << int(np.ceil(np.log2(n)))


def est_f0(v: np.ndarray, fs: float = FS) -> float:
    """由电压谱峰估计工频，48~52 Hz 内抛物线插值。"""
    n = len(v)
    if n < 8:
        return F0
    x = (v - v.mean()) * np.hanning(n)
    N = _next_pow2(n * 8)
    X = np.abs(np.fft.rfft(x, N))
    f = np.fft.rfftfreq(N, 1.0 / fs)
    band = np.where((f > 48.0) & (f < 52.0))[0]
    if len(band) == 0:
        return F0
    k = int(band[np.argmax(X[band])])
    if k <= 0 or k >= len(X) - 1:
        return float(f[k])
    y0, y1, y2 = np.log(max(X[k - 1], 1e-30)), np.log(max(X[k], 1e-30)), \
        np.log(max(X[k + 1], 1e-30))
    denom = y0 - 2.0 * y1 + y2
    d = 0.5 * (y0 - y2) / denom if denom != 0 else 0.0
    return float(f[k] + d * (f[1] - f[0]))


def _align_zero(v: np.ndarray, i: np.ndarray):
    """按电压上升过零点对齐；找不到时返回原序列。"""
    v = np.asarray(v, dtype=np.float64)
    i = np.asarray(i, dtype=np.float64)
    v = v - v.mean()
    i = i - i.mean()
    for k in range(1, len(v)):
        if v[k - 1] <= 0 < v[k]:
            return v[k:], i[k:]
    return v, i


def extract_power_features(v_seg: np.ndarray, i_seg: np.ndarray,
                           fs: float = FS, f0: float = F0) -> Dict[str, float]:
    """基波功率/导纳特征（与训练代码同口径）。"""
    if len(i_seg) < BIN:
        return {'i_rms': 0.0, 'v_rms': 0.0, 'p_active': 0.0,
                'q_reactive': 0.0, 's_apparent': 0.0, 'pf': 0.0,
                'y1_real': 0.0, 'y1_imag': 0.0, 'y1_mag': 0.0}
    i_rms = float(np.sqrt(np.mean(i_seg ** 2)))
    v_rms = float(np.sqrt(np.mean(v_seg ** 2)))
    f0_est = est_f0(v_seg[:min(len(v_seg), int(30 * fs))], fs)

    nb = np.arange(BIN)
    ref1 = np.exp(-2j * np.pi * f0_est * nb / fs)
    m = len(i_seg) // BIN
    if m == 0:
        return {'i_rms': i_rms, 'v_rms': v_rms, 'p_active': 0.0,
                'q_reactive': 0.0, 's_apparent': 0.0, 'pf': 0.0,
                'y1_real': 0.0, 'y1_imag': 0.0, 'y1_mag': 0.0}
    vr = v_seg[:m * BIN].reshape(m, BIN)
    ir = i_seg[:m * BIN].reshape(m, BIN)
    v1 = (2.0 / BIN) * (vr * ref1[None, :]).sum(axis=1)
    i1 = (2.0 / BIN) * (ir * ref1[None, :]).sum(axis=1)
    v1_med = complex(float(np.median(v1.real)), float(np.median(v1.imag)))
    i1_med = complex(float(np.median(i1.real)), float(np.median(i1.imag)))
    s = 0.5 * v1_med * np.conj(i1_med)
    p = float(s.real)
    q = float(s.imag)
    s_mag = float(abs(s))
    pf = p / s_mag if s_mag > 1e-10 else 0.0
    if abs(v1_med) > 1e-10:
        y1 = i1_med / v1_med
        y1_real, y1_imag, y1_mag = float(y1.real), float(y1.imag), float(abs(y1))
    else:
        y1_real = y1_imag = y1_mag = 0.0
    return {'i_rms': i_rms, 'v_rms': v_rms, 'p_active': p,
            'q_reactive': q, 's_apparent': s_mag, 'pf': pf,
            'y1_real': y1_real, 'y1_imag': y1_imag, 'y1_mag': y1_mag}


def extract_fft_features(i_seg: np.ndarray, fs: float = FS,
                         f0: float = F0, n_harmonics: int = N_HARM) -> Dict[str, float]:
    """谐波绝对幅值/含有率/相位（与训练代码同口径）。"""
    period = int(round(fs / f0))
    n_periods = len(i_seg) // period
    out = {f'h{h}_abs': 0.0 for h in range(1, n_harmonics + 1)}
    out.update({f'hr{h}': 0.0 for h in range(2, n_harmonics + 1)})
    out.update({f'phase{h}': 0.0 for h in range(2, n_harmonics + 1)})
    out['phase1'] = 0.0
    if n_periods < 1:
        return out
    seg = np.asarray(i_seg[:n_periods * period], dtype=np.float64)
    n = len(seg)
    seg = seg - seg.mean()
    N = _next_pow2(n)
    spectrum = np.fft.rfft(seg, N)
    f0_idx = int(round(f0 / (fs / N)))
    if f0_idx < 1:
        f0_idx = 1
    h1_abs = float(np.abs(spectrum[f0_idx]) * 2.0 / n)
    if h1_abs < 1e-12:
        h1_abs = 1e-12
    out['phase1'] = float(np.angle(spectrum[f0_idx]))
    for h in range(1, n_harmonics + 1):
        idx = f0_idx * h
        if idx < len(spectrum):
            out[f'h{h}_abs'] = float(np.abs(spectrum[idx]) * 2.0 / n)
    for h in range(2, n_harmonics + 1):
        idx = f0_idx * h
        if idx < len(spectrum):
            mag = float(np.abs(spectrum[idx]) * 2.0 / n)
            phase = float(np.angle(spectrum[idx]))
        else:
            mag, phase = 0.0, 0.0
        out[f'hr{h}'] = mag / h1_abs if h1_abs > 1e-12 else 0.0
        out[f'phase{h}'] = phase
    return out


def vi_major_axis_angle(v_seg: np.ndarray, i_seg: np.ndarray) -> float:
    """V-I 轨迹主轴角：V/I 各自按最大绝对值归一化后做 PCA。"""
    if len(v_seg) < 3 or len(i_seg) < 3:
        return 0.0
    vmax = float(np.max(np.abs(v_seg)))
    imax = float(np.max(np.abs(i_seg)))
    if vmax < 1e-12 or imax < 1e-12:
        return 0.0
    vn = np.asarray(v_seg, dtype=np.float64) / vmax
    inn = np.asarray(i_seg, dtype=np.float64) / imax
    points = np.column_stack([vn, inn])
    cov = np.cov(points.T)
    vals, vecs = np.linalg.eigh(cov)
    vec = vecs[:, int(np.argmax(vals))]
    return float(np.arctan2(vec[1], vec[0]))


def _extract_features_segment(v_ref: np.ndarray, i_seg: np.ndarray,
                              fs: float, f0: float) -> Dict[str, float]:
    """在已对齐的 (v_ref, i_diff) 上计算 11 维特征。"""
    v_seg = np.asarray(v_ref, dtype=np.float64)
    i_seg = np.asarray(i_seg, dtype=np.float64)
    v_seg = v_seg - v_seg.mean()
    i_seg = i_seg - i_seg.mean()
    rise = np.where((v_seg[:-1] <= 0) & (v_seg[1:] > 0))[0]
    if len(rise):
        z = int(rise[0]) + 1
        v_seg = np.roll(v_seg, -z)
        i_seg = np.roll(i_seg, -z)

    pf = extract_power_features(v_seg, i_seg, fs, f0)
    ff = extract_fft_features(i_seg, fs, f0, N_HARM)
    vi_angle = vi_major_axis_angle(v_seg, i_seg)
    y1_mag = max(abs(float(pf.get('y1_mag', 0.0))), 1e-12)
    y1_imag_norm = float(pf.get('y1_imag', 0.0)) / y1_mag
    return {
        'h3_abs': float(ff.get('h3_abs', 0.0)),
        'phase3': float(ff.get('phase3', 0.0)),
        'vi_major_axis_angle': vi_angle,
        'phase5': float(ff.get('phase5', 0.0)),
        'h5_abs': float(ff.get('h5_abs', 0.0)),
        'y1_imag_norm': y1_imag_norm,
        'p_active': float(pf.get('p_active', 0.0)),
        'v_rms': float(pf.get('v_rms', 0.0)),
        'h8_abs': float(ff.get('h8_abs', 0.0)),
        'hr3': float(ff.get('hr3', 0.0)),
        'hr10': float(ff.get('hr10', 0.0)),
    }


def extract_event_features(v_pre: Sequence[float], i_pre: Sequence[float],
                           v_post: Sequence[float], i_post: Sequence[float],
                           event_type: str, fs: float = FS,
                           f0: float = F0) -> Dict[str, float]:
    """从事件前/后原始 V/I 窗提取 11 维差分特征。

    Parameters
    ----------
    v_pre, i_pre : 事件前稳态窗原始采样
    v_post, i_post : 事件后稳态窗原始采样
    event_type : 'on' 或 'off'
    fs : 采样率，默认 7200
    f0 : 工频，默认 50

    Returns
    -------
    dict: 11 个特征，键顺序见 FEATURE_NAMES
    """
    if event_type not in ('on', 'off'):
        raise ValueError("event_type 必须是 'on' 或 'off'")
    vp, ip = _align_zero(v_pre, i_pre)
    vq, iq = _align_zero(v_post, i_post)
    n = min(len(vp), len(vq), len(ip), len(iq))
    period = int(round(fs / f0))
    n -= n % period
    if n < period * 3:
        raise ValueError('pre/post 窗太短，至少需要 3 个工频周期')
    v_ref = vq[:n] - vq[:n].mean()
    sign = 1.0 if event_type == 'on' else -1.0
    i_diff = sign * (iq[:n] - ip[:n])
    i_diff = i_diff - i_diff.mean()
    return _extract_features_segment(v_ref, i_diff, fs, f0)


def feature_vector(feats: Dict[str, float],
                   order: Sequence[str] = FEATURE_NAMES) -> List[float]:
    """按模型顺序转成 11 维列表；缺失特征补 0，非有限值置 0。"""
    vec = []
    for k in order:
        v = float(feats.get(k, 0.0))
        vec.append(v if np.isfinite(v) else 0.0)
    return vec