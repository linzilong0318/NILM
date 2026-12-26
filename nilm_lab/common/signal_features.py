"""信号处理与特征提取模块（Python 参考实现，与 MCU C 代码逐公式对应）。

本模块提供两套能力：
1. MCU 精确镜像路径（与 `SW/CODE/nilm_mcu/signal/signal_proc.c` 和
   `SW/CODE/nilm_mcu/feature/feature_extract.c` 严格对齐）：
   - `frame_check(v, i)`           -> 对应 `signal_proc_frame_check()`
   - `compute_power(v, i)`         -> 对应 `signal_proc_power()`
   - `extract_mcu_features(v, i)`  -> 对应 `feature_extract()`（15 维）
   - `extract_cnn_input(i)`        -> 对应 `signal_proc_cnn_input()`（128 点归一化）
2. 完整 52 维离线候选特征路径（用于 Step 2 复现特征筛选）：
   - `extract_full_52_features(v, i)` -> 功率/导纳 9 + 谐波 28 + V-I 轨迹统计 15 = 52 维

给 Python/云端背景同学的阅读提示：
- 为什么不用 `np.fft.rfft` 而用查表 DFT？
  因为 6400Hz / 50Hz = 128 点/周期，640 点正好是 5 个完整工频周期，
  目标谐波 h=1..10 恰好落在整数频点上，没有频谱泄漏。在 MCU 上直接查
  128 点 cos/sin 表并用位掩码 `(h * k) & 127` 计算单频点 DFT，无需引入
  FFT 库，也省去了复数数组缓冲！
- 为什么 V-I 轨迹用 0/1 占据图？
  C 端用一个 `128×128 bit = 2KB` 的位图替代 `128×128×2B = 32KB` 直方图，
  直接节省 30KB SRAM！
- 为什么 PCA 用 `0.5 * atan2(2*cov, var_v - var_i)`？
  2×2 对称协方差矩阵有解析特征值公式，无需链接 LAPACK/Eigen，且符号确定。
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .config import (
    CNN_QSCALE,
    CYCLES,
    FRAME_LEN,
    MCU_FEATURE_NAMES,
    PERIOD,
    TH_CYCLE_DEV,
    TH_I_RMS,
    TH_P_ACTIVE,
    TH_V_RMS,
    TH_WAVEFORM,
    VI_BINS,
)

# 预计算 128 点三角查找表（对应 C: s_cos[128], s_sin[128]，约 1KB RAM）
_T = np.arange(PERIOD, dtype=np.float64)
_COS_LUT = np.cos(2.0 * np.pi * _T / PERIOD)
_SIN_LUT = -np.sin(2.0 * np.pi * _T / PERIOD)  # 注意带负号：exp(-j*2*pi*k/N)

# 完整 52 维候选特征名（功率9 + 谐波28 + V-I 15）
POWER_9_NAMES: List[str] = [
    "i_rms", "v_rms", "p_active", "q_reactive", "s_apparent",
    "pf", "y1_real", "y1_imag", "y1_mag",
]
HARMONIC_28_NAMES: List[str] = (
    [f"h{h}_abs" for h in range(1, 11)]
    + [f"hr{h}" for h in range(2, 11)]
    + [f"phase{h}" for h in range(2, 11)]
)
VI_15_NAMES: List[str] = [
    "vi_area", "vi_perimeter", "vi_cx", "vi_cy", "vi_width", "vi_height",
    "vi_aspect_ratio", "vi_symmetry_x", "vi_symmetry_y", "vi_fill_rate",
    "vi_major_axis_angle", "vi_eccentricity",
    "vi_density_mean", "vi_density_std", "vi_density_max",
]
FULL_52_FEATURE_NAMES: List[str] = POWER_9_NAMES + HARMONIC_28_NAMES + VI_15_NAMES


def single_bin_dft(x: np.ndarray, h: int) -> Tuple[float, float]:
    """单频点 DFT（对应 C: `signal_dft_f32` / `signal_dft_i16`）。

    计算 sum_{k=0}^{N-1} x[k] * exp(-j * 2*pi * h * k / 128)。
    """
    idx = (h * np.arange(len(x))) & (PERIOD - 1)
    re = float(np.dot(x, _COS_LUT[idx]))
    im = float(np.dot(x, _SIN_LUT[idx]))
    return re, im


def frame_check(v: np.ndarray, i: np.ndarray) -> Tuple[int, Dict[str, float]]:
    """帧内有效性检测（对应 C: `signal_proc_frame_check`）。

    返回 `(status, info)`:
      - 0 (`NILM_FRAME_OK`):      稳态且有负载
      - 1 (`NILM_FRAME_NO_LOAD`): 稳态但无负载
      - 2 (`NILM_FRAME_INVALID`): 无电压或帧内含投切暂态
    """
    vf = np.asarray(v, dtype=np.float64)
    iff = np.asarray(i, dtype=np.float64)

    v_rms = float(np.sqrt(np.mean(vf * vf)))
    i_rms = float(np.sqrt(np.mean(iff * iff)))
    p_mean = float(np.mean(vf * iff))
    i_mean = float(np.mean(iff))
    i_std = float(np.sqrt(max(float(np.mean(iff * iff)) - i_mean * i_mean, 0.0)))
    i_mean_abs = float(np.mean(np.abs(iff)))
    waveform = (i_std / i_mean_abs) if i_mean_abs > 1e-8 else 0.0

    info = dict(
        v_rms=v_rms,
        i_rms=i_rms,
        p_mean=p_mean,
        waveform=waveform,
        cycle_dev=0.0,
    )

    if v_rms < TH_V_RMS:
        info["reason"] = "low_voltage"
        return 2, info

    cyc = iff.reshape(CYCLES, PERIOD)
    cyc_rms = np.sqrt(np.mean(cyc * cyc, axis=1))
    cmean = float(np.mean(cyc_rms))
    dev = float((np.max(cyc_rms) - np.min(cyc_rms)) / cmean) if cmean > 1e-12 else 0.0
    info["cycle_dev"] = dev

    if dev > TH_CYCLE_DEV:
        info["reason"] = "transient"
        return 2, info

    if (i_rms > TH_I_RMS) and ((p_mean > TH_P_ACTIVE) or (waveform > TH_WAVEFORM)):
        info["reason"] = "ok"
        return 0, info

    info["reason"] = "no_load"
    return 1, info


def compute_power(v: np.ndarray, i: np.ndarray) -> Dict[str, float]:
    """基波相量法功率与导纳计算（对应 C: `signal_proc_power`）。"""
    vf = np.asarray(v, dtype=np.float64)
    iff = np.asarray(i, dtype=np.float64)
    scale = 2.0 / FRAME_LEN

    vr, vi = single_bin_dft(vf, 1)
    ir, ii = single_bin_dft(iff, 1)
    v1_r, v1_i = vr * scale, vi * scale
    i1_r, i1_i = ir * scale, ii * scale

    # 复功率 S = 0.5 * V1 * conj(I1) = P + jQ
    p_active = 0.5 * (v1_r * i1_r + v1_i * i1_i)
    q_reactive = 0.5 * (v1_i * i1_r - v1_r * i1_i)
    s_apparent = float(np.hypot(p_active, q_reactive))
    pf = (p_active / s_apparent) if s_apparent > 1e-10 else 0.0

    # 基波导纳 Y1 = I1 / V1
    v1_sq = v1_r * v1_r + v1_i * v1_i
    if v1_sq > 1e-20:
        y1_real = (i1_r * v1_r + i1_i * v1_i) / v1_sq
        y1_imag = (i1_i * v1_r - i1_r * v1_i) / v1_sq
        y1_mag = float(np.hypot(i1_r, i1_i) / np.sqrt(v1_sq))
    else:
        y1_real = y1_imag = y1_mag = 0.0

    v_rms = float(np.sqrt(np.mean(vf * vf)))
    i_rms = float(np.sqrt(np.mean(iff * iff)))

    return dict(
        i_rms=i_rms,
        v_rms=v_rms,
        p_active=p_active,
        q_reactive=q_reactive,
        s_apparent=s_apparent,
        pf=pf,
        y1_real=y1_real,
        y1_imag=y1_imag,
        y1_mag=y1_mag,
        v1_r=v1_r,
        v1_i=v1_i,
        i1_r=i1_r,
        i1_i=i1_i,
    )


def compute_harmonics(i: np.ndarray) -> Tuple[List[float], List[float], List[float]]:
    """计算 1~10 次谐波绝对幅值、含有率 hr2..hr10、相对相位 phase2..phase10。"""
    iff = np.asarray(i, dtype=np.float64)
    ic = iff - float(np.mean(iff))
    scale = 2.0 / FRAME_LEN

    habs = [0.0] * 11
    hphase = [0.0] * 11
    for h in range(1, 11):
        re, im = single_bin_dft(ic, h)
        habs[h] = scale * float(np.hypot(re, im))
        hphase[h] = float(np.arctan2(im, re))

    h1 = max(habs[1], 1e-12)
    hr = [0.0] * 11
    rel_phase = [0.0] * 11
    for h in range(2, 11):
        hr[h] = habs[h] / h1
        # 相对基波的相位差，归一化到 [-pi, pi]
        diff = hphase[h] - h * hphase[1]
        rel_phase[h] = float(np.arctan2(np.sin(diff), np.cos(diff)))

    return habs, hr, rel_phase


def compute_vi_features(v: np.ndarray, i: np.ndarray, full: bool = False) -> Dict[str, float]:
    """计算 V-I 轨迹几何特征（对应 C: `feature_extract.c` 位图 + 解析 PCA）。"""
    vf = np.asarray(v, dtype=np.float64)
    iff = np.asarray(i, dtype=np.float64)
    vmax = float(np.max(np.abs(vf)))
    imax = float(np.max(np.abs(iff)))
    if vmax < 1e-12:
        vmax = 1.0
    if imax < 1e-12:
        imax = 1.0

    vn = vf / vmax
    inorm = iff / imax

    # 量化分箱：与 C 代码完全一致 floor((x/xmax + 1) * 64)
    vb = np.clip(np.floor((vn + 1.0) * (VI_BINS * 0.5)).astype(np.int32), 0, VI_BINS - 1)
    ib = np.clip(np.floor((inorm + 1.0) * (VI_BINS * 0.5)).astype(np.int32), 0, VI_BINS - 1)

    if full:
        hist = np.zeros((VI_BINS, VI_BINS), dtype=np.float64)
        np.add.at(hist, (vb, ib), 1.0)
        occ = hist > 0
    else:
        occ = np.zeros((VI_BINS, VI_BINS), dtype=bool)
        occ[vb, ib] = True

    area = int(occ.sum())
    vb_occ, ib_occ = np.nonzero(occ)
    if area > 0:
        width = (vb_occ.max() - vb_occ.min() + 1) / float(VI_BINS)
        height = (ib_occ.max() - ib_occ.min() + 1) / float(VI_BINS)
        sym_y = float((occ & occ[::-1, :]).sum()) / float(area)
    else:
        width = height = sym_y = 0.0
    aspect = (width / height) if height > 1e-12 else 0.0

    # 2×2 协方差矩阵的解析特征值与主轴角（无需矩阵分解库）
    dv = vn - float(np.mean(vn))
    di = inorm - float(np.mean(inorm))
    denom = float(len(vn) - 1)
    var_v = float(np.dot(dv, dv)) / denom
    var_i = float(np.dot(di, di)) / denom
    cov = float(np.dot(dv, di)) / denom

    half = 0.5 * (var_v + var_i)
    r = float(np.hypot(0.5 * (var_v - var_i), cov))
    lam1 = half + r
    lam2 = half - r
    ecc = float(np.sqrt(max(0.0, 1.0 - lam2 / lam1))) if lam1 > 1e-12 else 0.0
    angle = 0.5 * float(np.arctan2(2.0 * cov, var_v - var_i))

    out = dict(
        vi_aspect_ratio=aspect,
        vi_symmetry_y=sym_y,
        vi_major_axis_angle=angle,
        vi_eccentricity=ecc,
    )

    if full:
        pad = np.zeros((VI_BINS + 2, VI_BINS + 2), dtype=bool)
        pad[1:-1, 1:-1] = occ
        edge = occ & ((~pad[:-2, 1:-1]) | (~pad[2:, 1:-1]) | (~pad[1:-1, :-2]) | (~pad[1:-1, 2:]))
        perimeter = float(edge.sum())
        if area > 0:
            sym_x = float((occ & occ[:, ::-1]).sum()) / float(area)
            cx = float(np.mean(vb_occ)) / float(VI_BINS)
            cy = float(np.mean(ib_occ)) / float(VI_BINS)
            h_norm = hist / float(hist.max()) if hist.max() > 0 else hist
            nz = h_norm[occ]
            d_mean = float(np.mean(nz))
            d_std = float(np.std(nz))
            d_max = float(np.max(nz))
            bbox_area = max((vb_occ.max() - vb_occ.min() + 1) * (ib_occ.max() - ib_occ.min() + 1), 1)
            fill_rate = float(area) / float(bbox_area)
        else:
            sym_x = cx = cy = d_mean = d_std = d_max = fill_rate = 0.0

        out.update(
            vi_area=float(area),
            vi_perimeter=perimeter,
            vi_cx=cx,
            vi_cy=cy,
            vi_width=width,
            vi_height=height,
            vi_symmetry_x=sym_x,
            vi_fill_rate=fill_rate,
            vi_density_mean=d_mean,
            vi_density_std=d_std,
            vi_density_max=d_max,
        )
    return out


def extract_mcu_features(v: np.ndarray, i: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
    """提取 MCU 端 15 维特征向量（严格按 `MCU_FEATURE_NAMES` 顺序）。"""
    pw = compute_power(v, i)
    habs, hr, _ = compute_harmonics(i)
    vi = compute_vi_features(v, i, full=False)

    feat_map = {
        "y1_mag": pw["y1_mag"],
        "q_reactive": pw["q_reactive"],
        "h3_abs": habs[3],
        "v_rms": pw["v_rms"],
        "vi_eccentricity": vi["vi_eccentricity"],
        "h2_abs": habs[2],
        "hr9": hr[9],
        "h5_abs": habs[5],
        "hr3": hr[3],
        "h9_abs": habs[9],
        "vi_major_axis_angle": vi["vi_major_axis_angle"],
        "vi_symmetry_y": vi["vi_symmetry_y"],
        "vi_aspect_ratio": vi["vi_aspect_ratio"],
        "h7_abs": habs[7],
        "hr5": hr[5],
    }
    vec = np.array([feat_map[k] for k in MCU_FEATURE_NAMES], dtype=np.float64)
    return vec, pw


def extract_full_52_features(v: np.ndarray, i: np.ndarray) -> np.ndarray:
    """从一帧 640 点信号提取完整 52 维候选特征（用于 Step 2 特征筛选复现）。"""
    pw = compute_power(v, i)
    habs, hr, rel_phase = compute_harmonics(i)
    vi = compute_vi_features(v, i, full=True)

    feat_map: Dict[str, float] = {}
    for k in POWER_9_NAMES:
        feat_map[k] = pw[k]
    for h in range(1, 11):
        feat_map[f"h{h}_abs"] = habs[h]
    for h in range(2, 11):
        feat_map[f"hr{h}"] = hr[h]
        feat_map[f"phase{h}"] = rel_phase[h]
    for k in VI_15_NAMES:
        feat_map[k] = vi[k]

    return np.array([feat_map[k] for k in FULL_52_FEATURE_NAMES], dtype=np.float64)


def extract_cnn_input(i: np.ndarray, quantize_q7: bool = False) -> np.ndarray:
    """提取中间 1 个工频周期（索引 256..383）并归一化到 [-1, 1]。

    若 `quantize_q7=True`，进一步乘以 128 并裁剪为 int8（完全对应 C: `signal_proc_cnn_input`）。
    """
    iff = np.asarray(i, dtype=np.float64)
    mid = len(iff) // 2
    idx = mid - (mid % PERIOD)
    seg = iff[idx : idx + PERIOD].copy()
    seg -= float(np.mean(seg))
    max_abs = float(np.max(np.abs(seg)))
    if max_abs > 1e-12:
        seg /= max_abs
    else:
        seg[:] = 0.0

    if quantize_q7:
        q = np.rint(seg * CNN_QSCALE)
        return np.clip(q, -128, 127).astype(np.int8)
    return seg.astype(np.float32)
