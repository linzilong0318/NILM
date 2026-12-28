"""Core electrical signal processing (6400 Hz / 50 Hz integer-cycle DFT & phasor power).

All formulas are exact mirrors of `edge_mcu/signal/signal_proc.c` so features computed
in Python during cloud training match embedded C deployment within float32 precision.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from nilm.config import FrameThresholds

PERIOD = 128
CYCLES = 5
FRAME_LEN = PERIOD * CYCLES  # 640 samples = 100 ms @ 6400 Hz

# 128-point lookup table for exp(-j * 2*pi * k / 128)
_K = np.arange(PERIOD, dtype=np.float64)
_COS_LUT = np.cos(2.0 * np.pi * _K / PERIOD)
_SIN_LUT = -np.sin(2.0 * np.pi * _K / PERIOD)


class FrameStatus(IntEnum):
    OK = 0        # Steady state with active load
    NO_LOAD = 1   # Steady state without active load
    INVALID = 2   # Missing voltage or intra-frame switching transient


@dataclass(frozen=True)
class PowerMetrics:
    v_rms: float
    i_rms: float
    p_active: float
    q_reactive: float
    s_apparent: float
    pf: float
    y1_real: float
    y1_imag: float
    y1_mag: float
    v1_r: float
    v1_i: float
    i1_r: float
    i1_i: float


def single_bin_dft(x: np.ndarray, harmonic: int) -> tuple[float, float]:
    """Compute single-frequency DFT bin `sum_k x[k] * exp(-j*2*pi*h*k/128)`."""
    idx = (harmonic * np.arange(len(x))) & (PERIOD - 1)
    re = float(np.dot(x, _COS_LUT[idx]))
    im = float(np.dot(x, _SIN_LUT[idx]))
    return re, im


def compute_power_phasor(v: np.ndarray, i: np.ndarray) -> PowerMetrics:
    """Compute fundamental phasors, complex power S = 0.5 * V1 * conj(I1), and admittance Y1."""
    vf = np.asarray(v, dtype=np.float64)
    iff = np.asarray(i, dtype=np.float64)
    scale = 2.0 / len(vf)

    vr, vi = single_bin_dft(vf, 1)
    ir, ii = single_bin_dft(iff, 1)
    v1_r, v1_i = vr * scale, vi * scale
    i1_r, i1_i = ir * scale, ii * scale

    p_active = 0.5 * (v1_r * i1_r + v1_i * i1_i)
    q_reactive = 0.5 * (v1_i * i1_r - v1_r * i1_i)
    s_apparent = float(np.hypot(p_active, q_reactive))
    pf = (p_active / s_apparent) if s_apparent > 1e-10 else 0.0

    v1_sq = v1_r * v1_r + v1_i * v1_i
    if v1_sq > 1e-20:
        y1_real = (i1_r * v1_r + i1_i * v1_i) / v1_sq
        y1_imag = (i1_i * v1_r - i1_r * v1_i) / v1_sq
        y1_mag = float(np.hypot(i1_r, i1_i) / np.sqrt(v1_sq))
    else:
        y1_real = y1_imag = y1_mag = 0.0

    v_rms = float(np.sqrt(np.mean(vf * vf)))
    i_rms = float(np.sqrt(np.mean(iff * iff)))

    return PowerMetrics(
        v_rms=v_rms,
        i_rms=i_rms,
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


def check_frame_validity(
    v: np.ndarray,
    i: np.ndarray,
    thresholds: FrameThresholds | None = None,
) -> tuple[FrameStatus, dict[str, float | str]]:
    """Gate out no-voltage, intra-frame switching transients, and no-load frames."""
    thr = thresholds or FrameThresholds()
    vf = np.asarray(v, dtype=np.float64)
    iff = np.asarray(i, dtype=np.float64)

    v_rms = float(np.sqrt(np.mean(vf * vf)))
    i_rms = float(np.sqrt(np.mean(iff * iff)))
    p_mean = float(np.mean(vf * iff))
    i_mean = float(np.mean(iff))
    i_std = float(np.sqrt(max(float(np.mean(iff * iff)) - i_mean * i_mean, 0.0)))
    i_mean_abs = float(np.mean(np.abs(iff)))
    waveform_ratio = (i_std / i_mean_abs) if i_mean_abs > 1e-8 else 0.0

    info: dict[str, float | str] = {
        "v_rms": v_rms,
        "i_rms": i_rms,
        "p_mean": p_mean,
        "waveform_ratio": waveform_ratio,
        "cycle_dev": 0.0,
    }

    if v_rms < thr.v_rms_min:
        info["reason"] = "low_voltage"
        return FrameStatus.INVALID, info

    cyc = iff.reshape(CYCLES, PERIOD)
    cyc_rms = np.sqrt(np.mean(cyc * cyc, axis=1))
    cmean = float(np.mean(cyc_rms))
    dev = float((np.max(cyc_rms) - np.min(cyc_rms)) / cmean) if cmean > 1e-12 else 0.0
    info["cycle_dev"] = dev

    if dev > thr.cycle_dev_max:
        info["reason"] = "transient"
        return FrameStatus.INVALID, info

    if (i_rms > thr.i_rms_min) and (
        (p_mean > thr.p_active_min) or (waveform_ratio > thr.waveform_min)
    ):
        info["reason"] = "ok"
        return FrameStatus.OK, info

    info["reason"] = "no_load"
    return FrameStatus.NO_LOAD, info


def extract_cycle_waveform(i: np.ndarray, quantize_q7: bool = False) -> np.ndarray:
    """Extract the centered 1-cycle (128-point) normalized current waveform."""
    iff = np.asarray(i, dtype=np.float64)
    mid = len(iff) // 2
    start = mid - (mid % PERIOD)
    seg = iff[start : start + PERIOD].copy()
    seg -= float(np.mean(seg))
    max_abs = float(np.max(np.abs(seg)))
    if max_abs > 1e-12:
        seg /= max_abs
    else:
        seg[:] = 0.0

    if quantize_q7:
        return np.clip(np.rint(seg * 128.0), -128, 127).astype(np.int8)
    return seg.astype(np.float32)
