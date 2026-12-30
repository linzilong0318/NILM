"""27-dim low-resource steady-state features with time-shift-invariant harmonic phase.

Integrated from the JiaXing NILM algorithm route (`liuzhuo_feature/nilm_algo`) to
complement `src/nilm/features/extractor.py` (Route A, 5-cycle lookup DFT + 2 KB V-I
bitmap):
  - Zero-crossing interpolated 128-pt cycle-average DFT (no 6400-pt FFT/STFT/wavelet).
  - Time-shift-invariant relative harmonic phase: `dphi_k = angle(X_k) - k * angle(X_1)`.
  - Window-length-invariant half-wave asymmetry (`halfwave` via 64-pt half-cycle shift).
  - Analytic 2x2 V-I covariance geometry (`vi_major`, `vi_minor`, `vi_aspect`, `vi_q1..q4`).
  - Bit-level numerical parity (`max abs err < 1e-6`) with `edge_mcu_static/src/nilm_features.c`.
"""
from __future__ import annotations

import numpy as np

COMPACT_FEATURE_NAMES: tuple[str, ...] = (
    "logQ", "pf", "abs_pf", "q_over_s", "form_i",
    "h3_ratio", "h5_ratio", "h7_ratio", "h9_ratio", "h11_ratio", "h13_ratio", "h15_ratio",
    "thd_i",
    "zero_frac", "halfwave", "conduction_angle",
    "vi_major", "vi_q1", "vi_q2", "vi_q3", "vi_q4",
)
PHASE_EXTRA_NAMES: tuple[str, ...] = (
    "h2_cos", "h3_cos", "h3_sin", "h5_sin", "vi_minor", "vi_aspect",
)
PHASE27_FEATURE_NAMES: tuple[str, ...] = COMPACT_FEATURE_NAMES + PHASE_EXTRA_NAMES
PHASE27_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(PHASE27_FEATURE_NAMES)}

# C99 int16 ADC scaling constants used by `edge_mcu_static` (±1024 V / ±64 A)
EDGE_V_SCALE: float = 1024.0 / 32767.0
EDGE_I_SCALE: float = 64.0 / 32767.0


def find_rising_zero_crossings(v: np.ndarray) -> np.ndarray:
    """Linearly interpolated rising-edge zero-crossing indices of voltage."""
    v = np.asarray(v, dtype=np.float64)
    if v.size < 3:
        return np.zeros(0, dtype=np.float64)
    idx = np.where((v[:-1] <= 0.0) & (v[1:] > 0.0))[0]
    if idx.size == 0:
        return np.zeros(0, dtype=np.float64)
    denom = v[idx + 1] - v[idx]
    safe_denom = np.where(np.abs(denom) > 1e-12, denom, 1.0)
    frac = np.where(np.abs(denom) > 1e-12, -v[idx] / safe_denom, 0.0)
    return idx + np.clip(frac, 0.0, 1.0)


def cycle_start_indices(v: np.ndarray, samples_per_cycle: int = 128) -> tuple[np.ndarray, float]:
    """Estimate actual samples-per-cycle via median rising zero-crossing spacing."""
    zc = find_rising_zero_crossings(v)
    if zc.size < 3:
        n_cyc = v.size // samples_per_cycle
        return np.arange(n_cyc, dtype=int) * samples_per_cycle, float(samples_per_cycle)
    diffs = np.diff(zc)
    valid = diffs[(diffs > samples_per_cycle * 0.5) & (diffs < samples_per_cycle * 1.5)]
    spc = float(np.median(valid)) if valid.size else float(samples_per_cycle)
    starts = np.floor(zc[:-1]).astype(int)
    starts = starts[(starts >= 0) & (starts < v.size)]
    return starts, spc


def resample_cycles(
    x: np.ndarray, starts: np.ndarray, spc_float: float, n_out: int = 128
) -> np.ndarray:
    """Resample each detected cycle into an `(n_cycles, n_out)` matrix."""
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


def cycle_average_waveforms(
    v: np.ndarray, i: np.ndarray, n_out: int = 128
) -> dict[str, object]:
    """Compute voltage-zero-crossing synchronized cycle-averaged V/I waveforms."""
    v = np.asarray(v, dtype=np.float64)
    i = np.asarray(i, dtype=np.float64)
    n = min(v.size, i.size)
    v, i = v[:n], i[:n]
    starts, spc = cycle_start_indices(v, samples_per_cycle=n_out)
    if starts.size < 2:
        return {"ic": np.zeros(n_out), "vc": np.zeros(n_out), "n_cyc": 0, "spc": spc, "ok": False}
    im = resample_cycles(i, starts, spc, n_out)
    vm = resample_cycles(v, starts, spc, n_out)
    keep = np.abs(im).sum(axis=1) > 0.0
    im, vm = im[keep], vm[keep]
    if im.shape[0] < 1:
        return {"ic": np.zeros(n_out), "vc": np.zeros(n_out), "n_cyc": 0, "spc": spc, "ok": False}
    return {
        "ic": im.mean(axis=0),
        "vc": vm.mean(axis=0),
        "n_cyc": int(im.shape[0]),
        "spc": float(spc),
        "ok": True,
    }


def dft_single_cycle(x: np.ndarray, n_harm: int = 15) -> tuple[np.ndarray, np.ndarray]:
    """Single-cycle integer harmonic DFT returning `(amplitudes, phases)` for h=1..n_harm."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    spec = np.fft.rfft(x - x.mean())
    amps = np.zeros(n_harm, dtype=np.float64)
    phases = np.zeros(n_harm, dtype=np.float64)
    for k in range(1, n_harm + 1):
        if k < spec.size:
            amps[k - 1] = 2.0 * abs(spec[k]) / n
            phases[k - 1] = float(np.angle(spec[k]))
    return amps, phases


def vi_covariance_geometry(i_norm: np.ndarray, v_norm: np.ndarray) -> dict[str, float]:
    """Compute 2x2 covariance principal axes and 4-quadrant fractions of normalized V-I."""
    n = min(i_norm.size, v_norm.size)
    if n < 16:
        return {k: 0.0 for k in ("vi_major", "vi_minor", "vi_aspect", "q1", "q2", "q3", "q4")}
    x = np.asarray(i_norm[:n], dtype=np.float64)
    y = np.asarray(v_norm[:n], dtype=np.float64)
    cov = np.cov(np.vstack([x, y]))
    evals = np.sort(np.linalg.eigvalsh(cov))[::-1]
    major = float(np.sqrt(max(evals[0], 0.0)))
    minor = float(np.sqrt(max(evals[1], 0.0)))
    tot = float(n)
    return {
        "vi_major": major,
        "vi_minor": minor,
        "vi_aspect": float(minor / (major + 1e-12)),
        "q1": float(np.sum((x > 0.0) & (y > 0.0))) / tot,
        "q2": float(np.sum((x < 0.0) & (y > 0.0))) / tot,
        "q3": float(np.sum((x < 0.0) & (y < 0.0))) / tot,
        "q4": float(np.sum((x > 0.0) & (y < 0.0))) / tot,
    }


def quantize_vi_int16(
    v: np.ndarray,
    i: np.ndarray,
    v_scale: float = EDGE_V_SCALE,
    i_scale: float = EDGE_I_SCALE,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize float V/I to int16 with half-away-from-zero rounding (matches C SIL)."""
    v_arr = np.nan_to_num(np.asarray(v, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    i_arr = np.nan_to_num(np.asarray(i, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    vq = np.clip(np.trunc(v_arr / v_scale + np.where(v_arr >= 0.0, 0.5, -0.5)), -32767, 32767)
    iq = np.clip(np.trunc(i_arr / i_scale + np.where(i_arr >= 0.0, 0.5, -0.5)), -32767, 32767)
    return vq.astype(np.int16), iq.astype(np.int16)


def extract_phase27_features(v: np.ndarray, i: np.ndarray, spc: int = 128) -> np.ndarray:
    """Extract the 27-dim compact + harmonic-phase steady-state feature vector.

    Matches `nilm_jx/features/compact.py::phase_features` and
    `edge_mcu_static/src/nilm_features.c::nilm_compact_extract_i16` to `< 1e-6`.
    """
    v = np.asarray(v, dtype=np.float64)
    i = np.asarray(i, dtype=np.float64)
    n = min(v.size, i.size)
    out = np.zeros(len(PHASE27_FEATURE_NAMES), dtype=np.float64)
    if n <= 0:
        return out

    v = np.nan_to_num(v[:n], nan=0.0, posinf=0.0, neginf=0.0)
    i = np.nan_to_num(i[:n], nan=0.0, posinf=0.0, neginf=0.0)

    v_rms = float(np.sqrt(np.mean(v * v)))
    i_rms = float(np.sqrt(np.mean(i * i)))
    p_active = float(np.mean(v * i))
    s_app = float(v_rms * i_rms)
    q_react = float(np.sqrt(max(s_app * s_app - p_active * p_active, 0.0)))
    pf = float(p_active / s_app) if s_app > 1e-9 else 0.0

    vc = v - v.mean()
    ic = i - i.mean()
    i_abs = np.abs(ic)
    i_peak = float(i_abs.max())

    out[PHASE27_INDEX["logQ"]] = float(np.log10(abs(q_react) + 0.1))
    out[PHASE27_INDEX["pf"]] = pf
    out[PHASE27_INDEX["abs_pf"]] = abs(pf)
    out[PHASE27_INDEX["q_over_s"]] = float(abs(q_react) / (s_app + 1e-12))
    out[PHASE27_INDEX["form_i"]] = float(i_rms / (float(i_abs.mean()) + 1e-12))

    ca = cycle_average_waveforms(vc, ic, n_out=spc)
    if ca["ok"]:
        avg_ic = np.asarray(ca["ic"], dtype=np.float64)
        amps, phases = dft_single_cycle(avg_ic, n_harm=15)
        a1 = max(float(amps[0]), 1e-12)
        for k in (3, 5, 7, 9, 11, 13, 15):
            out[PHASE27_INDEX[f"h{k}_ratio"]] = float(amps[k - 1] / a1)
        out[PHASE27_INDEX["thd_i"]] = float(np.sqrt(np.sum(amps[1:] ** 2)) / a1)
        max_abs = float(np.abs(avg_ic).max()) + 1e-12
        out[PHASE27_INDEX["conduction_angle"]] = float(np.mean(np.abs(avg_ic) > 0.1 * max_abs))

        # Window-length-invariant half-wave asymmetry: shift cycle-avg current by SPC/2 (64 pts)
        m_half = avg_ic.size // 2
        ic_rms = float(np.sqrt(np.mean(ic * ic)))
        out[PHASE27_INDEX["halfwave"]] = float(
            np.mean(np.abs(avg_ic[:m_half] + avg_ic[m_half : 2 * m_half])) / (ic_rms + 1e-12)
        )

        # Time-shift-invariant harmonic phase: dphi_k = angle(X_k) - k * angle(X_1)
        for k in (2, 3, 5):
            dphi = float(phases[k - 1] - k * phases[0])
            if k == 2:
                out[PHASE27_INDEX["h2_cos"]] = float(np.cos(dphi))
            elif k == 3:
                out[PHASE27_INDEX["h3_cos"]] = float(np.cos(dphi))
                out[PHASE27_INDEX["h3_sin"]] = float(np.sin(dphi))
            elif k == 5:
                out[PHASE27_INDEX["h5_sin"]] = float(np.sin(dphi))

    out[PHASE27_INDEX["zero_frac"]] = float(np.mean(i_abs < 0.02 * (i_peak + 1e-12)))

    if n >= 16:
        ic_rms = float(np.sqrt(np.mean(ic * ic)))
        vc_rms = float(np.sqrt(np.mean(vc * vc)))
        g = vi_covariance_geometry(ic / (ic_rms + 1e-12), vc / (vc_rms + 1e-12))
        out[PHASE27_INDEX["vi_major"]] = g["vi_major"]
        out[PHASE27_INDEX["vi_q1"]] = g["q1"]
        out[PHASE27_INDEX["vi_q2"]] = g["q2"]
        out[PHASE27_INDEX["vi_q3"]] = g["q3"]
        out[PHASE27_INDEX["vi_q4"]] = g["q4"]
        out[PHASE27_INDEX["vi_minor"]] = g["vi_minor"]
        out[PHASE27_INDEX["vi_aspect"]] = g["vi_aspect"]

    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(out, -1e6, 1e6)


def extract_compact21_features(v: np.ndarray, i: np.ndarray, spc: int = 128) -> np.ndarray:
    """First 21 compact features (subset of `extract_phase27_features`)."""
    return extract_phase27_features(v, i, spc=spc)[: len(COMPACT_FEATURE_NAMES)]
