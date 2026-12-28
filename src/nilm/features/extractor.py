"""Feature extraction: 15-dim core MCU features, 52-dim full candidate features, and V-I images."""
from __future__ import annotations

import numpy as np

from nilm.features.signal_proc import PowerMetrics, compute_power_phasor, single_bin_dft

VI_BINS = 128

MCU_15_FEATURE_NAMES: list[str] = [
    "y1_mag", "q_reactive", "h3_abs", "v_rms", "vi_eccentricity",
    "h2_abs", "hr9", "h5_abs", "hr3", "h9_abs",
    "vi_major_axis_angle", "vi_symmetry_y", "vi_aspect_ratio", "h7_abs", "hr5",
]

POWER_9_NAMES: list[str] = [
    "i_rms", "v_rms", "p_active", "q_reactive", "s_apparent",
    "pf", "y1_real", "y1_imag", "y1_mag",
]
HARMONIC_28_NAMES: list[str] = (
    [f"h{h}_abs" for h in range(1, 11)]
    + [f"hr{h}" for h in range(2, 11)]
    + [f"phase{h}" for h in range(2, 11)]
)
VI_15_NAMES: list[str] = [
    "vi_area", "vi_perimeter", "vi_cx", "vi_cy", "vi_width", "vi_height",
    "vi_aspect_ratio", "vi_symmetry_x", "vi_symmetry_y", "vi_fill_rate",
    "vi_major_axis_angle", "vi_eccentricity",
    "vi_density_mean", "vi_density_std", "vi_density_max",
]
FULL_52_FEATURE_NAMES: list[str] = POWER_9_NAMES + HARMONIC_28_NAMES + VI_15_NAMES


def compute_harmonics(
    i: np.ndarray,
    relative_phase: bool = True,
) -> tuple[list[float], list[float], list[float]]:
    """Compute 1st..10th harmonic magnitudes, harmonic ratios hr2..10, and phases.

    Setting `relative_phase=True` computes sampling-start-invariant phases
    `wrap(phase_h - h * phase_1)`. Setting `False` reproduces the raw FFT phases
    used in the original repository (which behaved as uniform random noise).
    """
    iff = np.asarray(i, dtype=np.float64)
    ic = iff - float(np.mean(iff))
    scale = 2.0 / len(ic)

    habs = [0.0] * 11
    raw_phase = [0.0] * 11
    for h in range(1, 11):
        re, im = single_bin_dft(ic, h)
        habs[h] = scale * float(np.hypot(re, im))
        raw_phase[h] = float(np.arctan2(im, re))

    h1 = max(habs[1], 1e-12)
    hr = [0.0] * 11
    phases = [0.0] * 11
    for h in range(2, 11):
        hr[h] = habs[h] / h1
        if relative_phase:
            diff = raw_phase[h] - h * raw_phase[1]
            phases[h] = float(np.arctan2(np.sin(diff), np.cos(diff)))
        else:
            phases[h] = raw_phase[h]

    return habs, hr, phases


def compute_vi_image(v: np.ndarray, i: np.ndarray, bins: int = VI_BINS) -> np.ndarray:
    """Build normalized `(bins, bins)` float32 V-I Lissajous trajectory density image."""
    vf = np.asarray(v, dtype=np.float64)
    iff = np.asarray(i, dtype=np.float64)
    vmax = max(float(np.max(np.abs(vf))), 1e-12)
    imax = max(float(np.max(np.abs(iff))), 1e-12)

    vb = np.clip(np.floor((vf / vmax + 1.0) * (bins * 0.5)).astype(np.int32), 0, bins - 1)
    ib = np.clip(np.floor((iff / imax + 1.0) * (bins * 0.5)).astype(np.int32), 0, bins - 1)
    hist = np.zeros((bins, bins), dtype=np.float32)
    np.add.at(hist, (vb, ib), 1.0)
    peak = float(hist.max())
    if peak > 0.0:
        hist /= peak
    return hist


def compute_vi_features(
    v: np.ndarray,
    i: np.ndarray,
    full: bool = False,
    bins: int = VI_BINS,
) -> dict[str, float]:
    """Extract V-I trajectory bitmap geometry & closed-form 2x2 PCA features."""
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
    vb = np.clip(np.floor((vn + 1.0) * (bins * 0.5)).astype(np.int32), 0, bins - 1)
    ib = np.clip(np.floor((inorm + 1.0) * (bins * 0.5)).astype(np.int32), 0, bins - 1)

    if full:
        hist = np.zeros((bins, bins), dtype=np.float64)
        np.add.at(hist, (vb, ib), 1.0)
        occ = hist > 0
    else:
        occ = np.zeros((bins, bins), dtype=bool)
        occ[vb, ib] = True

    area = int(occ.sum())
    vb_occ, ib_occ = np.nonzero(occ)
    if area > 0:
        width = (vb_occ.max() - vb_occ.min() + 1) / float(bins)
        height = (ib_occ.max() - ib_occ.min() + 1) / float(bins)
        sym_y = float((occ & occ[::-1, :]).sum()) / float(area)
    else:
        width = height = sym_y = 0.0
    aspect = (width / height) if height > 1e-12 else 0.0

    # Analytic 2x2 covariance eigendecomposition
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

    feats: dict[str, float] = {
        "vi_aspect_ratio": aspect,
        "vi_symmetry_y": sym_y,
        "vi_major_axis_angle": angle,
        "vi_eccentricity": ecc,
    }

    if full:
        pad = np.zeros((bins + 2, bins + 2), dtype=bool)
        pad[1:-1, 1:-1] = occ
        edge = occ & (
            (~pad[:-2, 1:-1]) | (~pad[2:, 1:-1]) | (~pad[1:-1, :-2]) | (~pad[1:-1, 2:])
        )
        perimeter = float(edge.sum())
        if area > 0:
            sym_x = float((occ & occ[:, ::-1]).sum()) / float(area)
            cx = float(np.mean(vb_occ)) / float(bins)
            cy = float(np.mean(ib_occ)) / float(bins)
            h_norm = hist / float(hist.max()) if hist.max() > 0 else hist
            nz = h_norm[occ]
            d_mean, d_std, d_max = float(np.mean(nz)), float(np.std(nz)), float(np.max(nz))
            bbox = max((vb_occ.max() - vb_occ.min() + 1) * (ib_occ.max() - ib_occ.min() + 1), 1)
            fill_rate = float(area) / float(bbox)
        else:
            sym_x = cx = cy = d_mean = d_std = d_max = fill_rate = 0.0

        feats.update(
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
    return feats


def extract_mcu_features(v: np.ndarray, i: np.ndarray) -> tuple[np.ndarray, PowerMetrics]:
    """Extract the 15-dim core steady-state vector in exact MCU feature order."""
    pw = compute_power_phasor(v, i)
    habs, hr, _ = compute_harmonics(i, relative_phase=False)
    vi = compute_vi_features(v, i, full=False)

    fmap = {
        "y1_mag": pw.y1_mag,
        "q_reactive": pw.q_reactive,
        "h3_abs": habs[3],
        "v_rms": pw.v_rms,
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
    vec = np.array([fmap[name] for name in MCU_15_FEATURE_NAMES], dtype=np.float64)
    return vec, pw


def extract_full_52_features(
    v: np.ndarray,
    i: np.ndarray,
    relative_phase: bool = True,
) -> np.ndarray:
    """Extract the full 52-dim candidate feature vector (9 power + 28 harmonic + 15 V-I)."""
    pw = compute_power_phasor(v, i)
    habs, hr, phases = compute_harmonics(i, relative_phase=relative_phase)
    vi = compute_vi_features(v, i, full=True)

    fmap: dict[str, float] = {
        "i_rms": pw.i_rms,
        "v_rms": pw.v_rms,
        "p_active": pw.p_active,
        "q_reactive": pw.q_reactive,
        "s_apparent": pw.s_apparent,
        "pf": pw.pf,
        "y1_real": pw.y1_real,
        "y1_imag": pw.y1_imag,
        "y1_mag": pw.y1_mag,
    }
    for h in range(1, 11):
        fmap[f"h{h}_abs"] = habs[h]
    for h in range(2, 11):
        fmap[f"hr{h}"] = hr[h]
        fmap[f"phase{h}"] = phases[h]
    for k in VI_15_NAMES:
        fmap[k] = vi[k]

    return np.array([fmap[name] for name in FULL_52_FEATURE_NAMES], dtype=np.float64)
