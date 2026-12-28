"""Physics-aware waveform augmentations for 1D current cycles."""
from __future__ import annotations

import numpy as np


def add_gaussian_noise(
    wave: np.ndarray,
    snr_db_range: tuple[float, float] = (25.0, 40.0),
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add white Gaussian noise at a random SNR (dB)."""
    rng = rng or np.random.default_rng()
    power = float(np.mean(wave.astype(np.float64) ** 2))
    if power <= 1e-12:
        return wave.copy()
    snr_db = float(rng.uniform(*snr_db_range))
    noise_std = np.sqrt(power / (10.0 ** (snr_db / 10.0)))
    return (wave + rng.normal(0.0, noise_std, size=wave.shape)).astype(np.float32)


def random_phase_shift(
    wave: np.ndarray,
    max_shift: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Circularly shift a full-cycle waveform to simulate arbitrary sampling phase."""
    rng = rng or np.random.default_rng()
    limit = len(wave) if max_shift is None else max_shift
    shift = int(rng.integers(-limit, limit + 1))
    return np.roll(wave, shift).astype(np.float32)


def random_scale(
    wave: np.ndarray,
    scale_range: tuple[float, float] = (0.95, 1.05),
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply slight amplitude perturbation."""
    rng = rng or np.random.default_rng()
    factor = float(rng.uniform(*scale_range))
    return (wave * factor).astype(np.float32)
