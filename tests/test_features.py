"""Unit tests for NILM signal processing, feature extraction, and splits."""
from __future__ import annotations

import numpy as np

from nilm.config import load_single_load_config
from nilm.data.dataset import load_5cycle_dataset
from nilm.data.splits import split_temporal_block
from nilm.features.extractor import (
    FULL_52_FEATURE_NAMES,
    compute_vi_image,
    extract_full_52_features,
    extract_mcu_features,
)
from nilm.features.signal_proc import (
    FRAME_LEN,
    FrameStatus,
    check_frame_validity,
    compute_power_phasor,
    extract_cycle_waveform,
)


def test_pure_resistive_sine_power_and_validity() -> None:
    t = np.arange(FRAME_LEN) / 6400.0
    v = 220.0 * np.sqrt(2.0) * np.sin(2.0 * np.pi * 50.0 * t)
    i = 5.0 * np.sqrt(2.0) * np.sin(2.0 * np.pi * 50.0 * t)

    pw = compute_power_phasor(v, i)
    assert np.isclose(pw.v_rms, 220.0, rtol=1e-4)
    assert np.isclose(pw.i_rms, 5.0, rtol=1e-4)
    assert np.isclose(pw.p_active, 1100.0, rtol=1e-4)
    assert abs(pw.q_reactive) < 1e-3
    assert np.isclose(pw.pf, 1.0, atol=1e-5)

    status, _ = check_frame_validity(v, i)
    assert status == FrameStatus.OK


def test_frame_validity_edge_cases() -> None:
    t = np.arange(FRAME_LEN) / 6400.0
    v = 220.0 * np.sqrt(2.0) * np.sin(2.0 * np.pi * 50.0 * t)
    i = 5.0 * np.sqrt(2.0) * np.sin(2.0 * np.pi * 50.0 * t)

    # No voltage -> INVALID
    assert check_frame_validity(np.zeros_like(v), i)[0] == FrameStatus.INVALID
    # No load -> NO_LOAD
    assert check_frame_validity(v, np.zeros_like(i))[0] == FrameStatus.NO_LOAD
    # Switching transient in first 2 cycles -> INVALID
    i_trans = i.copy()
    i_trans[:256] = 0.0
    assert check_frame_validity(v, i_trans)[0] == FrameStatus.INVALID


def test_dataset_feature_parity_and_temporal_split() -> None:
    cfg = load_single_load_config()
    d = load_5cycle_dataset(cfg.data_path)

    for k in (0, 500, 2500, 6000):
        vec, _ = extract_mcu_features(d["frame_v"][k], d["frame_i"][k])
        rel = np.max(np.abs(vec - d["X_feat"][k]) / (1.0 + np.abs(d["X_feat"][k])))
        assert rel < 1e-6

        w = extract_cycle_waveform(d["frame_i"][k])
        assert w.shape == (128,)
        assert np.max(np.abs(w - d["X_wave"][k])) < 1e-6

    f52 = extract_full_52_features(d["frame_v"][500], d["frame_i"][500])
    assert f52.shape == (len(FULL_52_FEATURE_NAMES),)
    assert np.all(np.isfinite(f52))

    img = compute_vi_image(d["frame_v"][500], d["frame_i"][500])
    assert img.shape == (128, 128)
    assert 0.0 <= float(img.min()) <= float(img.max()) <= 1.0

    # Strict temporal split must have zero overlap between train, val, test
    sp = split_temporal_block(d["load"], gap_windows=5)
    assert set(sp.train).isdisjoint(sp.val)
    assert set(sp.train).isdisjoint(sp.test)
    assert set(sp.val).isdisjoint(sp.test)
