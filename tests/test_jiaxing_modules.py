"""Unit tests for the integrated JiaXing NILM modules (Route B).

Covers:
  - 27-dim compact + time-shift-invariant harmonic phase features (`phase_compact.py`)
  - OpenSetKNN, DualDomainGuardedKNN, and few-shot enrollment (`open_set_knn.py`)
  - 3-path event detectors, robust vote fusion, and postprocessing (`fusion_event_detector.py`)
  - EventEnergyAccountant (`safe/ignore` vs `legacy/track`), FISTA, and median fusion (`disaggregation.py`)
"""
from __future__ import annotations

import numpy as np

from nilm.features.phase_compact import (
    PHASE27_FEATURE_NAMES,
    PHASE27_INDEX,
    extract_compact21_features,
    extract_phase27_features,
)
from nilm.models.open_set_knn import DualDomainGuardedKNN, OpenSetKNN
from nilm.multi_load.disaggregation import (
    EnergyEvent,
    EventEnergyAccountant,
    fista_nonneg_lasso,
    fuse_disagg_median,
)
from nilm.multi_load.fusion_event_detector import (
    CusumDetector,
    MeanShiftDetector,
    TransientEnergyDetector,
    evaluate_event_matches,
    merge_detection_votes_robust,
    postprocess_events,
)


def _synth_vi(
    n_cycles: int = 50,
    shift: int = 0,
    h3_amp: float = 0.3,
    h2_amp: float = 0.0,
    h5_amp: float = 0.12,
) -> tuple[np.ndarray, np.ndarray]:
    spc = 128
    n = n_cycles * spc
    t = (np.arange(n, dtype=np.float64) + shift) / spc
    w = 2.0 * np.pi * t
    v = 220.0 * np.sqrt(2.0) * np.sin(w)
    i = 5.0 * np.sqrt(2.0) * (
        np.sin(w - 0.2)
        + h3_amp * np.sin(3.0 * w + 0.5)
        + h2_amp * np.sin(2.0 * w)
        + h5_amp * np.sin(5.0 * w - 0.4)
    )
    return v, i


def test_phase27_time_shift_and_window_length_invariance() -> None:
    v0, i0 = _synth_vi(n_cycles=50, shift=0, h3_amp=0.3, h2_amp=0.15)
    v_shift, i_shift = _synth_vi(n_cycles=50, shift=37, h3_amp=0.3, h2_amp=0.15)
    v_half, i_half = _synth_vi(n_cycles=25, shift=0, h3_amp=0.3, h2_amp=0.15)

    f0 = extract_phase27_features(v0, i0)
    f_shift = extract_phase27_features(v_shift, i_shift)
    f_half = extract_phase27_features(v_half, i_half)

    assert f0.shape == (27,)
    assert extract_compact21_features(v0, i0).shape == (21,)
    assert len(PHASE27_FEATURE_NAMES) == 27

    # Time-shift invariance of relative harmonic phase (dphi_k = phi_k - k * phi_1)
    for col in ("h2_cos", "h3_cos", "h3_sin", "h5_sin", "h3_ratio", "thd_i"):
        idx = PHASE27_INDEX[col]
        assert abs(f0[idx] - f_shift[idx]) < 1e-2, f"{col} drifted under time shift"

    # Window-length invariance of fixed half-wave asymmetry (0.5 s vs 1.0 s)
    hw_idx = PHASE27_INDEX["halfwave"]
    assert f0[hw_idx] > 0.05  # non-zero due to 2nd harmonic
    assert abs(f0[hw_idx] - f_half[hw_idx]) < 1e-3


def test_dual_domain_guarded_knn_reject_only_and_enrollment() -> None:
    rng = np.random.default_rng(7)
    n_per_cls = 40
    X_a = rng.normal(loc=0.0, scale=0.2, size=(n_per_cls, 27))
    X_b = rng.normal(loc=3.0, scale=0.2, size=(n_per_cls, 27))
    X = np.vstack([X_a, X_b])
    y = np.array(["A"] * n_per_cls + ["B"] * n_per_cls)
    groups = np.array([f"g{i // 10}" for i in range(2 * n_per_cls)])

    model = DualDomainGuardedKNN(primary_topk=16, guard_topk=20, k=5, target_accept=0.95)
    model.fit(X, y, groups=groups)

    # In-distribution sample accepted and correctly classified
    p_in = model.predict_one(np.zeros(27))
    assert p_in.top1_label == "A"
    assert p_in.accepted

    # Out-of-distribution sample mimicking A on compact21 but far away on phase6!
    x_ood = np.zeros(27)
    x_ood[21:] = 8.0
    p_base = model.primary.predict_one(x_ood)
    p_guarded = model.predict_one(x_ood)
    assert p_base.top1_label == p_guarded.top1_label  # Guard NEVER alters top-1
    assert p_base.accepted and not p_guarded.accepted  # Guard vetoes OOD

    # Few-shot enrollment adds unseen class C
    knn = OpenSetKNN(topk=16, k=3).fit(X, y, groups=groups)
    X_c = rng.normal(loc=-4.0, scale=0.1, size=(3, 27))
    knn.enroll_samples(X_c, np.array(["C", "C", "C"]))
    assert knn.predict_one(np.full(27, -4.0)).top1_label == "C"


def test_three_path_event_detection_and_robust_vote_fusion() -> None:
    t1 = np.arange(0.0, 120.0, 1.0)
    t5 = np.arange(0.0, 120.0, 0.2)
    p1 = np.full_like(t1, 50.0)
    p5 = np.full_like(t5, 50.0)
    # Turn ON +500 W at t=30 s, turn OFF -500 W at t=80 s
    p1[t1 >= 30.0] += 500.0
    p1[t1 >= 80.0] -= 500.0
    p5[t5 >= 30.0] += 500.0
    p5[t5 >= 80.0] -= 500.0

    ms = [(e.t, e.dp) for e in MeanShiftDetector().detect(t1, p1, t5, p5)]
    cu = [(e.t, e.dp) for e in CusumDetector().detect(t1, p1, t5, p5)]
    tr = [(e.t, e.dp) for e in TransientEnergyDetector().detect(t5, p5)]

    vote3 = merge_detection_votes_robust([ms, cu, tr], tol_s=6.0)
    clean = postprocess_events(vote3, t5, p5, min_abs_dp=20.0, nms_gap_s=5.0, step_min_w=20.0)
    met = evaluate_event_matches([e[0] for e in clean], [30.0, 80.0], tol_s=3.0)
    assert met["tp"] == 2.0 and met["fp"] == 0.0 and met["fn"] == 0.0


def test_event_energy_safe_vs_legacy_and_same_timestamp_order() -> None:
    # Known class B turns OFF without ever turning ON while A is running ->
    # safe policy must NOT let B steal A's active instance!
    t0 = 1_700_000_000.0
    events = [
        EnergyEvent("s1", t0, 1000.0, "ON", "A", True),
        EnergyEvent("s1", t0 + 1800.0, -1000.0, "OFF", "B", True),
        EnergyEvent("s1", t0 + 3600.0, -1000.0, "OFF", "A", True),
    ]
    res_safe = EventEnergyAccountant(off_match_policy="safe", unknown_policy="ignore").run(events)
    res_legacy = EventEnergyAccountant(off_match_policy="legacy", unknown_policy="track").run(events)

    assert abs(res_safe["energy_by_class_kwh"]["A"] - 1.0) < 1e-6  # Full 1 hour = 1.0 kWh
    assert res_safe["stats"]["n_unmatched_off"] == 1
    assert abs(res_legacy["energy_by_class_kwh"]["A"] - 0.5) < 1e-6  # Stolen at 0.5 hour!
    assert res_legacy["stats"]["n_cross_class_off"] == 1


def test_fista_nonneg_lasso_and_availability_aware_median_fusion() -> None:
    rng = np.random.default_rng(0)
    D = rng.normal(size=(30, 4))
    D /= np.linalg.norm(D, axis=0, keepdims=True)
    s_true = np.array([2.5, 0.0, 1.8, 0.0])
    x = D @ s_true
    s_hat = fista_nonneg_lasso(D, x, lam_frac=0.01, n_iter=500)
    assert s_hat[0] > 2.0 and s_hat[2] > 1.3
    assert s_hat[1] < 0.2 and s_hat[3] < 0.2

    # Availability-aware fusion: branch 1 missing across all methods -> never inflate branch 0!
    m1 = np.array([[100.0, np.nan], [100.0, 200.0]])
    m2 = np.array([[120.0, np.nan], [120.0, 180.0]])
    bus = np.array([300.0, 300.0])
    fused, unassigned = fuse_disagg_median({"m1": m1, "m2": m2}, bus, return_unassigned=True)
    assert abs(fused[0, 0] - 110.0) < 1e-6 and fused[0, 1] == 0.0
    assert abs(unassigned[0] - 190.0) < 1e-6  # 300 - 110 stays unassigned!
    assert abs(fused[1].sum() - 300.0) < 1e-6 and abs(unassigned[1]) < 1e-6
