"""Hart steady-state differential feature extraction for multi-load switching events."""
from __future__ import annotations

import numpy as np

from nilm.features.extractor import compute_harmonics
from nilm.features.signal_proc import compute_power_phasor

# 20-dim differential feature order matching the cloud LightGBM serving contract
DIFF_20_FEATURE_NAMES: list[str] = [
    "post_p", "post_q", "pre_q", "pre_p",
    "delta_i5_ratio", "delta_i3", "delta_p", "delta_q",
    "delta_i3_ratio", "delta_y_imag", "delta_s", "p_ratio",
    "delta_i7", "delta_i7_ratio", "delta_y_angle", "delta_y_mag",
    "delta_rms", "delta_i5", "delta_y_real", "delta_pf",
]


class DifferentialFeatureExtractor:
    """Computes `post - pre` steady-state electrical deltas across a load switching event."""

    @staticmethod
    def extract(
        v_pre: np.ndarray,
        i_pre: np.ndarray,
        v_post: np.ndarray,
        i_post: np.ndarray,
    ) -> dict[str, float]:
        pw_pre = compute_power_phasor(v_pre, i_pre)
        pw_post = compute_power_phasor(v_post, i_post)

        h_pre, hr_pre, _ = compute_harmonics(i_pre, relative_phase=False)
        h_post, hr_post, _ = compute_harmonics(i_post, relative_phase=False)

        delta_p = pw_post.p_active - pw_pre.p_active
        delta_q = pw_post.q_reactive - pw_pre.q_reactive
        delta_s = float(np.hypot(delta_p, delta_q))
        delta_pf = (delta_p / delta_s) if delta_s > 1e-9 else 0.0

        dy_real = pw_post.y1_real - pw_pre.y1_real
        dy_imag = pw_post.y1_imag - pw_pre.y1_imag
        dy_mag = float(np.hypot(dy_real, dy_imag))
        dy_angle = float(np.degrees(np.arctan2(dy_imag, dy_real)))
        p_ratio = (delta_p / pw_post.p_active) if abs(pw_post.p_active) > 1e-6 else 0.0

        return {
            "post_p": pw_post.p_active,
            "post_q": pw_post.q_reactive,
            "pre_q": pw_pre.q_reactive,
            "pre_p": pw_pre.p_active,
            "delta_i5_ratio": hr_post[5] - hr_pre[5],
            "delta_i3": h_post[3] - h_pre[3],
            "delta_p": delta_p,
            "delta_q": delta_q,
            "delta_i3_ratio": hr_post[3] - hr_pre[3],
            "delta_y_imag": dy_imag,
            "delta_s": delta_s,
            "p_ratio": p_ratio,
            "delta_i7": h_post[7] - h_pre[7],
            "delta_i7_ratio": hr_post[7] - hr_pre[7],
            "delta_y_angle": dy_angle,
            "delta_y_mag": dy_mag,
            "delta_rms": pw_post.i_rms - pw_pre.i_rms,
            "delta_i5": h_post[5] - h_pre[5],
            "delta_y_real": dy_real,
            "delta_pf": delta_pf,
        }

    @classmethod
    def to_vector_30(cls, feat_dict: dict[str, float]) -> np.ndarray:
        """Pack 20 active differential features + 10 reserved zeros for the cloud API."""
        vec = np.zeros(30, dtype=np.float64)
        for idx, name in enumerate(DIFF_20_FEATURE_NAMES):
            vec[idx] = float(feat_dict.get(name, 0.0))
        return vec
