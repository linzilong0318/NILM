"""相量参考、近邻边界及开放集计分的最小反例。"""
import unittest

import numpy as np

from nilm_jx.disaggregate import block_phasors, rotate_to_vref
from nilm_jx.disaggregate.synthesizer import _cycle_from_harm
from nilm_jx.models import deploy


class RegressionTests(unittest.TestCase):
    def test_common_time_shift_keeps_power_factor_and_harmonics(self):
        ph = np.array([2 - 1j, .3j, 0, 0, -.25 + .2j])
        wave = _cycle_from_harm(ph)
        harmonics = block_phasors(np.r_[wave, np.roll(wave, 23)], win=128, n_harm=5)
        theta = -2 * np.pi * 23 / 128
        aligned = rotate_to_vref(harmonics, [230, 230 * np.exp(1j * theta)])
        np.testing.assert_allclose(aligned, [ph, ph], atol=1e-12)

    def test_stable_distance_ties(self):
        d = np.random.default_rng(5).integers(0, 12, (60, 22))
        for k in (1, 5, 22):
            expected = np.argsort(d, axis=1, kind="stable")[:, :k]
            np.testing.assert_array_equal(deploy._stable_neighbors(d, k), expected)

    def test_group_calibration_and_invalid_window(self):
        with self.assertRaises(ValueError):
            deploy._knn_dist_scores_excluding_groups(np.eye(2), ["a", "a"])
        m = {"_proto": np.eye(2), "_idx": [0, 1], "_plab": np.arange(2),
             "_mean": np.zeros(2), "_scale": np.ones(2), "k": 1,
             "classes": ["a", "b"], "open_set": {"threshold": -10}}
        out = deploy.predict_deploy(m, np.array([[np.nan, 1], [0, 1], [1, np.inf]]))
        self.assertEqual(out["top1_label"], ["", "b", ""])
        self.assertEqual(out["accepted"].tolist(), [False, True, False])

    def test_known_rejection_is_an_error(self):
        rows = [{"true_class": truth, "c_accepted": accept, "c_pred": "a"}
                for truth, accept in [("a", 1), ("a", 0), ("x", 0), ("x", 1), ("", 1)]]
        report = deploy.open_set_counts(rows, "c", {"a"})
        self.assertEqual(report["known_rejected"], 1)
        self.assertEqual(report["unknown_rejected"], 1)
        self.assertEqual(report["accepted_accuracy"], .5)
        self.assertEqual(report["open_set_accuracy"], .5)
        self.assertIsNone(deploy.open_set_counts([], "c", {"a"})["open_set_accuracy"])
