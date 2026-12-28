# -*- coding: utf-8 -*-
"""审计补充边界/异常路径测试：特征提取、部署推理、事件电量策略与总线区间积分。"""
import os
import unittest

import numpy as np

from nilm_jx import config as C
from nilm_jx.disaggregate import event_energy as ee
from nilm_jx.features import compact as CP
from nilm_jx.models import deploy as DEP

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class FeatureEdgeTests(unittest.TestCase):
    def test_empty_and_short_inputs_return_finite_vectors(self):
        self.assertEqual(CP.phase_features(np.array([]), np.array([])).shape, (27,))
        t = np.arange(8) / C.FS
        v = 230 * np.sin(2 * np.pi * 50 * t)
        i = np.ones(8) * 0.1
        f = CP.phase_features(v, i)
        self.assertEqual(f.shape, (27,))
        self.assertTrue(np.all(np.isfinite(f)))

    def test_zero_and_nan_inputs_are_sanitized(self):
        z = np.zeros(C.FS)
        f0 = CP.phase_features(z, z)
        self.assertTrue(np.all(np.isfinite(f0)))
        self.assertEqual(float(f0[1]), 0.0)  # pf=0 for all-zero
        v = np.zeros(C.FS)
        i = np.zeros(C.FS)
        v[10] = np.nan
        i[20] = np.inf
        f1 = CP.phase_features(v, i)
        self.assertTrue(np.all(np.isfinite(f1)))
        self.assertTrue(np.all(np.abs(f1) <= 1e6))

    def test_compact_is_prefix_of_phase27(self):
        rng = np.random.default_rng(7)
        n = C.FS
        t = np.arange(n) / C.FS
        v = 230 * np.sqrt(2) * np.sin(2 * np.pi * 50 * t) + rng.normal(0, 1, n)
        i = 2 * np.sqrt(2) * np.sin(2 * np.pi * 50 * t - 0.3) + rng.normal(0, 0.02, n)
        np.testing.assert_allclose(CP.compact_features(v, i), CP.phase_features(v, i)[:21], rtol=0, atol=0)


class DeployEdgeTests(unittest.TestCase):
    def test_model_predict_invariants_and_nonfinite_rejection(self):
        m = DEP.load_deploy_model(os.path.join(PKG_ROOT, "outputs", "models", "steady_all21_knn_deploy.json"))
        rng = np.random.default_rng(11)
        X = np.zeros((3, 27), dtype=np.float64)
        X[0, 1] = 1.0
        X[1, :] = rng.normal(0, 1, 27)
        r = DEP.predict_deploy(m, X[:, :21])
        self.assertEqual(r["probs"].shape[0], 3)
        np.testing.assert_allclose(r["probs"].sum(axis=1), np.ones(3), atol=1e-9)
        self.assertTrue(np.all(np.isfinite(r["score"])))
        # 非有限特征：Inf 传播时不接受（与 C 端严格拒绝语义在决策上保持一致）
        Xb = X[:1, :21].copy()
        Xb[0, 0] = np.nan
        rb = DEP.predict_deploy(m, Xb)
        self.assertFalse(bool(rb["accepted"][0]))


class EnergyPolicyEdgeTests(unittest.TestCase):
    def test_invalid_policies_raise(self):
        with self.assertRaises(ValueError):
            ee.event_energy_disaggregate([], off_match_policy="bad")
        with self.assertRaises(ValueError):
            ee.event_energy_disaggregate([], unknown_policy="bad")

    def test_empty_events_with_window(self):
        res = ee.event_energy_disaggregate([], windows={"s": (0, 3600)})
        self.assertEqual(res["summary"]["total_kwh_attributed"], 0.0)
        self.assertEqual(res["summary"]["n_events_input"], 0)

    def test_bus_step_hold_coverage_and_no_extrapolation(self):
        ev = [ee.EventRecord("s", 1.0, 3600.0, "ON", "A")]
        res = ee.event_energy_disaggregate(ev, windows={"s": (1.0, 2.0)})
        ee.attach_bus_comparison(res, {"s": {"t": [0, 10, 20], "p_bus": [3600, 1000, 0]}})
        self.assertAlmostEqual(res["summary"]["bus_total_kwh"], 0.001, places=6)
        self.assertEqual(res["summary"]["bus_compared_sessions"], 1)
        self.assertAlmostEqual(res["summary"]["attributed_share_of_bus_pct"], 100.0, places=3)
        # 窗口完全位于总线覆盖范围之外：不做外推，不产生虚假总线对比
        res2 = ee.event_energy_disaggregate(ev, windows={"s": (1.0, 2.0)})
        ee.attach_bus_comparison(res2, {"s": {"t": [10, 20], "p_bus": [100, 100]}})
        self.assertEqual(res2["summary"]["bus_compared_sessions"], 0)
        self.assertNotIn("bus_total_kwh", res2["summary"])

    def test_direction_and_min_power_boundaries(self):
        self.assertEqual(ee.normalize_direction("", -0.001), "OFF")
        self.assertEqual(ee.normalize_direction("MODE", 0.0), "MODE")
        ev = [ee.EventRecord("s", 0.0, 10.0, "ON", "A")]
        res = ee.event_energy_disaggregate(ev, windows={"s": (0.0, 10.0)}, min_power_w=10.0)
        self.assertEqual(res["summary"]["open_instances_end"], 0)
        self.assertEqual(res["summary"]["total_kwh_attributed"], 0.0)


if __name__ == "__main__":
    unittest.main()
