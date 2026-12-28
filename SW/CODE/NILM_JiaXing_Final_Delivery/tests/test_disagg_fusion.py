"""支路融合异常输入与交付会话回归。"""
import unittest
from pathlib import Path

import numpy as np

from nilm_jx.fusion import fuse_disagg_median


class TestDisaggFusion(unittest.TestCase):
    def test_no_estimate_no_fabricated_loads(self):
        a = np.array([[0, 0], [-1, -2], [np.nan, np.inf], [1e-11, 1e-12]])
        out, residual = fuse_disagg_median(
            {"a": a, "b": a}, [10, 20, 30, 40], return_unassigned=True)
        np.testing.assert_array_equal(out, np.zeros_like(a))
        np.testing.assert_array_equal(residual, [10, 20, 30, 40])

    def test_missing_methods_and_branches(self):
        methods = {"a": [[np.inf, 1], [np.nan, 4], [np.nan, 8]],
                   "b": [[2, 3], [-np.inf, 6], [np.nan, 10]]}
        out, residual = fuse_disagg_median(
            methods, [12, 12, 6], return_unassigned=True)
        np.testing.assert_allclose(out, [[6, 6], [0, 5], [0, 6]])
        np.testing.assert_allclose(residual, [0, 7, 0])
        np.testing.assert_allclose(out.sum(axis=1) + residual, [12, 12, 6])

    def test_missing_bus_is_distinct_from_zero(self):
        methods = {"a": np.ones((5, 2)), "b": np.ones((5, 2))}
        out, residual = fuse_disagg_median(
            methods, [0, -1, np.nan, -np.inf, np.inf], return_unassigned=True)
        np.testing.assert_array_equal(out, np.zeros((5, 2)))
        np.testing.assert_array_equal(residual, [0, 0, np.nan, np.nan, np.nan])

    def test_dimensions(self):
        for methods, bus in [({}, []), ({"a": [1, 2]}, [1, 2]),
                             ({"a": [[]]}, [1]), ({"a": [[1, 2]]}, [2, 3])]:
            with self.assertRaises(ValueError):
                fuse_disagg_median(methods, bus)

    def test_delivered_sessions(self):
        directory = Path(__file__).resolve().parents[1] / "outputs" / "disagg"
        for session in ("PM_1127_A", "PM_1127_B"):
            with self.subTest(session=session):
                methods = {}
                for method in ("A2_share", "B_sparse", "C_nmf_prior", "D_synth"):
                    with np.load(directory / f"{session}_{method}.npz") as data:
                        methods[method] = data["P_hat"].astype(float)
                        if method == "B_sparse":
                            bus = data["P_bus"].astype(float)
                med = np.maximum(np.median(list(methods.values()), axis=0), 0)
                total = med.sum(axis=1, keepdims=True)
                self.assertTrue(np.all(total > 1e-9))
                baseline = med / total * np.maximum(bus[:, None], 0)
                np.testing.assert_array_equal(fuse_disagg_median(methods, bus), baseline)


if __name__ == "__main__":
    unittest.main()
