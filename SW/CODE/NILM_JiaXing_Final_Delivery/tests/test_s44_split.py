"""快速/常规分层必须沿用同会话的全精度一对一评测配对。"""
import unittest
from unittest.mock import patch

import numpy as np

from scripts import s44_audited_truth as audit


class TruthSplitTests(unittest.TestCase):
    def labels(self, *branches):
        t = np.arange(40.0)
        tf = np.arange(0.0, 40.0, .2)
        series = {"t": t, "p": np.zeros((len(t), len(branches))),
                  "t_fine": tf, "p_bus_fine": np.zeros_like(tf)}
        with patch.object(audit.S, "label_branch_steps", side_effect=branches):
            return audit.build_truth("s", series, gap=2)[1]

    def test_single_merged_group_has_no_external_edge(self):
        rows = self.labels(([10], [50]), ([12], [-120]))
        self.assertEqual(len(rows), 1)
        self.assertIsNone(rows[0]["same_branch_nearest_gap_s"])
        self.assertEqual(rows[0]["is_rapid_dual"], 0)
        self.assertEqual(rows[0]["pulse_edge"], 0)

    def test_gap_uses_original_branch_times_not_group_center(self):
        rows = self.labels(([10, 21], [50, -50]), ([12], [-120]))
        self.assertEqual([r["same_branch_nearest_gap_s"] for r in rows], [11, 11])
        self.assertEqual([r["is_rapid_dual"] for r in rows], [0, 0])

    def test_pulse_compares_signed_edges_on_the_same_branch(self):
        # 首组的合成阶跃为负，支路 1 实际上先正后负，间隔恰为 10 s。
        rows = self.labels(([10, 20], [50, -50]), ([12], [-120]))
        self.assertEqual([r["same_branch_nearest_gap_s"] for r in rows], [10, 10])
        self.assertEqual([r["is_rapid_dual"] for r in rows], [1, 1])
        self.assertEqual([r["pulse_edge"] for r in rows], [1, 0])

    def test_time_collision_counts_one_hit_per_session(self):
        rows = [{"is_rapid_dual": 1}, {"is_rapid_dual": 0}]
        truth = [(10., 20.), (18., 20.)]
        per_kind = audit.recall_by_kind([([(13., 20.)], truth, rows),
                                         ([(15., 20.)], truth, rows)])
        self.assertEqual(per_kind["normal"], {"n": 2, "tp": 1, "R": .5})
        self.assertEqual(per_kind["rapid_dual"], {"n": 2, "tp": 1, "R": .5})

    def test_no_rounded_timestamp_or_nonexistent_hits(self):
        rows = [{"is_rapid_dual": 0, "t_epoch": 10.0, "dp_w": 30.0}]
        det, truth = [(16., 30.)], [(9.9996, 30.)]
        per_kind = audit.recall_by_kind([(det, truth, rows)])
        self.assertEqual(per_kind["normal"]["tp"], 0)
        self.assertEqual(per_kind["rapid_dual"]["n"], 0)


if __name__ == "__main__":
    unittest.main()
