"""事件识别关联、分实例状态与同窗电量回归。"""
import unittest

from nilm_jx.disaggregate import event_energy as ee


class RecognitionTests(unittest.TestCase):
    def test_time_pairs_are_one_to_one_and_prefer_nearest(self):
        events = [dict(session="s", t=t, dp=10, cls_truth="oracle") for t in (10, 11)]
        ee.merge_recognition(events, [dict(session="s", t=10.9, pred_class="A")])
        self.assertEqual([e.label for e in ee.parse_event_rows(events)], ["未知", "A"])

    def test_local_nearest_must_not_steal_only_match(self):
        events = [dict(session="s", t=t) for t in (2, 0)]
        rec = [dict(session="s", t=1.8, pred_class="A"), dict(session="s", t=3, pred_class="B")]
        ee.merge_recognition(events, rec)
        self.assertEqual([e["pred_class"] for e in events], ["B", "A"])

    def test_ids_are_scoped_nonempty_and_exact_first(self):
        events = [dict(session=s, event_id=i, t=t) for s, i, t in
                  [("x", "1", 0), ("y", "1", 1), ("y", "", 2), ("y", "", 10)]]
        rec = [dict(session=s, event_id=i, t=t, pred_class=l) for s, i, t, l in
               [("x", "1", 0, "A"), ("y", "1", 2, "B"), ("y", "", 10, "C")]]
        ee.merge_recognition(events, rec)
        self.assertEqual([e["pred_class"] for e in events], ["A", "B", "未知", "C"])

    def test_global_id_only_if_unique_and_guards_respected(self):
        events = [dict(session=s, event_id=i, t=2, dp=10, cls_truth="truth")
                  for s, i in [("x", 1), ("y", 1), ("x", 2), ("x", 3)]]
        rec = [dict(event_id=i, pred_class="A", is_accepted=i != 3) for i in (1, 2, 3)]
        ee.merge_recognition(events, rec)
        self.assertEqual([e.label for e in ee.parse_event_rows(events)], ["未知", "未知", "A", "未知"])

    def test_no_truth_fallback_for_empty_predictions_or_missing_matches(self):
        rows = [dict(session="s", t=0, dp=10, cls_truth="A", pred_class=""),
                dict(session="s", t=1, dp=10, cls_truth="B", pred_class="B",
                     accepted="1", guard_accepted="0")]
        self.assertEqual([e.label for e in ee.parse_event_rows(rows)], ["未知", "未知"])
        ee.merge_recognition(rows, [])
        self.assertFalse(any(e.accepted for e in ee.parse_event_rows(rows)))


class EnergyTests(unittest.TestCase):
    def run_events(self, rows, **kwargs):
        events = [ee.EventRecord("s", *r) for r in rows]
        return ee.event_energy_disaggregate(events, windows={"s": (0, 3600)}, **kwargs)

    def test_mode_does_not_move_energy_between_classes(self):
        res = self.run_events([(0, 100, "ON", "A"), (300, -80, "MODE", "B"),
                               (600, 120, "MODE", "B"), (900, 50, "MODE", "未知")],
                              unknown_policy="track")
        self.assertEqual(res["sessions"][0]["energy_by_class_kwh"], {"A": .1, "B": .1, "未知": .0375})
        self.assertEqual(res["event_rows"][1]["status"], "unmatched_off")

    def test_mode_decrease_requires_sufficient_instance_power(self):
        res = self.run_events([(0, 100, "ON", "A"), (100, 30, "ON", "A"),
                               (200, -90, "MODE", "A")])
        self.assertEqual(sorted(a["power_w"] for a in res["open_instances"]), [10, 30])

    def test_coincident_replacement_closes_old_instance_first(self):
        res = self.run_events([(0, 100, "ON", "A"), (1800, 90, "ON", "A"),
                               (1800, -90, "OFF", "A")])
        self.assertEqual(res["summary"]["total_kwh_attributed"], .095)

    def test_custom_unknown_and_off_mismatch(self):
        res = self.run_events([(0, 100, "ON", "A"), (200, 20, "ON", "?"),
                               (300, -20, "OFF", "A")], unknown_label="?")
        self.assertEqual(res["summary"]["n_events_by_status"]["ignored_unknown"], 1)
        self.assertEqual(res["diagnostics"]["same_class_off_outside_tolerance"], 1)

    def test_query_inside_one_sample_excludes_uncovered_sessions(self):
        events = [ee.EventRecord(s, 1, 3600, "ON", "A") for s in ("s", "other")]
        res = ee.event_energy_disaggregate(events, windows={"s": (1, 2), "other": (1, 2)})
        ee.attach_bus_comparison(res, {"s": {"t": [0, 10, 20], "p_bus": [3600, 1000, 0]}})
        self.assertEqual(res["summary"]["bus_total_kwh"], .001)
        self.assertEqual(res["summary"]["attributed_share_of_bus_pct"], 100)
        self.assertEqual(res["summary"]["bus_compared_sessions"], 1)

    def test_synthetic_year(self):
        self.assertTrue(ee.synthetic_validation()["all_pass"])


if __name__ == "__main__":
    unittest.main()
