"""Experiment: Multi-path vote-fused event detection on real 30-min JiaXing sessions.

Benchmarks Route B's 3-path event detectors (MeanShift, CUSUM with local backtrack,
5 Hz Transient Energy, vote2 = ms ∩ transient, vote3 = ms ∩ cusum ∩ transient)
against a single-path 5 Hz sliding-median baseline (Route A concept) on `PM_1127_A`
and `PM_1127_B` using both `standard (gap=10s)` and `expanded (gap=5s)` truth sets.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nilm.multi_load.fusion_event_detector import (
    evaluate_event_matches,
    postprocess_events,
    run_jiaxing_event_fusion,
)


def load_series_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = list(csv.DictReader(path.open("r", encoding="utf-8-sig")))
    t_col = "t" if "t" in rows[0] else "t_fine"
    p_col = "p_bus" if "p_bus" in rows[0] else "p_bus_fine"
    t = np.array([float(r[t_col]) for r in rows], dtype=np.float64)
    p = np.array([float(r[p_col]) for r in rows], dtype=np.float64)
    return t, p


def load_truth_csv(path: Path) -> np.ndarray:
    rows = list(csv.DictReader(path.open("r", encoding="utf-8-sig")))
    return np.array([float(r["t"]) for r in rows], dtype=np.float64)


def single_path_median_step_baseline(
    t5: np.ndarray, p5: np.ndarray, win_bins: int = 10, min_power_w: float = 20.0
) -> list[tuple[float, float]]:
    """Single-path sliding median step detector (Route A StepEventDetector concept on 5 Hz)."""
    n = p5.size
    raw: list[tuple[float, float]] = []
    i = win_bins
    while i < n - win_bins:
        dp = float(np.median(p5[i : i + win_bins]) - np.median(p5[i - win_bins : i]))
        if abs(dp) >= min_power_w:
            raw.append((float(t5[i]), dp))
            i += win_bins  # refractory cooldown
        else:
            i += 1
    return postprocess_events(raw, t5, p5, min_abs_dp=min_power_w, nms_gap_s=5.0, step_min_w=0.0)


def main() -> None:
    print("=" * 84)
    print("JiaXing NILM Experiment 2: 3-Path Vote-Fused Event Detection (PM_1127_A & PM_1127_B)")
    print("=" * 84)

    ev_dir = ROOT / "data" / "jiaxing" / "events"
    sessions = ("PM_1127_A", "PM_1127_B")
    methods = ("single_median_5hz", "mean_shift", "cusum", "transient", "vote2", "vote3")

    summary: dict[str, object] = {}
    for tier in ("standard", "expanded"):
        print(f"\n--- Ground Truth Tier: {tier} (6 s one-to-one matching) ---")
        print(f"{'Method':<20s} {'TP':>4s} {'FP':>4s} {'FN':>4s} {'Prec':>7s} {'Rec':>7s} {'F1':>7s} {'FDR':>7s} {'R@3s':>7s}")
        print("-" * 74)
        tier_res: dict[str, dict[str, float]] = {}

        for m in methods:
            tp = fp = fn = 0
            rec3_hits = truth_total = 0
            for s in sessions:
                t1, p1 = load_series_csv(ev_dir / f"{s}_1hz.csv")
                t5, p5 = load_series_csv(ev_dir / f"{s}_5hz.csv")
                truth_t = load_truth_csv(ev_dir / f"truth_{s}_{tier}.csv")

                if m == "single_median_5hz":
                    evs = single_path_median_step_baseline(t5, p5)
                else:
                    evs = run_jiaxing_event_fusion(t1, p1, t5, p5)[m]

                met = evaluate_event_matches([e[0] for e in evs], truth_t, tol_s=6.0)
                tp += int(met["tp"])
                fp += int(met["fp"])
                fn += int(met["fn"])
                rec3_hits += int(round(met["recall_3s"] * len(truth_t)))
                truth_total += len(truth_t)

            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            fdr = fp / (tp + fp) if (tp + fp) else 0.0
            r3 = rec3_hits / truth_total if truth_total else 0.0
            tier_res[m] = {
                "tp": tp, "fp": fp, "fn": fn,
                "precision": prec, "recall": rec, "f1": f1, "fdr": fdr, "recall_3s": r3,
            }
            print(f"{m:<20s} {tp:4d} {fp:4d} {fn:4d} {prec:7.4f} {rec:7.4f} {f1:7.4f} {fdr:7.4f} {r3:7.4f}")
        summary[tier] = tier_res

    out_dir = ROOT / "artifacts" / "jiaxing"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "events_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
