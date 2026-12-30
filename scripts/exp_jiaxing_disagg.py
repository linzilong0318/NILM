"""Experiment: Dual-track disaggregation — event-driven energy & FISTA harmonic fusion.

Demonstrates:
  1. Event-driven class energy accounting (`safe + ignore` vs `legacy + track`) on
     the JiaXing detected multi-load event stream (`events_detected.csv`).
  2. Availability-aware 4-method robust median branch-power fusion (`A2_share`,
     `B_sparse`, `C_nmf_prior`, `D_synth` -> `fuse_disagg_median`) on `PM_1127_A`
     and `PM_1127_B` against 6-branch ground truth.
  3. Self-contained FISTA non-negative L1 harmonic phasor sparse coding demo using
     real 6400 Hz waveforms from `data/jiaxing/raw_clips/`.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nilm.features.phase_compact import cycle_average_waveforms, dft_single_cycle
from nilm.multi_load.disaggregation import (
    EnergyEvent,
    EventEnergyAccountant,
    fista_nonneg_lasso,
    fuse_disagg_median,
)


def run_event_energy_comparison() -> dict[str, object]:
    ev_csv = ROOT / "data" / "jiaxing" / "disagg" / "events_detected.csv"
    rows = list(csv.DictReader(ev_csv.open("r", encoding="utf-8-sig")))

    def to_events(filter_pass: bool) -> list[EnergyEvent]:
        out: list[EnergyEvent] = []
        for r in rows:
            if filter_pass and r.get("verdict", "").strip() != "PASS":
                continue
            out.append(
                EnergyEvent(
                    session=r["session"].strip(),
                    t=float(r["t"]),
                    dp=float(r["dp"]),
                    direction=r.get("state_label") or r.get("direction") or "",
                    label=r.get("cls_truth", "").strip(),
                    accepted=bool(r.get("cls_truth", "").strip()),
                )
            )
        return out

    configs = [
        ("PASS_safe_ignore", True, "safe", "ignore"),
        ("PASS_legacy_track", True, "legacy", "track"),
        ("ALL_safe_ignore", False, "safe", "ignore"),
        ("ALL_legacy_track", False, "legacy", "track"),
    ]
    res: dict[str, object] = {}
    print("\n[1] Event-Driven Class Energy Accounting (Safe+Ignore vs Legacy+Track)")
    print(f"{'Scenario':<20s} {'Events':>6s} {'Attrib':>6s} {'UnmOFF':>6s} {'IgnUnk':>6s} {'Total kWh':>10s} {'Unk Share':>10s}")
    print("-" * 74)
    for name, f_pass, off_pol, unk_pol in configs:
        evs = to_events(f_pass)
        acc = EventEnergyAccountant(off_match_policy=off_pol, unknown_policy=unk_pol).run(evs)
        st = acc["stats"]
        res[name] = {
            "total_kwh": acc["total_kwh"],
            "unknown_kwh": acc["unknown_kwh"],
            "unknown_share": acc["unknown_share"],
            "stats": st,
            "top3_classes": list(acc["energy_by_class_kwh"].items())[:3],
        }
        print(
            f"{name:<20s} {st['n_events']:6d} {st['n_attributed']:6d} "
            f"{st['n_unmatched_off']:6d} {st['n_ignored_unknown']:6d} "
            f"{acc['total_kwh']:10.4f} {acc['unknown_share']:9.1%}"
        )
    return res


def run_four_method_fusion_eval() -> dict[str, object]:
    disagg_dir = ROOT / "data" / "jiaxing" / "disagg"
    print("\n[2] 4-Method Branch Power Disaggregation & Robust Median Fusion (6 Branches)")
    out: dict[str, object] = {}

    for sess in ("PM_1127_A", "PM_1127_B"):
        d = np.load(disagg_dir / f"{sess}_aligned.npz")
        p_true = np.asarray(d["P_true"], dtype=np.float64)
        p_bus = np.asarray(d["P_bus"], dtype=np.float64)
        methods = {
            "A2_share": np.asarray(d["A2_share"], dtype=np.float64),
            "B_sparse": np.asarray(d["B_sparse"], dtype=np.float64),
            "C_nmf_prior": np.asarray(d["C_nmf_prior"], dtype=np.float64),
            "D_synth": np.asarray(d["D_synth"], dtype=np.float64),
        }
        p_fused, unassigned = fuse_disagg_median(methods, p_bus, return_unassigned=True)

        print(f"  Session {sess} (N={p_true.shape[0]} s, 6 branches):")
        sess_metrics: dict[str, dict[str, float]] = {}
        for mname, pred in list(methods.items()) + [("Fused_Median", p_fused)]:
            mae = float(np.mean(np.abs(pred - p_true)))
            ss_res = float(np.sum((pred - p_true) ** 2))
            ss_tot = float(np.sum((p_true - p_true.mean()) ** 2)) + 1e-12
            r2 = 1.0 - ss_res / ss_tot
            sess_metrics[mname] = {"mae_w": mae, "r2": r2}
            print(f"    {mname:<14s} | MAE = {mae:7.2f} W | R² = {r2:6.4f}")
        sess_metrics["max_unassigned_w"] = {"value": float(np.nanmax(np.abs(unassigned)))}
        out[sess] = sess_metrics
    return out


def run_fista_harmonic_demo() -> dict[str, object]:
    """Build a 4-appliance harmonic phasor dictionary from real clips and solve with FISTA."""
    clips_dir = ROOT / "data" / "jiaxing" / "raw_clips"
    rows = list(csv.DictReader((clips_dir / "manifest.csv").open("r", encoding="utf-8-sig")))

    chosen_classes = ["LED照明", "电饭煲", "空调", "微波炉"]
    fps_complex = []
    powers = []
    names = []
    n_harm = 15

    for cls in chosen_classes:
        match = next(r for r in rows if r["true_class"].strip() == cls)
        ch = int(match["branch"])
        d = np.load(clips_dir / Path(match["clip_file"]).name)
        v = np.asarray(d[f"MCB{ch}_V"], dtype=np.float64)
        i = np.asarray(d[f"MCB{ch}_I"], dtype=np.float64)
        ca = cycle_average_waveforms(v - v.mean(), i - i.mean(), n_out=128)
        amps_i, ph_i = dft_single_cycle(np.asarray(ca["ic"]), n_harm=n_harm)
        _, ph_v = dft_single_cycle(np.asarray(ca["vc"]), n_harm=1)
        # Rotate each harmonic h by h * angle(V_1) into common voltage reference frame
        h_idx = np.arange(1, n_harm + 1)
        phasor = amps_i * np.exp(1j * (ph_i - h_idx * ph_v[0]))
        fps_complex.append(phasor)
        powers.append(float(np.mean(v * i)))
        names.append(cls)

    D_c = np.stack(fps_complex, axis=1)  # (H, K)
    norms = np.maximum(np.linalg.norm(D_c, axis=0), 1e-12)
    D_unit = D_c / norms[None, :]
    D_real = np.vstack([D_unit.real, D_unit.imag])  # (2H, K)

    # Synthesize concurrent mixture: 1x 电饭煲 + 1x 空调 (LED & 微波炉 OFF)
    true_weights = np.array([0.0, 1.0, 1.0, 0.0])
    x_mix_c = D_c @ true_weights
    x_mix_real = np.concatenate([x_mix_c.real, x_mix_c.imag])

    s_hat = fista_nonneg_lasso(D_real, x_mix_real, lam_frac=0.05, n_iter=400)
    s_phys = s_hat / norms
    p_true = true_weights * np.asarray(powers)
    p_est = s_phys * np.asarray(powers)

    print("\n[3] FISTA Non-Negative L1 Harmonic Phasor Disaggregation Demo (Real Clip Fingerprints)")
    for n, pt, pe in zip(names, p_true, p_est):
        print(f"  {n:<8s} | True Power = {pt:7.1f} W | FISTA Est = {pe:7.1f} W")
    return {
        "appliances": names,
        "true_power_w": p_true.tolist(),
        "fista_est_power_w": p_est.tolist(),
        "mae_w": float(np.mean(np.abs(p_est - p_true))),
    }


def main() -> None:
    print("=" * 80)
    print("JiaXing NILM Experiment 3: Event-Driven Energy & 4-Method FISTA Disaggregation")
    print("=" * 80)
    summary = {
        "event_energy": run_event_energy_comparison(),
        "four_method_fusion": run_four_method_fusion_eval(),
        "fista_demo": run_fista_harmonic_demo(),
    }
    out_dir = ROOT / "artifacts" / "jiaxing"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "disagg_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
