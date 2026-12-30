"""Dual-track energy disaggregation: event-driven accounting + FISTA sparse fusion.

Integrated from the JiaXing NILM algorithm route (`liuzhuo_feature/nilm_algo`) to
complement the minimal `LoadStateManager` in `src/nilm/multi_load/state_manager.py`:
  1. `EventEnergyAccountant`:
     - Multi-instance per-class state machine supporting `ON` / `OFF` / `MODE`.
     - Same-timestamp ordering: `OFF -> MODE -> ON` (prevents self-cancellation).
     - `safe` OFF matching (known-class OFF never steals another class's active instance)
       vs `legacy` fallback for side-by-side comparison.
     - `ignore` unknown policy (rejected/unknown events never pollute class energy) vs `track`.
     - Local-midnight interval splitting into calendar `day`/`week`/`month`/`year` buckets.
  2. `fista_nonneg_lasso`:
     - Fast Iterative Shrinkage-Thresholding Algorithm (Nesterov accelerated proximal gradient)
       for non-negative L1 harmonic phasor sparse disaggregation (`min 0.5||x - Ds||^2 + lam||s||_1, s>=0`).
  3. `fuse_disagg_median`:
     - Availability-aware multi-method robust median fusion with total-bus conservation and
       explicit `unassigned_w` residual tracking.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

DEFAULT_UNKNOWN = "未知"
_DIR_ORDER = {"OFF": 0, "MODE": 1, "ON": 2}


@dataclass(frozen=True)
class EnergyEvent:
    session: str
    t: float
    dp: float
    direction: str  # "ON", "OFF", or "MODE"
    label: str
    accepted: bool = True


@dataclass
class _ActiveInstance:
    cls: str
    power_w: float
    t_on: float


def normalize_direction(direction: str | None, dp: float) -> str:
    s = (direction or "").strip().upper()
    if any(k in s for k in ("OFF", "关", "断")):
        return "OFF"
    if any(k in s for k in ("MODE", "STEP", "模式", "档位")):
        return "MODE"
    if any(k in s for k in ("ON", "开", "合")):
        return "ON"
    return "ON" if float(dp) >= 0.0 else "OFF"


def _split_interval_by_local_day(
    t0: float, t1: float, tz_offset_hours: float = 8.0
) -> list[tuple[str, str, str, str, float]]:
    """Split `[t0, t1]` at local midnight into `(day, iso_week, month, year, dt_s)` slices."""
    if t1 <= t0:
        return []
    tz = timezone(timedelta(hours=tz_offset_hours))
    cur = t0
    out: list[tuple[str, str, str, str, float]] = []
    while cur < t1 - 1e-9:
        dt_obj = datetime.fromtimestamp(cur, tz=tz)
        next_day = datetime(dt_obj.year, dt_obj.month, dt_obj.day, tzinfo=tz) + timedelta(days=1)
        nxt = min(t1, next_day.timestamp())
        iso = dt_obj.isocalendar()
        out.append((
            dt_obj.strftime("%Y-%m-%d"),
            f"{iso[0]}-W{iso[1]:02d}",
            dt_obj.strftime("%Y-%m"),
            f"{dt_obj.year:04d}",
            nxt - cur,
        ))
        cur = nxt
    return out


class EventEnergyAccountant:
    """Production-grade event-driven class energy accountant with policy controls."""

    def __init__(
        self,
        off_match_policy: str = "safe",
        unknown_policy: str = "ignore",
        match_tol_rel: float = 0.5,
        match_tol_abs: float = 20.0,
        tz_offset_hours: float = 8.0,
        unknown_label: str = DEFAULT_UNKNOWN,
    ) -> None:
        if off_match_policy not in ("safe", "legacy"):
            raise ValueError(f"off_match_policy must be 'safe' or 'legacy', got {off_match_policy}")
        if unknown_policy not in ("ignore", "track"):
            raise ValueError(f"unknown_policy must be 'ignore' or 'track', got {unknown_policy}")
        self.off_match_policy = off_match_policy
        self.unknown_policy = unknown_policy
        self.match_tol_rel = float(match_tol_rel)
        self.match_tol_abs = float(match_tol_abs)
        self.tz_offset_hours = float(tz_offset_hours)
        self.unknown_label = unknown_label

    def run(
        self,
        events: list[EnergyEvent],
        session_bounds: dict[str, tuple[float, float]] | None = None,
    ) -> dict[str, object]:
        by_sess: dict[str, list[EnergyEvent]] = defaultdict(list)
        for ev in events:
            by_sess[ev.session].append(ev)

        energy_kwh: dict[str, float] = defaultdict(float)
        day_kwh: dict[tuple[str, str], float] = defaultdict(float)
        month_kwh: dict[tuple[str, str], float] = defaultdict(float)
        covered_days: set[str] = set()
        total_duration_s = 0.0

        stats = {
            "n_events": len(events),
            "n_attributed": 0,
            "n_unmatched_off": 0,
            "n_ignored_unknown": 0,
            "n_cross_class_off": 0,
        }

        for sess, evs in sorted(by_sess.items()):
            # Enforce deterministic same-timestamp ordering: OFF -> MODE -> ON
            evs_sorted = sorted(
                evs,
                key=lambda e: (e.t, _DIR_ORDER.get(normalize_direction(e.direction, e.dp), 1)),
            )
            t_start = evs_sorted[0].t
            t_end = evs_sorted[-1].t
            if session_bounds and sess in session_bounds:
                t_start = min(t_start, session_bounds[sess][0])
                t_end = max(t_end, session_bounds[sess][1])
            total_duration_s += max(0.0, t_end - t_start)

            active: dict[str, list[_ActiveInstance]] = defaultdict(list)
            t_prev = t_start

            def integrate(ta: float, tb: float) -> None:
                if tb <= ta:
                    return
                slices = _split_interval_by_local_day(ta, tb, self.tz_offset_hours)
                for day_k, _wk, mon_k, _yr, dt_s in slices:
                    covered_days.add(day_k)
                    for cls, insts in active.items():
                        p_tot = sum(inst.power_w for inst in insts)
                        if p_tot > 0.0:
                            e = p_tot * dt_s / 3_600_000.0
                            energy_kwh[cls] += e
                            day_kwh[(day_k, cls)] += e
                            month_kwh[(mon_k, cls)] += e

            for ev in evs_sorted:
                integrate(t_prev, ev.t)
                t_prev = ev.t

                direction = normalize_direction(ev.direction, ev.dp)
                raw_lbl = (ev.label or "").strip()
                is_unknown = (not ev.accepted) or (not raw_lbl) or (raw_lbl == self.unknown_label)
                cls = self.unknown_label if is_unknown else raw_lbl

                if is_unknown and self.unknown_policy == "ignore":
                    stats["n_ignored_unknown"] += 1
                    continue

                if direction == "ON":
                    active[cls].append(_ActiveInstance(cls=cls, power_w=abs(ev.dp), t_on=ev.t))
                    stats["n_attributed"] += 1
                elif direction == "MODE":
                    insts = active.get(cls, [])
                    if insts:
                        insts[-1].power_w = max(0.0, insts[-1].power_w + ev.dp)
                        if insts[-1].power_w <= 1e-6:
                            insts.pop()
                        stats["n_attributed"] += 1
                    elif ev.dp > 0.0 and not is_unknown:
                        active[cls].append(_ActiveInstance(cls=cls, power_w=abs(ev.dp), t_on=ev.t))
                        stats["n_attributed"] += 1
                elif direction == "OFF":
                    target_p = abs(ev.dp)
                    matched = self._pop_best_match(active, cls, target_p, is_unknown)
                    if matched == "same_class":
                        stats["n_attributed"] += 1
                    elif matched == "cross_class":
                        stats["n_attributed"] += 1
                        stats["n_cross_class_off"] += 1
                    else:
                        stats["n_unmatched_off"] += 1

            integrate(t_prev, t_end)

        total_kwh = float(sum(energy_kwh.values()))
        unknown_kwh = float(energy_kwh.get(self.unknown_label, 0.0))
        return {
            "total_kwh": total_kwh,
            "unknown_kwh": unknown_kwh,
            "unknown_share": unknown_kwh / total_kwh if total_kwh > 0 else 0.0,
            "energy_by_class_kwh": dict(sorted(energy_kwh.items(), key=lambda kv: -kv[1])),
            "daily_kwh": {f"{d}|{c}": v for (d, c), v in sorted(day_kwh.items())},
            "covered_days": len(covered_days),
            "duration_hours": total_duration_s / 3600.0,
            "stats": stats,
        }

    def _within_tol(self, p_inst: float, target_p: float) -> bool:
        tol = max(self.match_tol_abs, self.match_tol_rel * max(p_inst, target_p))
        return abs(p_inst - target_p) <= tol

    def _pop_best_match(
        self,
        active: dict[str, list[_ActiveInstance]],
        cls: str,
        target_p: float,
        is_unknown: bool,
    ) -> str:
        # 1) Same-class nearest power match within tolerance
        same = active.get(cls, [])
        if same:
            best_i = min(range(len(same)), key=lambda i: abs(same[i].power_w - target_p))
            if self._within_tol(same[best_i].power_w, target_p):
                same.pop(best_i)
                return "same_class"

        # 2) Cross-class fallback: allowed for unknown events, or in legacy mode
        if is_unknown or self.off_match_policy == "legacy":
            best_pair: tuple[float, str, int] | None = None
            for c_other, insts in active.items():
                for idx, inst in enumerate(insts):
                    if self._within_tol(inst.power_w, target_p):
                        diff = abs(inst.power_w - target_p)
                        if best_pair is None or diff < best_pair[0]:
                            best_pair = (diff, c_other, idx)
            if best_pair is not None:
                active[best_pair[1]].pop(best_pair[2])
                return "cross_class"

        return "unmatched"


def _spectral_norm_sq(D: np.ndarray, n_iter: int = 25) -> float:
    rng = np.random.default_rng(0)
    v = rng.normal(size=D.shape[1])
    v /= np.linalg.norm(v) + 1e-12
    L = 1.0
    for _ in range(n_iter):
        u = D.T @ (D @ v)
        L = float(np.linalg.norm(u))
        if L < 1e-12:
            return 1e-12
        v = u / L
    return max(L, 1e-12)


def fista_nonneg_lasso(
    D: np.ndarray,
    X: np.ndarray,
    lam_frac: float = 0.10,
    n_iter: int = 300,
    tol: float = 1e-8,
) -> np.ndarray:
    """Batch FISTA solving `min_{S>=0} 0.5 ||X - D S||_2^2 + lam ||S||_1`.

    Here `D` is `(2*H, K)` real-stacked harmonic phasor fingerprints (re/im) of K loads
    and `X` is `(2*H, T)` observed aggregate harmonic phasor vectors over T windows.
    """
    D = np.asarray(D, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
        squeeze = True
    else:
        squeeze = False

    L = _spectral_norm_sq(D)
    dtx = D.T @ X
    lam = np.maximum(lam_frac * np.max(np.abs(dtx), axis=0), 1e-12)

    S = np.zeros((D.shape[1], X.shape[1]), dtype=np.float64)
    Z = S.copy()
    t = 1.0
    dtd = D.T @ D

    for _ in range(n_iter):
        grad = dtd @ Z - dtx
        s_new = Z - grad / L
        # Proximal operator for non-negative L1: max(s_new - lam / L, 0)
        s_new = np.maximum(s_new - (lam / L)[None, :], 0.0)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        Z = s_new + ((t - 1.0) / t_new) * (s_new - S)
        delta = float(np.linalg.norm(s_new - S))
        S = s_new
        t = t_new
        if delta < tol * (float(np.linalg.norm(S)) + 1e-12):
            break

    return S[:, 0] if squeeze else S


def fuse_disagg_median(
    power_dict: dict[str, np.ndarray],
    bus: np.ndarray,
    clip_nonneg: bool = True,
    *,
    return_unassigned: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Availability-aware robust median fusion across multiple disaggregation methods.

    Each method supplies an `(N, K)` branch-power matrix. Missing (NaN/Inf) branch
    estimates are never shifted onto observable branches; when any branch is wholly
    missing at time `t`, total allocation is capped at `min(sum_obs, bus[t])` and the
    difference is reported in `unassigned_w`.
    """
    if not power_dict:
        raise ValueError("power_dict cannot be empty.")
    stack = np.stack([np.asarray(v, dtype=np.float64) for v in power_dict.values()], axis=0)
    b = np.asarray(bus, dtype=np.float64)
    if stack.ndim != 3 or stack.shape[2] == 0 or b.shape != (stack.shape[1],):
        raise ValueError("Methods must share shape (N, K) with K > 0 and bus shape (N,).")

    valid_bus = np.isfinite(b)
    b_pos = np.maximum(b, 0.0)
    finite = np.isfinite(stack)
    missing = ~finite.any(axis=0)

    if finite.all():
        med = np.median(stack, axis=0)
    else:
        work = stack.copy()
        work[~finite] = np.nan
        work[:, missing] = 0.0
        med = np.nanmedian(work, axis=0)

    if clip_nonneg:
        med = np.maximum(med, 0.0)

    row_sum = med.sum(axis=1)
    usable = valid_bus & (row_sum > 1e-9)
    budget = np.where(missing.any(axis=1), np.minimum(row_sum, b_pos), b_pos)

    out = np.zeros_like(med)
    out[usable] = med[usable] / row_sum[usable, None] * budget[usable, None]
    if return_unassigned:
        unassigned = np.where(valid_bus, b_pos - np.where(usable, budget, 0.0), np.nan)
        return out, unassigned
    return out
