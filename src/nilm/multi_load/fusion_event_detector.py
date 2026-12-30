"""Multi-path complementary event detection, robust vote fusion, and 5 Hz verification.

Integrated from the JiaXing NILM algorithm route (`liuzhuo_feature/nilm_algo`) to
complement the single-path `StepEventDetector` in `src/nilm/multi_load/event_detector.py`:
  1. `MeanShiftDetector`: multi-scale (3/5/8 s) bilateral mean-shift + local MAD threshold.
  2. `CusumDetector`: two-sided CUSUM with local median backtrack and post-trigger baseline guard.
  3. `TransientEnergyDetector`: 5 Hz high-frequency envelope trigger for subtle steps.
  4. `merge_detection_votes_robust`: global cluster voting (`vote2 = ms ∩ transient`,
     `vote3 = ms ∩ cusum ∩ transient`) with direction consistency & amplitude-ratio gating.
  5. `postprocess_events`: `|ΔP| >= 20 W` + 5 Hz plateau confirmation + 5 s NMS.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


@dataclass(frozen=True)
class BusEvent:
    t: float
    dp: float
    direction: str = "ON"
    stat: float = 0.0
    confidence: float = 0.0
    detector: str = ""


def robust_sigma(x: np.ndarray, k: float = 3.5, iters: int = 3) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 5:
        return 0.0
    med = float(np.median(x))
    sig = 1.4826 * float(np.median(np.abs(x - med)))
    for _ in range(iters):
        if sig <= 1e-12:
            break
        mask = np.abs(x - med) <= k * sig
        if mask.sum() < 5:
            break
        med = float(np.median(x[mask]))
        sig = 1.4826 * float(np.median(np.abs(x[mask] - med)))
    return sig


def median_filter3(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.size < 3:
        return x.copy()
    pad = np.concatenate(([x[0]], x, [x[-1]]))
    return np.median(np.stack((pad[:-2], pad[1:-1], pad[2:]), axis=1), axis=1)


def movmean(x: np.ndarray, w: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    if w <= 0 or n == 0:
        return out
    w = min(int(w), n)
    c = np.concatenate(([0.0], np.cumsum(x, dtype=np.float64)))
    idx = np.arange(w - 1, n)
    out[idx] = (c[idx + 1] - c[idx + 1 - w]) / w
    return out


def rolling_median(x: np.ndarray, w: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n == 0:
        return x.copy()
    w = max(1, min(int(w), n))
    if w == 1:
        return x.copy()
    h = w // 2
    xp = np.concatenate((np.full(h, x[0]), x, np.full(w - 1 - h, x[-1])))
    return np.median(sliding_window_view(xp, w), axis=1)


def rolling_mad(x: np.ndarray, w: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    med = rolling_median(x, w)
    return rolling_median(np.abs(x - med), w)


def _split_stat(pm: np.ndarray, win: int, lag: int) -> tuple[np.ndarray, np.ndarray]:
    n = pm.size
    c = np.concatenate(([0.0], np.cumsum(pm, dtype=np.float64)))
    s = np.zeros(n, dtype=np.float64)
    i = np.arange(n)
    ok = (i + lag >= 0) & (i + lag + win <= n) & (i - lag - win >= 0) & (i - lag <= n)
    ii = i[ok]
    post = (c[ii + lag + win] - c[ii + lag]) / win
    pre = (c[ii - lag] - c[ii - lag - win]) / win
    s[ii] = post - pre
    return s, ok


def _group_peaks(
    mask: np.ndarray,
    stat: np.ndarray,
    t: np.ndarray,
    min_gap_s: float,
    thr: np.ndarray | None = None,
) -> list[tuple[int, float, float]]:
    n = stat.size
    v = np.abs(stat)
    cand = np.where(mask)[0]
    if cand.size == 0:
        return []
    peaks = [
        int(k)
        for k in cand
        if (k == 0 or v[k] >= v[k - 1]) and (k == n - 1 or v[k] > v[k + 1])
    ] or [int(k) for k in cand]

    if thr is not None:
        keys = {
            k: float(v[k] / max(thr[k], 1e-9)) if np.isfinite(thr[k]) else 0.0 for k in peaks
        }
    else:
        keys = {k: float(v[k]) for k in peaks}

    peaks.sort(key=lambda k: -keys[k])
    keep: list[int] = []
    for k in peaks:
        if all(abs(t[k] - t[j]) >= min_gap_s for j in keep):
            keep.append(k)
    keep.sort()
    return [(k, float(t[k]), float(stat[k])) for k in keep]


def refine_event_time(
    t_fine: np.ndarray | None,
    p_fine: np.ndarray | None,
    t_event: float,
    win_s: float = 4.0,
) -> tuple[float, float]:
    if t_fine is None or p_fine is None or len(t_fine) < 10:
        return float(t_event), float("nan")
    a = int(np.searchsorted(t_fine, t_event - win_s))
    b = int(np.searchsorted(t_fine, t_event + win_s, side="right"))
    if b - a < 5:
        return float(t_event), float("nan")
    d = np.diff(p_fine[a:b])
    if d.size == 0:
        return float(t_event), float("nan")
    k = int(np.argmax(np.abs(d)))
    return float(t_fine[a + k] + 0.5 * (t_fine[a + k + 1] - t_fine[a + k])), float(d[k])


def _finalize_events(
    raw: list[tuple[float, float, float, float]],
    t_fine: np.ndarray | None,
    p_fine: np.ndarray | None,
    detector_name: str,
    refine_win_s: float = 4.0,
) -> list[BusEvent]:
    out: list[BusEvent] = []
    for t0, dp, stat, thr in raw:
        t_ref, dpf = refine_event_time(t_fine, p_fine, t0, win_s=refine_win_s)
        if np.isfinite(dpf) and abs(dpf) > 0.0 and np.sign(dpf) == np.sign(dp):
            dp = 0.5 * dp + 0.5 * dpf
        ratio = abs(stat) / max(thr, 1e-9)
        conf = float(np.clip(0.5 + 0.5 * (ratio - 1.0) / 2.0, 0.05, 1.0))
        out.append(
            BusEvent(
                t=t_ref,
                dp=float(dp),
                direction="ON" if dp >= 0.0 else "OFF",
                stat=float(stat),
                confidence=conf,
                detector=detector_name,
            )
        )
    out.sort(key=lambda e: e.t)
    return out


class MeanShiftDetector:
    """Multi-scale bilateral mean-shift detector with local rolling-MAD threshold."""

    name = "mean_shift"

    def __init__(
        self,
        win_s: tuple[int, ...] | list[int] | int = (3, 5, 8),
        lag_s: int = 2,
        k_sigma: float = 4.0,
        abs_floor: float = 8.0,
        min_gap_s: float = 4.0,
        noise_win_s: int = 41,
    ) -> None:
        self.wins = tuple(int(w) for w in (win_s if isinstance(win_s, (list, tuple)) else (win_s,)))
        self.lag_s = int(lag_s)
        self.k_sigma = float(k_sigma)
        self.abs_floor = float(abs_floor)
        self.min_gap_s = float(min_gap_s)
        self.noise_win_s = int(noise_win_s)

    def detect(
        self,
        t: np.ndarray,
        p_bus: np.ndarray,
        t_fine: np.ndarray | None = None,
        p_fine: np.ndarray | None = None,
    ) -> list[BusEvent]:
        t = np.asarray(t, dtype=np.float64)
        p = np.asarray(p_bus, dtype=np.float64)
        if t.size == 0:
            return []
        pm = median_filter3(p)
        dp_diff = np.diff(pm, prepend=pm[0])
        sigma_p = 1.4826 * rolling_mad(dp_diff, self.noise_win_s) / np.sqrt(2.0)

        cand: list[tuple[float, float, float]] = []
        for w in self.wins:
            s, ok = _split_stat(pm, w, self.lag_s)
            thr = np.maximum(self.k_sigma * sigma_p * np.sqrt(2.0 / float(w)), self.abs_floor)
            thr[~ok] = np.inf
            for k, tp, st in _group_peaks(np.abs(s) > thr, s, t, self.min_gap_s, thr=thr):
                cand.append((float(tp), float(st), float(abs(st) / max(thr[k], 1e-9))))

        cand.sort(key=lambda r: -r[2])
        keep: list[tuple[float, float, float]] = []
        for tp, st, ratio in cand:
            if all(abs(tp - q[0]) >= self.min_gap_s for q in keep):
                keep.append((tp, st, ratio))
        keep.sort()
        raw = [(tp, st, st, abs(st) / max(ratio, 1e-9)) for tp, st, ratio in keep]
        return _finalize_events(raw, t_fine, p_fine, self.name)


class CusumDetector:
    """Two-sided CUSUM with local median backtrack and post-trigger baseline guard."""

    name = "cusum"

    def __init__(
        self,
        slack_w: float = 2.0,
        h: float = 2.0,
        min_dp_w: float = 8.0,
        min_gap_s: float = 2.0,
        ref_win_s: int = 20,
        local_backtrack: bool = True,
        lookback_s: int = 15,
        wloc: int = 2,
        ref_win_post: int = 3,
        hold_s: int = 4,
    ) -> None:
        self.slack_w = float(slack_w)
        self.h = float(h)
        self.min_dp_w = float(min_dp_w)
        self.min_gap_s = float(min_gap_s)
        self.ref_win_s = int(ref_win_s)
        self.local_backtrack = bool(local_backtrack)
        self.lookback_s = int(lookback_s)
        self.wloc = int(wloc)
        self.ref_win_post = int(ref_win_post)
        self.hold_s = int(hold_s)

    def detect(
        self,
        t: np.ndarray,
        p_bus: np.ndarray,
        t_fine: np.ndarray | None = None,
        p_fine: np.ndarray | None = None,
    ) -> list[BusEvent]:
        t = np.asarray(t, dtype=np.float64)
        x = median_filter3(np.asarray(p_bus, dtype=np.float64))
        n = x.size
        if n < 10:
            return []

        ref = float(np.median(x[: max(5, n // 50)]))
        gp = gn = 0.0
        raw: list[tuple[float, float, float, float]] = []

        wl = max(2, self.wloc)
        step = np.full(n, np.nan, dtype=np.float64)
        for k in range(wl, n):
            step[k] = float(np.median(x[k : min(n, k + wl)]) - np.median(x[k - wl : k]))

        last_i = -1
        guard = -1
        for i in range(n):
            xi = x[i]
            if not np.isfinite(xi):
                continue
            gp = max(0.0, gp + (xi - ref - self.slack_w))
            gn = max(0.0, gn + (ref - xi - self.slack_w))
            if gp > self.h or gn > self.h:
                pos = gp > self.h
                if self.local_backtrack:
                    lo = max(wl, last_i + 1, i - self.lookback_s)
                    seg = step[lo : i + 1]
                    cand = np.where(seg > 0.0)[0] if pos else np.where(seg < 0.0)[0]
                    if cand.size:
                        kk = lo + int(cand[np.argmax(np.abs(seg[cand]))])
                        dp = float(step[kk])
                    else:
                        kk = i
                        dp = float(xi - ref)
                else:
                    kk = i
                    dp = float(xi - ref)
                raw.append((float(t[kk]), dp, float(max(gp, gn)), self.h))
                gp = gn = 0.0
                last_i = i
                guard = i + self.hold_s
                ref = float(np.median(x[i : min(n, i + self.ref_win_post)]))
            elif gp <= 0.0 and gn <= 0.0 and i >= guard:
                ref = float(np.median(x[max(0, last_i, i - self.ref_win_s) : i + 1]))

        # Filter by |dp| >= min_dp_w and apply time NMS keeping largest |dp|
        valid = [r for r in raw if abs(r[1]) >= self.min_dp_w]
        valid.sort(key=lambda r: -abs(r[1]))
        keep: list[tuple[float, float, float, float]] = []
        for r in valid:
            if all(abs(r[0] - q[0]) >= self.min_gap_s for q in keep):
                keep.append(r)
        keep.sort(key=lambda r: r[0])
        return _finalize_events(keep, t_fine, p_fine, self.name)


class TransientEnergyDetector:
    """5 Hz high-frequency residual envelope trigger for fast / low-amplitude steps."""

    name = "transient"

    def __init__(
        self,
        hp_win_s: float = 0.8,
        env_win_s: float = 0.2,
        k_sigma: float = 3.0,
        min_energy: float = 1.0,
        min_abs_w: float = 2.0,
        min_gap_s: float = 3.0,
        lag_s: float = 1.0,
        dp_win_s: float = 1.0,
    ) -> None:
        self.hp_win_s = float(hp_win_s)
        self.env_win_s = float(env_win_s)
        self.k_sigma = float(k_sigma)
        self.min_energy = float(min_energy)
        self.min_abs_w = float(min_abs_w)
        self.min_gap_s = float(min_gap_s)
        self.lag_s = float(lag_s)
        self.dp_win_s = float(dp_win_s)

    def detect(self, t_fine: np.ndarray, p_fine: np.ndarray) -> list[BusEvent]:
        t5 = np.asarray(t_fine, dtype=np.float64)
        p5 = np.asarray(p_fine, dtype=np.float64)
        if t5.size < 20:
            return []
        res = float(np.median(np.diff(t5))) if t5.size > 2 else 0.2
        hp = max(3, int(round(self.hp_win_s / res)))
        ew = max(1, int(round(self.env_win_s / res)))
        base = rolling_median(p5, hp)
        env = movmean(np.abs(p5 - base), ew)
        env[~np.isfinite(env)] = 0.0
        sig = robust_sigma(env)
        thr = max(self.k_sigma * sig, self.min_energy)
        mask = env > thr
        if not mask.any():
            return []

        peaks = [
            int(k)
            for k in np.where(mask)[0]
            if 0 < k < env.size - 1 and env[k] >= env[k - 1] and env[k] >= env[k + 1]
        ]
        peaks.sort(key=lambda k: -env[k])
        keep: list[int] = []
        for k in peaks:
            if all(abs(t5[k] - t5[j]) >= self.min_gap_s for j in keep):
                keep.append(k)
        keep.sort()

        lag = max(1, int(round(self.lag_s / res)))
        w = max(2, int(round(self.dp_win_s / res)))
        out: list[BusEvent] = []
        for k in keep:
            a0, a1 = k + lag, k + lag + w
            b0 = k - lag - w
            if a0 < 0 or a1 > p5.size or b0 < 0:
                continue
            dp = float(np.median(p5[a0:a1]) - np.median(p5[b0 : b0 + w + 1]))
            if abs(dp) < self.min_abs_w:
                continue
            ratio = float(env[k]) / max(thr, 1e-9)
            conf = float(np.clip(0.5 + 0.5 * (ratio - 1.0) / 2.0, 0.05, 1.0))
            out.append(
                BusEvent(
                    t=float(t5[k]),
                    dp=dp,
                    direction="ON" if dp >= 0.0 else "OFF",
                    stat=float(env[k]),
                    confidence=conf,
                    detector=self.name,
                )
            )
        out.sort(key=lambda e: e.t)
        return out


def merge_detection_votes_robust(
    det_lists: list[list[tuple[float, float]]],
    tol_s: float = 6.0,
    prefer_index: int = 0,
    sign_consistent: bool = True,
    ratio_min: float = 0.05,
    span_factor: float = 1.5,
) -> list[tuple[float, float]]:
    """Unanimous global cluster vote fusion across multiple complementary detectors."""
    npath = len(det_lists)
    evs = [(float(t), float(dp), k) for k, lst in enumerate(det_lists) for t, dp in lst]
    if not evs:
        return []

    by_path: list[list[tuple[float, int, float]]] = [[] for _ in det_lists]
    for j, (tj, dpj, kj) in enumerate(evs):
        if np.isfinite(tj) and np.isfinite(dpj):
            by_path[kj].append((tj, j, dpj))
    for path in by_path:
        path.sort()
    times = [[r[0] for r in path] for path in by_path]

    cand: dict[tuple[int, ...], dict[str, object]] = {}
    for i, (ti, dpi, ki) in enumerate(evs):
        if not (np.isfinite(ti) and np.isfinite(dpi)):
            continue
        members: dict[int, tuple[int, float, float, float]] = {ki: (i, ti, dpi, 0.0)}
        ok = True
        for k in range(npath):
            if k == ki:
                continue
            best: tuple[float, int, float, float] | None = None
            start = bisect_left(times[k], ti - tol_s)
            stop = bisect_right(times[k], ti + tol_s)
            for tj, j, dpj in by_path[k][start:stop]:
                dt = abs(tj - ti)
                if dt > tol_s:
                    continue
                if sign_consistent and np.sign(dpj) != np.sign(dpi):
                    continue
                if ratio_min > 0.0 and min(abs(dpj), abs(dpi)) < ratio_min * max(abs(dpj), abs(dpi)):
                    continue
                if best is None or (dt, j) < best[:2]:
                    best = (dt, j, tj, dpj)
            if best is None:
                ok = False
                break
            members[k] = (best[1], best[2], best[3], best[0])
        if not ok:
            continue
        ts = [m[1] for m in members.values()]
        span = max(ts) - min(ts)
        if span > span_factor * tol_s + 1e-9:
            continue
        key = tuple(sorted(m[0] for m in members.values()))
        if key not in cand:
            cand[key] = {
                "members": members,
                "npath": len(members),
                "span": span,
                "resid": sum(m[3] for m in members.values()),
            }

    clusters = sorted(cand.values(), key=lambda c: (-int(c["npath"]), float(c["span"]), float(c["resid"])))
    used: set[int] = set()
    out: list[tuple[float, float]] = []
    for c in clusters:
        members = c["members"]  # type: ignore[assignment]
        ids = {m[0] for m in members.values()}
        if ids & used:
            continue
        used |= ids
        dps = [m[2] for m in members.values()]
        t_out = members[prefer_index][1] if prefer_index in members else float(np.median([m[1] for m in members.values()]))
        out.append((float(t_out), float(np.median(dps))))
    out.sort()
    return out


def postprocess_events(
    events: list[tuple[float, float]],
    t_fine: np.ndarray | None = None,
    p_fine: np.ndarray | None = None,
    min_abs_dp: float = 20.0,
    nms_gap_s: float = 5.0,
    step_min_w: float = 20.0,
    step_windows: tuple[tuple[float, float], tuple[float, float]] = ((-4.0, -1.0), (1.0, 4.0)),
    sign_check: bool = True,
) -> list[tuple[float, float]]:
    """Apply `|ΔP|` floor, 5 Hz plateau confirmation, and amplitude-priority time NMS."""
    kept: list[tuple[float, float]] = []
    has_fine = t_fine is not None and p_fine is not None and len(p_fine) >= 20
    t5 = np.asarray(t_fine, dtype=np.float64) if has_fine else None
    p5 = np.asarray(p_fine, dtype=np.float64) if has_fine else None

    for t, dp in events:
        t, dp = float(t), float(dp)
        if not (np.isfinite(t) and np.isfinite(dp)) or abs(dp) < min_abs_dp:
            continue
        if t5 is not None and p5 is not None and step_min_w > 0.0:
            pre = p5[np.searchsorted(t5, t + step_windows[0][0]) : np.searchsorted(t5, t + step_windows[0][1], side="right")]
            post = p5[np.searchsorted(t5, t + step_windows[1][0]) : np.searchsorted(t5, t + step_windows[1][1], side="right")]
            if min(pre.size, post.size) < 2 or not (np.isfinite(pre).all() and np.isfinite(post).all()):
                continue
            step = float(np.median(post) - np.median(pre))
            if abs(step) < step_min_w or (sign_check and np.sign(step) != np.sign(dp)):
                continue
        kept.append((t, dp))

    if nms_gap_s > 0.0 and kept:
        order = sorted(range(len(kept)), key=lambda idx: -abs(kept[idx][1]))
        sel: list[int] = []
        for idx in order:
            if all(abs(kept[idx][0] - kept[j][0]) >= nms_gap_s for j in sel):
                sel.append(idx)
        sel.sort()
        kept = [kept[idx] for idx in sel]
    kept.sort()
    return kept


def run_jiaxing_event_fusion(
    t_1hz: np.ndarray,
    p_1hz: np.ndarray,
    t_5hz: np.ndarray,
    p_5hz: np.ndarray,
) -> dict[str, list[tuple[float, float]]]:
    """Run the tuned JiaXing 3-path detectors and return `ms/cusum/transient/vote2/vote3`."""
    ms = MeanShiftDetector(win_s=(3, 5, 8), lag_s=2, k_sigma=4.0, abs_floor=8.0, min_gap_s=4.0).detect(
        t_1hz, p_1hz, t_5hz, p_5hz
    )
    cu = CusumDetector(
        slack_w=2.0, h=2.0, min_dp_w=8.0, min_gap_s=2.0,
        local_backtrack=True, lookback_s=15, wloc=2, ref_win_post=3, hold_s=4,
    ).detect(t_1hz, p_1hz, t_5hz, p_5hz)
    tr = TransientEnergyDetector(
        hp_win_s=0.8, env_win_s=0.2, k_sigma=3.0, min_energy=1.0, min_abs_w=2.0, min_gap_s=3.0,
    ).detect(t_5hz, p_5hz)

    ms_l = [(e.t, e.dp) for e in ms]
    cu_l = [(e.t, e.dp) for e in cu]
    tr_l = [(e.t, e.dp) for e in tr]

    vote2_raw = merge_detection_votes_robust([ms_l, tr_l], tol_s=4.0, prefer_index=0)
    vote3_raw = merge_detection_votes_robust([ms_l, cu_l, tr_l], tol_s=6.0, prefer_index=0)

    return {
        "mean_shift": ms_l,
        "cusum": cu_l,
        "transient": tr_l,
        "vote2": postprocess_events(vote2_raw, t_5hz, p_5hz, min_abs_dp=20.0, nms_gap_s=5.0, step_min_w=20.0),
        "vote3": postprocess_events(vote3_raw, t_5hz, p_5hz, min_abs_dp=20.0, nms_gap_s=5.0, step_min_w=20.0),
    }


def evaluate_event_matches(
    detected_times: list[float] | np.ndarray,
    truth_times: list[float] | np.ndarray,
    tol_s: float = 6.0,
) -> dict[str, float]:
    """One-to-one nearest-time event matching returning TP/FP/FN, P/R/F1/FDR, and 3 s recall."""
    det = sorted(float(x) for x in detected_times)
    tru = sorted(float(x) for x in truth_times)
    pairs = [
        (abs(d - tr), i, j)
        for i, d in enumerate(det)
        for j, tr in enumerate(tru)
        if abs(d - tr) <= tol_s
    ]
    pairs.sort()
    used_d: set[int] = set()
    used_t: set[int] = set()
    dts: list[float] = []
    for dt, i, j in pairs:
        if i not in used_d and j not in used_t:
            used_d.add(i)
            used_t.add(j)
            dts.append(dt)

    tp = len(dts)
    fp = len(det) - tp
    fn = len(tru) - tp
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    fdr = fp / (tp + fp) if (tp + fp) else 0.0
    rec_3s = sum(1 for dt in dts if dt <= 3.0) / len(tru) if tru else 0.0
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "fdr": fdr,
        "recall_3s": rec_3s,
        "median_dt_s": float(np.median(dts)) if dts else float("nan"),
    }
