"""Step-based power/RMS event detector for concurrent multi-load NILM."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StepEvent:
    channel: int
    event_type: str  # "on" or "off"
    timestamp: float
    bin_index: int
    delta_p: float
    delta_rms: float
    pre_p: float
    post_p: float


class StepEventDetector:
    """Sliding median step detector with refractory cooldown, hold check, and WBF merge."""

    def __init__(
        self,
        fs: int = 6400,
        bin_size: int = 640,
        min_power_w: float = 20.0,
        window_bins: int = 5,
        refractory_bins: int = 5,
        min_hold_bins: int = 5,
        merge_window_bins: int = 20,
    ) -> None:
        self.fs = fs
        self.bin_size = bin_size
        self.min_power_w = min_power_w
        self.window = window_bins
        self.refractory = refractory_bins
        self.min_hold = min_hold_bins
        self.merge_window = merge_window_bins

    def compute_bins(
        self, v: np.ndarray, i: np.ndarray, ts: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_bins = min(len(v), len(i)) // self.bin_size
        if n_bins == 0:
            empty = np.array([], dtype=np.float64)
            return empty, empty, empty

        n = n_bins * self.bin_size
        vb = np.asarray(v[:n], dtype=np.float64).reshape(n_bins, self.bin_size)
        ib = np.asarray(i[:n], dtype=np.float64).reshape(n_bins, self.bin_size)
        p_bins = np.mean(vb * ib, axis=1)
        rms_bins = np.sqrt(np.mean(ib * ib, axis=1))
        if ts is not None and len(ts) >= n:
            t_bins = np.asarray(ts[:n], dtype=np.float64).reshape(n_bins, self.bin_size).mean(axis=1)
        else:
            dt = self.bin_size / float(self.fs)
            t_bins = (np.arange(n_bins, dtype=np.float64) + 0.5) * dt
        return t_bins, p_bins, rms_bins

    def detect(
        self, v: np.ndarray, i: np.ndarray, ts: np.ndarray | None = None, channel: int = 1
    ) -> list[StepEvent]:
        t_bins, p_bins, rms_bins = self.compute_bins(v, i, ts)
        w = self.window
        n = len(p_bins)
        if n < w * 3:
            return []

        raw: list[StepEvent] = []
        last_trigger = -self.refractory - 1

        for k in range(w, n - max(w, self.min_hold)):
            if k - last_trigger <= self.refractory:
                continue
            pre_p = float(np.median(p_bins[k - w : k]))
            post_p = float(np.median(p_bins[k : k + w]))
            dp = post_p - pre_p
            if abs(dp) < self.min_power_w:
                continue

            # Persistence filter: power must stay shifted for at least `min_hold` bins
            hold_slice = p_bins[k : k + self.min_hold] - pre_p
            if dp > 0 and np.median(hold_slice) < 0.5 * self.min_power_w:
                continue
            if dp < 0 and np.median(hold_slice) > -0.5 * self.min_power_w:
                continue

            pre_rms = float(np.median(rms_bins[k - w : k]))
            post_rms = float(np.median(rms_bins[k : k + w]))
            raw.append(
                StepEvent(
                    channel=channel,
                    event_type="on" if dp > 0 else "off",
                    timestamp=float(t_bins[k]),
                    bin_index=k,
                    delta_p=dp,
                    delta_rms=post_rms - pre_rms,
                    pre_p=pre_p,
                    post_p=post_p,
                )
            )
            last_trigger = k

        return self._merge_nearby(raw)

    def _merge_nearby(self, events: list[StepEvent]) -> list[StepEvent]:
        """Merge same-type candidate triggers within `merge_window` bins (WBF-style)."""
        if not events:
            return []
        merged: list[StepEvent] = []
        cluster: list[StepEvent] = [events[0]]

        def flush(group: list[StepEvent]) -> StepEvent:
            if len(group) == 1:
                return group[0]
            weights = np.array([abs(e.delta_p) for e in group], dtype=np.float64)
            best = group[int(np.argmax(weights))]
            total_dp = group[-1].post_p - group[0].pre_p
            return StepEvent(
                channel=best.channel,
                event_type=best.event_type,
                timestamp=float(np.average([e.timestamp for e in group], weights=weights)),
                bin_index=best.bin_index,
                delta_p=float(total_dp),
                delta_rms=group[-1].delta_rms,
                pre_p=group[0].pre_p,
                post_p=group[-1].post_p,
            )

        for ev in events[1:]:
            prev = cluster[-1]
            if ev.event_type == prev.event_type and (ev.bin_index - prev.bin_index) <= self.merge_window:
                cluster.append(ev)
            else:
                merged.append(flush(cluster))
                cluster = [ev]
        merged.append(flush(cluster))
        return merged
