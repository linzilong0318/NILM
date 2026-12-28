"""Active load state machine & per-appliance energy (Wh) disaggregation."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass


@dataclass
class ActiveLoad:
    channel: int
    device: str
    power_w: float
    on_time: float
    confidence: float


class LoadStateManager:
    """Tracks concurrently running loads per breaker channel and integrates Wh energy."""

    def __init__(self) -> None:
        self.active: dict[int, list[ActiveLoad]] = defaultdict(list)
        self.energy_wh: dict[str, float] = defaultdict(float)
        self.duration_s: dict[str, float] = defaultdict(float)

    def on_event(
        self,
        channel: int,
        event_type: str,
        device: str,
        delta_p: float,
        timestamp: float,
        confidence: float = 1.0,
    ) -> None:
        if event_type == "on":
            self.active[channel].append(
                ActiveLoad(
                    channel=channel,
                    device=device,
                    power_w=abs(delta_p),
                    on_time=timestamp,
                    confidence=confidence,
                )
            )
        elif event_type == "off":
            running = self.active.get(channel, [])
            if not running:
                return
            # Match the active load whose power is closest to |delta_p|
            target_p = abs(delta_p)
            best_idx = min(range(len(running)), key=lambda i: abs(running[i].power_w - target_p))
            load = running.pop(best_idx)
            dt = max(0.0, timestamp - load.on_time)
            self.duration_s[load.device] += dt
            self.energy_wh[load.device] += load.power_w * dt / 3600.0

    def finalize(self, end_timestamp: float) -> dict[str, dict[str, float]]:
        """Close all still-running loads at `end_timestamp` and return energy summary."""
        for ch, running in list(self.active.items()):
            while running:
                load = running.pop()
                dt = max(0.0, end_timestamp - load.on_time)
                self.duration_s[load.device] += dt
                self.energy_wh[load.device] += load.power_w * dt / 3600.0

        return {
            dev: {
                "energy_wh": round(self.energy_wh[dev], 4),
                "duration_s": round(self.duration_s[dev], 2),
            }
            for dev in sorted(self.energy_wh, key=lambda d: -self.energy_wh[d])
        }
