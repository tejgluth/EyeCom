"""Dwell-based click detection."""

from __future__ import annotations

import math
from typing import Optional, Tuple


class DwellClick:
    def __init__(self, dwell_time: float = 0.6, radius_px: float = 40.0, cooldown: float = 0.8):
        if dwell_time <= 0 or radius_px <= 0 or cooldown < 0:
            raise ValueError("invalid dwell parameters")
        self.dwell_time = float(dwell_time)
        self.radius = float(radius_px)
        self.cooldown = float(cooldown)
        self.anchor: Optional[Tuple[float, float]] = None
        self.start_t: Optional[float] = None
        self.last_click_t: Optional[float] = None

    def reset(self) -> None:
        self.anchor = None
        self.start_t = None
        self.last_click_t = None

    def _in_cooldown(self, now: float) -> bool:
        return self.last_click_t is not None and (now - self.last_click_t) < self.cooldown

    def progress(self, x: float, y: float, now: float) -> float:
        if self.anchor is None or self.start_t is None:
            return 0.0
        if self._in_cooldown(now):
            return 0.0
        dist = math.hypot(x - self.anchor[0], y - self.anchor[1])
        if dist > self.radius:
            return 0.0
        return min(1.0, max(0.0, (now - self.start_t) / self.dwell_time))

    def update(self, x: float, y: float, now: float) -> bool:
        if self._in_cooldown(now):
            self.anchor = (x, y)
            self.start_t = now
            return False
        if self.anchor is None or self.start_t is None:
            self.anchor = (x, y)
            self.start_t = now
            return False
        dist = math.hypot(x - self.anchor[0], y - self.anchor[1])
        if dist > self.radius:
            self.anchor = (x, y)
            self.start_t = now
            return False
        if (now - self.start_t) >= self.dwell_time:
            self.last_click_t = now
            self.anchor = (x, y)
            self.start_t = now
            return True
        return False
