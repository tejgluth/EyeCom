"""Frame rate and battery helpers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Tuple

from ..config import PowerConfig

THERMAL = Path("/sys/class/thermal/thermal_zone0/temp")


def read_temperature(path: Path = THERMAL) -> Optional[float]:
    try:
        return int(path.read_text()) / 1000.0
    except (OSError, ValueError):
        return None


class FrameRateGovernor:
    """Lower the frame rate when the gaze is steady or the Pi is hot."""

    def __init__(self, config: PowerConfig, full_fps: float, steady_after: float = 0.4):
        self.config, self.full, self.steady_after = config, full_fps, steady_after
        self.limit = full_fps
        self._anchor: Optional[Tuple[float, float]] = None
        self._since = 0.0

    def set_temperature(self, celsius: Optional[float]) -> None:
        if celsius is None:
            return
        # wait for 3 degrees of cooling before stepping back up
        margin = 3.0 if self.limit < self.full else 0.0
        if celsius >= self.config.hot_c or (self.limit == self.config.hot_fps and celsius >= self.config.hot_c - margin):
            self.limit = self.config.hot_fps
        elif celsius >= self.config.warm_c - margin:
            self.limit = self.config.warm_fps
        else:
            self.limit = self.full

    def fps(self, cursor: Optional[Tuple[float, float]], radius: float, now: float) -> float:
        if cursor is None or self._anchor is None or math.dist(cursor, self._anchor) > radius:
            self._anchor, self._since = cursor, now
            return self.limit
        steady = now - self._since >= self.steady_after
        return min(self.limit, self.config.steady_fps) if steady else self.limit


class Battery:
    """Battery voltage through an ADS1115 and a 100k/100k divider."""

    def __init__(self, config: PowerConfig, bus=None):
        if bus is None:
            from smbus2 import SMBus

            bus = SMBus(1)
        self.bus, self.config = bus, config

    def volts(self) -> float:
        # Channel 0 against ground, +/-4.096 V range, continuous, 128 samples a second.
        self.bus.write_i2c_block_data(self.config.battery_address, 0x01, [0xC2, 0x83])
        high, low = self.bus.read_i2c_block_data(self.config.battery_address, 0x00, 2)
        raw = (high << 8) | low
        if raw >= 0x8000:
            raw -= 0x10000
        return raw * 4.096 / 32768 * 2

    def is_low(self) -> bool:
        return self.volts() < self.config.battery_low_v
