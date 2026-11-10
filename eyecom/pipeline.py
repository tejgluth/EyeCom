"""Gaze processing pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from .calibration import CalibrationModel
from .dwell import DwellClick
from .smoothing import DeadZone, EmaSmoother, clamp_point


@dataclass(frozen=True)
class GazeEvent:
    x: float
    y: float
    click: bool
    progress: float
    raw_x: float
    raw_y: float


class GazePipeline:
    def __init__(
        self,
        model: CalibrationModel,
        screen_size: Tuple[int, int] = (1280, 720),
        alpha: float = 0.35,
        deadzone: float = 8.0,
        dwell: Optional[DwellClick] = None,
    ):
        if screen_size[0] <= 0 or screen_size[1] <= 0:
            raise ValueError("screen size must be positive")
        self.model = model
        self.screen_size = screen_size
        self.smoother = EmaSmoother(alpha)
        self.deadzone = DeadZone(deadzone)
        self.dwell = dwell or DwellClick()
        self.last_seen: Optional[float] = None

    def reset(self) -> None:
        self.smoother.reset()
        self.deadzone.reset()
        self.dwell.reset()
        self.last_seen = None

    def lost(self, now: float, grace: float = 0.3) -> None:
        """Call when no eye was found. Short blinks keep the cursor; longer gaps restart the dwell."""
        if self.last_seen is not None and now - self.last_seen > grace:
            self.reset()

    def process(self, features: Sequence[float], now: float) -> GazeEvent:
        self.last_seen = now
        raw_x, raw_y = self.model.predict(features)
        raw_x, raw_y = clamp_point(raw_x, raw_y, *self.screen_size)
        sx, sy = self.smoother.update(raw_x, raw_y)
        x, y = self.deadzone.apply(sx, sy)
        x, y = clamp_point(x, y, *self.screen_size)
        click = self.dwell.update(x, y, now)
        progress = self.dwell.progress(x, y, now)
        return GazeEvent(x=x, y=y, click=click, progress=progress, raw_x=raw_x, raw_y=raw_y)
