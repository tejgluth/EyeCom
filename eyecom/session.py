"""Calibration and typing session shared by the glasses and simulator."""

from __future__ import annotations

from collections import deque
from statistics import median
from typing import Callable, Deque, List, Optional, Sequence, Tuple

from PIL import Image

from . import ui
from .adaptation import AdaptiveCalibration
from .calibration import CalibrationModel, CalibrationSample, make_grid
from .dwell import DwellClick
from .language import WordModel
from .pipeline import GazePipeline
from .typing import TypingBuffer

CALIBRATING, TYPING, PAUSED = "calibrating", "typing", "paused"


class Session:
    def __init__(
        self,
        screen_size: Tuple[int, int] = (1280, 720),
        fit: Callable = CalibrationModel.fit,
        calibration=None,
        dwell_time: float = 0.8,
        cooldown: float = 0.5,
        smoothing: float = 0.3,
        settle_time: float = 0.7,
        sample_time: float = 1.0,
        min_samples: int = 6,
        adapt: bool = False,
        on_calibrated: Optional[Callable] = None,
    ):
        self.size = screen_size
        self.fit = fit
        self.dwell_time, self.cooldown, self.smoothing = dwell_time, cooldown, smoothing
        self.settle_time, self.sample_time, self.min_samples = settle_time, sample_time, min_samples
        self.adapt = adapt
        self.on_calibrated = on_calibrated
        self.layout = ui.KeyboardLayout(*screen_size)
        self.words = WordModel()
        self.buffer = TypingBuffer()
        self.presses: List[str] = []
        self.cursor: Optional[Tuple[float, float]] = None
        self.progress = 0.0
        self.tracking = False
        self.message = ""
        self.pipeline: Optional[GazePipeline] = None
        self._flash: Optional[Tuple[Tuple[str, object], float]] = None
        self._recent: Deque[Tuple[float, Tuple[float, float]]] = deque()
        self._resume_to = TYPING
        if calibration is None:
            self.recalibrate()
        else:
            self._start_typing(calibration)

    def recalibrate(self) -> None:
        self.state = CALIBRATING
        self._points = make_grid(3, 3, margin=0.1)
        self._samples: List[CalibrationSample] = []
        self._collected: List[Sequence[float]] = []
        self._point_start: Optional[float] = None
        self._point_progress = 0.0

    def toggle_pause(self) -> None:
        if self.state == PAUSED:
            self.state = self._resume_to
            if self.state == CALIBRATING:
                self._restart_point()
        else:
            self._resume_to, self.state = self.state, PAUSED
        if self.pipeline:
            self.pipeline.reset()
        self.progress = 0.0

    @property
    def target(self) -> Optional[Tuple[float, float]]:
        """The calibration dot in pixels, while calibrating."""
        if self.state != CALIBRATING:
            return None
        nx, ny = self._points[len(self._samples)]
        return nx * self.size[0], ny * self.size[1]

    def update(self, features: Optional[Sequence[float]], now: float) -> None:
        self.tracking = features is not None
        if self._flash and now >= self._flash[1]:
            self._flash = None
        if self.state == CALIBRATING:
            self._update_calibration(features, now)
        elif self.state == TYPING:
            self._update_typing(features, now)

    def _restart_point(self) -> None:
        self._collected, self._point_start, self._point_progress = [], None, 0.0

    def _update_calibration(self, features, now: float) -> None:
        if self._point_start is None:
            self._point_start = now
        elapsed = now - self._point_start
        if features is not None and elapsed >= self.settle_time:
            self._collected.append(tuple(features))
        self._point_progress = min(1.0, elapsed / (self.settle_time + self.sample_time))
        if elapsed < self.settle_time + self.sample_time:
            return
        if len(self._collected) < self.min_samples:
            # keep showing the point until we get enough frames
            self._restart_point()
            return
        # median filters out blinks
        middle = [median(values) for values in zip(*self._collected)]
        self._samples.append(CalibrationSample(middle, self.target))
        self._restart_point()
        if len(self._samples) == len(self._points):
            try:
                calibration = self.fit(self._samples)
            except ValueError:
                self.message = "Calibration failed. Trying again."
                self.recalibrate()
                return
            self.message = ""
            if self.on_calibrated:
                self.on_calibrated(calibration)
            self._start_typing(calibration)

    def _start_typing(self, calibration) -> None:
        if self.adapt:
            calibration = AdaptiveCalibration(calibration, self.size)
        self.calibration = calibration
        x0, y0, x1, y1 = self.layout.bounds(("key", "A"))
        radius = 0.55 * min(x1 - x0, y1 - y0)
        self.pipeline = GazePipeline(
            calibration, self.size, alpha=self.smoothing, deadzone=self.size[1] / 120,
            dwell=DwellClick(self.dwell_time, radius, self.cooldown),
        )
        self.state = TYPING

    def _update_typing(self, features, now: float) -> None:
        if features is None:
            self.pipeline.lost(now)
            self.progress = 0.0
            return
        event = self.pipeline.process(features, now)
        self.cursor, self.progress = (event.x, event.y), event.progress
        if self.adapt:
            self._recent.append((now, self.calibration.base.predict(features)))
            while now - self._recent[0][0] > self.dwell_time * 0.6:
                self._recent.popleft()
        if event.click:
            target = self.layout.target_at(event.x, event.y)
            if target:
                self._press(target, now)

    def _press(self, target: Tuple[str, object], now: float) -> None:
        kind, value = target
        text = self.buffer.text
        if self.adapt:
            self.calibration.settle(value not in ("DEL", "CLR"))
        if kind == "word":
            suggestions = self.suggestions
            if value >= len(suggestions):
                return
            for _ in self.words.prefix(text):
                self.buffer.backspace()
            for char in suggestions[value] + " ":
                self.buffer.press("SPACE" if char == " " else char)
            self.presses.append(suggestions[value])
        else:
            if self.adapt:
                expected = self.words.confident_letter(text)
                if expected and expected[0] == value:
                    points = [p for _, p in self._recent]
                    middle = (median(p[0] for p in points), median(p[1] for p in points))
                    self.calibration.propose(middle, self.layout.center(target))
            self.buffer.press(value)
            self.presses.append(value)
        self._flash = (target, now + 0.2)

    @property
    def text(self) -> str:
        return self.buffer.text

    @property
    def suggestions(self) -> List[str]:
        return self.words.suggest(self.buffer.text, self.layout.suggestion_count)

    def render(self, mono: bool = False) -> Image.Image:
        if self.state == PAUSED:
            return ui.draw_message(self.size, ["PAUSED", self.buffer.text[-24:]])
        if self.state == CALIBRATING:
            return ui.draw_target(self.size, self.target, self._point_progress, self.tracking)
        return ui.draw_keyboard(
            self.layout, self.buffer.text, self.suggestions, self.cursor, self.progress,
            self._flash[0] if self._flash else None, self.tracking, mono,
        )
