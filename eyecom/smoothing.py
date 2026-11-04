"""Cursor smoothing and clamping."""

from __future__ import annotations

from collections import deque
from typing import Deque, Optional, Tuple


def clamp_point(x: float, y: float, width: int, height: int) -> Tuple[float, float]:
    if width <= 0 or height <= 0:
        raise ValueError("screen dimensions must be positive")
    return (min(max(0.0, x), width - 1.0), min(max(0.0, y), height - 1.0))


class EmaSmoother:
    def __init__(self, alpha: float = 0.35):
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.value: Optional[Tuple[float, float]] = None

    def update(self, x: float, y: float) -> Tuple[float, float]:
        if self.value is None:
            self.value = (x, y)
            return self.value
        px, py = self.value
        self.value = (
            px + self.alpha * (x - px),
            py + self.alpha * (y - py),
        )
        return self.value

    def reset(self) -> None:
        self.value = None


class MovingMedianFilter:
    def __init__(self, window: int = 5):
        if window < 1:
            raise ValueError("window must be positive")
        self.window = window
        self.samples: Deque[Tuple[float, float]] = deque(maxlen=window)

    def update(self, x: float, y: float) -> Tuple[float, float]:
        self.samples.append((x, y))
        xs = sorted(p[0] for p in self.samples)
        ys = sorted(p[1] for p in self.samples)
        mid = len(xs) // 2
        if len(xs) % 2:
            return (xs[mid], ys[mid])
        return ((xs[mid - 1] + xs[mid]) / 2.0, (ys[mid - 1] + ys[mid]) / 2.0)

    def reset(self) -> None:
        self.samples.clear()


class DeadZone:

    def __init__(self, radius: float = 8.0):
        if radius < 0:
            raise ValueError("radius cannot be negative")
        self.radius = radius
        self.cursor: Optional[Tuple[float, float]] = None

    def apply(self, x: float, y: float) -> Tuple[float, float]:
        if self.cursor is None:
            self.cursor = (x, y)
            return self.cursor
        cx, cy = self.cursor
        if (x - cx) ** 2 + (y - cy) ** 2 >= self.radius ** 2:
            self.cursor = (x, y)
        return self.cursor

    def reset(self) -> None:
        self.cursor = None
