"""Experimental drift correction fitted on top of the normal calibration."""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Optional, Sequence, Tuple

import numpy as np

Point = Tuple[float, float]


class AdaptiveCalibration:
    kind = "adaptive"

    def __init__(self, base, screen_size: Tuple[int, int], memory: int = 40, half_life: float = 15.0, min_examples: int = 4):
        self.base = base
        self.size = np.array(screen_size, float)
        self.examples: Deque[Tuple[Point, Point]] = deque(maxlen=memory)
        self.decay = 0.5 ** (1.0 / half_life)
        self.min_examples = min_examples
        self.weights = np.zeros((3, 2))
        self._pending: Optional[Tuple[Point, Point]] = None

    def _row(self, point: Sequence[float]) -> np.ndarray:
        u, v = np.asarray(point, float) / self.size - 0.5
        return np.array([1.0, u, v])

    def predict(self, features: Sequence[float]) -> Point:
        return self.correct(self.base.predict(features))

    def correct(self, point: Point) -> Point:
        x, y = np.asarray(point, float) + self._row(point) @ self.weights * self.size
        return float(x), float(y)

    def propose(self, base_point: Point, target: Point) -> None:
        self.settle(True)
        self._pending = (tuple(base_point), tuple(target))

    def settle(self, accepted: bool) -> bool:
        pending, self._pending = self._pending, None
        if pending is None or not accepted:
            return False
        self.examples.append(pending)
        if len(self.examples) < self.min_examples:
            return False
        self._fit()
        return True

    def _fit(self) -> None:
        rows = np.array([self._row(p) for p, _ in self.examples])
        errors = np.array([(np.array(t) - np.array(p)) / self.size for p, t in self.examples])
        weight = self.decay ** np.arange(len(rows) - 1, -1, -1)
        # penalize gain more than offset; it needs examples across the screen
        penalty = np.diag([0.5, 1.0, 1.0])
        gram = rows.T @ (rows * weight[:, None]) + penalty
        self.weights = np.linalg.solve(gram, rows.T @ (errors * weight[:, None]))

    def drift(self) -> Dict[str, object]:
        offset = self.weights[0] * self.size
        return {
            "examples": len(self.examples),
            "offset_px": [round(float(v), 1) for v in offset],
            "gain": [[round(float(v), 4) for v in row] for row in self.weights[1:].T],
        }

    def to_dict(self) -> dict:
        return self.base.to_dict()
