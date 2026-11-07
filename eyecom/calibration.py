"""Polynomial gaze calibration using ridge regression."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple


def _term_row(
    features: Sequence[float],
    mean: Sequence[float] = (0.0,) * 4,
    scale: Sequence[float] = (1.0,) * 4,
) -> List[float]:
    if len(features) != 4:
        raise ValueError("gaze features must have four values")
    lx, ly, rx, ry = ((float(v) - m) / s for v, m, s in zip(features, mean, scale))
    mx = (lx + rx) / 2.0
    my = (ly + ry) / 2.0
    dx = lx - rx
    dy = ly - ry
    return [1.0, mx, my, dx, dy, mx * mx, my * my]


def _solve(matrix: List[List[float]], target: List[float]) -> List[float]:
    size = len(target)
    augmented = [list(matrix[i]) + [target[i]] for i in range(size)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda r: abs(augmented[r][col]))
        if abs(augmented[pivot][col]) < 1e-12:
            raise ValueError("calibration system is singular")
        augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        divisor = augmented[col][col]
        augmented[col] = [value / divisor for value in augmented[col]]
        for row in range(size):
            if row == col:
                continue
            factor = augmented[row][col]
            if factor == 0.0:
                continue
            augmented[row] = [
                augmented[row][k] - factor * augmented[col][k] for k in range(size + 1)
            ]
    return [augmented[i][-1] for i in range(size)]


@dataclass(frozen=True)
class CalibrationSample:
    features: Sequence[float]
    target: Tuple[float, float]


def make_grid(columns: int = 3, rows: int = 3, margin: float = 0.1) -> List[Tuple[float, float]]:
    if columns < 2 or rows < 2:
        raise ValueError("grid needs at least two columns and rows")
    if not 0.0 <= margin <= 0.5:
        raise ValueError("margin must be in [0, 0.5)")
    xs = [margin + (1.0 - 2 * margin) * i / (columns - 1) for i in range(columns)]
    ys = [margin + (1.0 - 2 * margin) * j / (rows - 1) for j in range(rows)]
    return [(x, y) for y in ys for x in xs]


class CalibrationModel:
    """Seven-term polynomial over normalized iris features."""

    kind = "ridge"

    def __init__(
        self,
        coef_x: Sequence[float],
        coef_y: Sequence[float],
        num_samples: int = 0,
        mean: Sequence[float] = (0.0,) * 4,
        scale: Sequence[float] = (1.0,) * 4,
    ):
        if len(coef_x) != len(coef_y) or len(coef_x) != 7:
            raise ValueError("coefficients must have seven terms")
        self.coef_x = [float(v) for v in coef_x]
        self.coef_y = [float(v) for v in coef_y]
        self.num_samples = int(num_samples)
        self.mean = [float(v) for v in mean]
        self.scale = [float(v) for v in scale]

    @classmethod
    def fit(
        cls,
        samples: Iterable[CalibrationSample],
        ridge: float = 3e-3,
        min_points: int = 6,
    ) -> "CalibrationModel":
        rows = list(samples)
        if len(rows) < min_points:
            raise ValueError(f"need at least {min_points} calibration samples")
        if any(len(sample.features) != 4 for sample in rows):
            raise ValueError("gaze features must have four values")
        columns = list(zip(*(sample.features for sample in rows)))
        mean = [sum(column) / len(rows) for column in columns]
        scale = [
            (sum((v - m) ** 2 for v in column) / len(rows)) ** 0.5 or 1.0
            for column, m in zip(columns, mean)
        ]
        design = [_term_row(sample.features, mean, scale) for sample in rows]
        terms = len(design[0])
        normal = [[0.0] * terms for _ in range(terms)]
        rhs_x = [0.0] * terms
        rhs_y = [0.0] * terms
        for row, sample in zip(design, rows):
            tx, ty = sample.target
            for i in range(terms):
                rhs_x[i] += row[i] * tx
                rhs_y[i] += row[i] * ty
                for j in range(terms):
                    normal[i][j] += row[i] * row[j]
        for i in range(1, terms):
            normal[i][i] += ridge
        return cls(_solve(normal, rhs_x), _solve(normal, rhs_y), len(rows), mean, scale)

    def predict(self, features: Sequence[float]) -> Tuple[float, float]:
        row = _term_row(features, self.mean, self.scale)
        x = sum(c * v for c, v in zip(self.coef_x, row))
        y = sum(c * v for c, v in zip(self.coef_y, row))
        return (x, y)

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "coef_x": self.coef_x,
            "coef_y": self.coef_y,
            "num_samples": self.num_samples,
            "mean": self.mean,
            "scale": self.scale,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> "CalibrationModel":
        return cls(
            data["coef_x"],
            data["coef_y"],
            data.get("num_samples", 0),
            data.get("mean", (0.0,) * 4),
            data.get("scale", (1.0,) * 4),
        )

    @classmethod
    def from_json(cls, text: str) -> "CalibrationModel":
        return cls.from_dict(json.loads(text))
