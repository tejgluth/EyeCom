"""Iris landmark helpers."""

from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence, Tuple

LEFT_IRIS = tuple(range(473, 478))
RIGHT_IRIS = tuple(range(468, 473))
Point = Tuple[float, float]


def _valid_point(x: float, y: float) -> bool:
    return math.isfinite(x) and math.isfinite(y)


def iris_center(
    landmarks: Sequence[Sequence[float]],
    indices: Iterable[int],
    width: int,
    height: int,
) -> Optional[Point]:
    if width <= 0 or height <= 0:
        raise ValueError("frame dimensions must be positive")
    points = []
    for index in indices:
        if index < 0 or index >= len(landmarks):
            return None
        lm = landmarks[index]
        if len(lm) < 2:
            return None
        x, y = float(lm[0]) * width, float(lm[1]) * height
        if not _valid_point(x, y):
            return None
        points.append((x, y))
    if not points:
        return None
    return (sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points))


def gaze_features(left_xy: Point, right_xy: Point, frame_size: Tuple[int, int]) -> list[float]:
    width, height = frame_size
    if width <= 0 or height <= 0:
        raise ValueError("frame dimensions must be positive")
    if not all(_valid_point(*p) for p in (left_xy, right_xy)):
        raise ValueError("iris coordinates must be finite")
    lx, ly = left_xy
    rx, ry = right_xy
    return [lx / width, ly / height, rx / width, ry / height]


def inter_eye_distance(left_xy: Point, right_xy: Point) -> float:
    return math.hypot(right_xy[0] - left_xy[0], right_xy[1] - left_xy[1])


def eye_aspect_ratio(upper: Point, lower: Point, left: Point, right: Point) -> float:
    """Vertical eyelid opening divided by eye width."""
    width = math.hypot(right[0] - left[0], right[1] - left[1])
    if width == 0:
        return 0.0
    height = math.hypot(upper[0] - lower[0], upper[1] - lower[1])
    return height / (2.0 * width)


def frame_is_usable(
    left_xy: Optional[Point],
    right_xy: Optional[Point],
    frame_size: Tuple[int, int],
    min_eye_distance: float = 0.04,
    max_eye_distance: float = 0.6,
) -> bool:
    if left_xy is None or right_xy is None:
        return False
    width, height = frame_size
    if width <= 0 or height <= 0:
        return False
    normalized = inter_eye_distance(left_xy, right_xy) / max(width, height)
    return min_eye_distance <= normalized <= max_eye_distance
