"""Synthetic gaze traces for tests and demos."""

from __future__ import annotations

import math
import random
from typing import List, Sequence, Tuple

# normalized iris positions around 0.5, mapped linearly so tests repeat
def features_for_target(target: Tuple[float, float], sx: float = 1.0, sy: float = 1.0) -> List[float]:
    tx = (target[0] - 0.5) * sx
    ty = (target[1] - 0.5) * sy
    return [0.5 + 0.45 * tx, 0.5 + 0.45 * ty, 0.5 - 0.45 * tx, 0.5 - 0.45 * ty]


def generate_trace(
    targets: Sequence[Tuple[float, float]],
    duration: float = 1.0,
    hz: float = 60.0,
    noise: float = 0.002,
    seed: int = 1,
    sx: float = 1.0,
    sy: float = 1.0,
) -> List[Tuple[float, List[float]]]:
    if duration <= 0 or hz <= 0:
        raise ValueError("duration and hz must be positive")
    rng = random.Random(seed)
    steps = int(duration * hz)
    trace: List[Tuple[float, List[float]]] = []
    for target in targets:
        base = features_for_target(target, sx, sy)
        for i in range(steps):
            t = i / hz
            features = [value + rng.gauss(0.0, noise) for value in base]
            trace.append((t, features))
    return trace
