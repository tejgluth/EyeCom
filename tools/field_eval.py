"""Error and selection metrics for recorded sessions."""

from __future__ import annotations

import math
from typing import Dict, Iterable, Sequence, Tuple


def error_stats(errors_px: Sequence[float]) -> Dict[str, float]:
    values = sorted(float(e) for e in errors_px if math.isfinite(float(e)))
    if not values:
        return {"count": 0, "mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
    count = len(values)
    median = values[count // 2] if count % 2 else (values[count // 2 - 1] + values[count // 2]) / 2
    p95_index = min(count - 1, math.ceil(0.95 * count) - 1)
    return {
        "count": count,
        "mean": sum(values) / count,
        "median": median,
        "p95": values[p95_index],
        "max": values[-1],
    }


def selection_rate(attempts: Sequence[bool]) -> float:
    if not attempts:
        return 0.0
    return sum(1 for a in attempts if a) / len(attempts)


def summarize_session(
    predictions: Iterable[Tuple[float, float]],
    targets: Sequence[Tuple[float, float]],
    attempts: Sequence[bool],
) -> Dict[str, float]:
    preds = list(predictions)
    if len(preds) != len(targets):
        raise ValueError("predictions and targets must have the same length")
    errors = [math.hypot(px - tx, py - ty) for (px, py), (tx, ty) in zip(preds, targets)]
    stats = error_stats(errors)
    stats["selection_rate"] = selection_rate(attempts)
    return stats
