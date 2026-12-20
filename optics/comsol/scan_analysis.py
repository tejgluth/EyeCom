"""Summarize COMSOL wavelength or angle scans."""

from __future__ import annotations

import csv
import math
from typing import Dict, Iterable, List, Tuple


def parse_scan(rows: Iterable[dict]) -> List[Tuple[float, float]]:
    points: List[Tuple[float, float]] = []
    for row in rows:
        try:
            wavelength = float(row["wavelength_nm"])
            efficiency = float(row["coupling_efficiency"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("scan row needs wavelength_nm and coupling_efficiency") from exc
        if not math.isfinite(wavelength) or not math.isfinite(efficiency):
            continue
        points.append((wavelength, efficiency))
    points.sort(key=lambda p: p[0])
    return points


def peak_efficiency(points: List[Tuple[float, float]]) -> Tuple[float, float]:
    if not points:
        raise ValueError("scan has no points")
    wavelength, efficiency = max(points, key=lambda p: p[1])
    return wavelength, efficiency


def loss_db(efficiency: float) -> float:
    if efficiency <= 0:
        return float("inf")
    return -10.0 * math.log10(min(1.0, efficiency))


def bandwidth_nm(points: List[Tuple[float, float]], threshold_ratio: float = 0.5) -> float:
    if not points:
        return 0.0
    _, peak = peak_efficiency(points)
    cutoff = peak * threshold_ratio
    above = [w for w, eff in points if eff >= cutoff]
    if len(above) < 2:
        return 0.0
    return above[-1] - above[0]


def summarize_scan(rows: Iterable[dict]) -> Dict[str, float]:
    points = parse_scan(rows)
    wavelength, peak = peak_efficiency(points)
    worst = min(eff for _, eff in points)
    return {
        "points": len(points),
        "peak_wavelength_nm": wavelength,
        "peak_efficiency": peak,
        "peak_loss_db": loss_db(peak),
        "worst_loss_db": loss_db(worst),
        "bandwidth_nm": bandwidth_nm(points),
    }
