"""Draw synthetic eyes with exact iris and pupil labels."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Tuple

import numpy as np

EYE_WIDTH = 128
EYE_HEIGHT = 96

_YY, _XX = np.mgrid[0:EYE_HEIGHT, 0:EYE_WIDTH].astype(np.float32)


@dataclass(frozen=True)
class EyeStyle:
    """Parameters that stay fixed while the eye moves."""

    center: Tuple[float, float] = (64.0, 48.0)
    half_width: float = 36.0
    openness: float = 0.8
    iris_radius: float = 15.0
    pupil_ratio: float = 0.42
    travel: Tuple[float, float] = (15.0, 9.0)
    skin: float = 0.62
    sclera: float = 0.85
    iris: float = 0.38
    pupil: float = 0.08
    tilt: float = 0.0
    glint: Tuple[float, float] = (-4.0, -5.0)
    glint_level: float = 0.9
    lashes: float = 0.5
    shade: Tuple[float, float] = (0.0, 0.0)
    blur: int = 1
    noise: float = 0.015
    texture_seed: int = 0
    skin_texture: float = 0.25
    socket: float = 0.0  # soft shadow around the eye
    crease: float = 0.0  # fold above the upper lid
    brow: float = 0.0
    brow_height: float = 34.0
    corner_shade: float = 0.22
    limbus: float = 1.0  # softness of the iris edge
    window: float = 0.0  # large soft reflection on the eye
    window_at: Tuple[float, float] = (6.0, -2.0)


@dataclass(frozen=True)
class EyeLabel:
    """Ellipses are (cx, cy, rx, ry) in pixels."""

    iris: Tuple[float, float, float, float]
    pupil: Tuple[float, float, float, float]
    is_open: bool


def random_style(rng: np.random.Generator) -> EyeStyle:
    infrared = rng.random() < 0.5  # near-eye camera look; otherwise a webcam crop
    iris = rng.uniform(0.3, 0.6) if infrared else rng.uniform(0.1, 0.5)
    half_width = rng.uniform(28, 50)
    return EyeStyle(
        center=(64 + rng.uniform(-9, 9), 48 + rng.uniform(-9, 9)),
        half_width=half_width,
        openness=rng.uniform(0.35, 1.0),
        iris_radius=half_width * rng.uniform(0.34, 0.5),
        pupil_ratio=rng.uniform(0.25, 0.65),
        travel=(half_width * rng.uniform(0.3, 0.55), half_width * rng.uniform(0.15, 0.32)),
        skin=rng.uniform(0.2, 0.85),
        sclera=min(0.98, iris + rng.uniform(0.2, 0.55)),
        iris=iris,
        pupil=max(0.02, iris - (rng.uniform(0.15, 0.4) if infrared else rng.uniform(0.02, 0.3))),
        tilt=rng.uniform(-0.2, 0.2),
        glint=(rng.uniform(-8, 8), rng.uniform(-8, 6)),
        glint_level=rng.uniform(0.0, 1.0),
        lashes=rng.uniform(0.0, 0.9),
        shade=(rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25)),
        blur=int(rng.integers(0, 7)),
        noise=rng.uniform(0.0, 0.04),
        texture_seed=int(rng.integers(0, 2**31)),
        skin_texture=rng.uniform(0.0, 0.25),
        socket=rng.uniform(0.0, 0.6),
        crease=rng.uniform(0.0, 0.5) * (rng.random() < 0.7),
        brow=rng.uniform(0.2, 0.7) * (rng.random() < 0.5),
        brow_height=half_width * rng.uniform(0.75, 1.3),
        corner_shade=rng.uniform(0.1, 0.55),
        limbus=rng.uniform(0.7, 3.0),
        window=rng.uniform(0.1, 0.6) * (rng.random() < 0.4),
        window_at=(rng.uniform(-12, 12), rng.uniform(-8, 8)),
    )


def _soft(distance: np.ndarray, width: float = 0.8) -> np.ndarray:
    """1 inside (negative distance), 0 outside, with an antialiased edge."""
    return 1.0 / (1.0 + np.exp(np.clip(distance / width, -30, 30)))


def _ellipse(cx: float, cy: float, rx: float, ry: float) -> np.ndarray:
    radius = np.sqrt(((_XX - cx) / rx) ** 2 + ((_YY - cy) / ry) ** 2)
    return (radius - 1.0) * min(rx, ry)


def _box_blur(image: np.ndarray, passes: int) -> np.ndarray:
    for _ in range(passes):
        padded = np.pad(image, 1, mode="edge")
        image = (padded[:-2, 1:-1] + 2 * padded[1:-1, 1:-1] + padded[2:, 1:-1]) / 4
        padded = np.pad(image, 1, mode="edge")
        image = (padded[1:-1, :-2] + 2 * padded[1:-1, 1:-1] + padded[1:-1, 2:]) / 4
    return image


def render_eye(
    gaze: Tuple[float, float],
    style: EyeStyle = EyeStyle(),
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, EyeLabel]:
    """Render an eye at gaze (x, y) in [-1, 1]."""
    rng = rng or np.random.default_rng(style.texture_seed)
    texture = np.random.default_rng(style.texture_seed)
    cx, cy = style.center
    gx, gy = float(np.clip(gaze[0], -1.3, 1.3)), float(np.clip(gaze[1], -1.3, 1.3))
    ix, iy = cx + gx * style.travel[0], cy + gy * style.travel[1]
    # iris looks narrower when the eye turns away
    rx = style.iris_radius * (1.0 - 0.13 * gx * gx)
    ry = style.iris_radius * (1.0 - 0.10 * gy * gy)
    prx, pry = rx * style.pupil_ratio, ry * style.pupil_ratio

    coarse = _box_blur(texture.normal(0, 1, (EYE_HEIGHT, EYE_WIDTH)).astype(np.float32), 4)
    image = style.skin + style.skin_texture * coarse

    u = (_XX - cx) / style.half_width
    arch = np.clip(1.0 - u * u, 0.0, None)
    axis = cy + style.tilt * (_XX - cx)
    lid = 0.62 * style.half_width * style.openness
    upper = axis - lid * arch * 0.95 + gy * 3.0 * arch
    lower = axis + lid * arch * 0.70
    opening = _soft(np.maximum(upper - _YY, _YY - lower)) * (np.abs(u) < 1)

    image = image * (1 - style.socket * np.exp(-((_XX - cx) / (1.1 * style.half_width)) ** 2 - ((_YY - axis) / (1.2 * lid + 4)) ** 2))
    fold = upper - 0.16 * style.half_width
    image = image * (1 - style.crease * np.exp(-((_YY - fold) ** 2) / 6.0) * (np.abs(u) < 1.1))
    brow = cy - style.brow_height - 0.12 * style.half_width * arch + style.tilt * (_XX - cx)
    image = image * (1 - style.brow * np.exp(-((_YY - brow) ** 2) / (0.02 * style.half_width**2 + 4)))

    eyeball = style.sclera - style.corner_shade * u * u + 0.05 * coarse
    iris_mask = _soft(_ellipse(ix, iy, rx, ry), style.limbus)
    angle = np.arctan2(_YY - iy, _XX - ix)
    spokes = 0.04 * np.sin(angle * 11 + style.texture_seed % 7) + 0.1 * coarse
    eyeball = eyeball * (1 - iris_mask) + (style.iris + spokes) * iris_mask
    pupil_mask = _soft(_ellipse(ix, iy, prx, pry), 0.7)
    eyeball = eyeball * (1 - pupil_mask) + style.pupil * pupil_mask
    glint = _soft(_ellipse(ix + style.glint[0], iy + style.glint[1], 1.8, 1.8), 0.5)
    eyeball = eyeball + (1.0 - eyeball) * glint * style.glint_level
    wx, wy = ix + style.window_at[0], iy + style.window_at[1]
    eyeball = eyeball + (1.0 - eyeball) * style.window * _soft(_ellipse(wx, wy, 4.0, 6.0), 1.5)
    eyeball = eyeball * (1 - 0.35 * np.exp(-np.clip(_YY - upper, 0, None) / 4.0))

    image = image * (1 - opening) + eyeball * opening
    lash = np.exp(-((_YY - upper + 1.0) ** 2) / 5.0) * (np.abs(u) < 1.05)
    streaks = 0.6 + 0.4 * np.sin(_XX * 1.7 + style.texture_seed % 5)
    image = image * (1 - style.lashes * lash * streaks)

    image = image * (1 + style.shade[0] * (_XX / EYE_WIDTH - 0.5) + style.shade[1] * (_YY / EYE_HEIGHT - 0.5))
    image = _box_blur(image, style.blur)
    image = image + rng.normal(0, style.noise, image.shape)
    label = EyeLabel((ix, iy, rx, ry), (ix, iy, prx, pry), style.openness > 0.25)
    return (np.clip(image, 0, 1) * 255).astype(np.uint8), label


def close_eye(style: EyeStyle, openness: float = 0.05) -> EyeStyle:
    return replace(style, openness=openness)


def label_mask(label: EyeLabel, stride: int = 2) -> np.ndarray:
    """0 background, 1 iris, 2 pupil."""
    mask = np.zeros((EYE_HEIGHT // stride, EYE_WIDTH // stride), np.uint8)
    if not label.is_open:
        return mask
    offset = (stride - 1) / 2
    yy, xx = np.mgrid[0 : mask.shape[0], 0 : mask.shape[1]] * stride + offset
    for value, (cx, cy, rx, ry) in ((1, label.iris), (2, label.pupil)):
        mask[((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1] = value
    return mask
