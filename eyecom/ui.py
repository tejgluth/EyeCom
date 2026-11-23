"""Keyboard and calibration screen drawing."""

from __future__ import annotations

from functools import lru_cache
from typing import List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

from .typing import KeyboardGrid

MIN_SIZE = (128, 64)
LABELS = {"SPACE": "SPC"}
SMALL_LABELS = {"SPACE": "__", "DEL": "<-", "CLR": "CL"}


@lru_cache(maxsize=32)
def _font(size: int):
    return ImageFont.load_default(size=max(7, size))


class KeyboardLayout:
    """Text bar, word suggestions, then the key grid."""

    def __init__(self, width: int, height: int, columns: int = 8, suggestions: int = 3):
        if width < MIN_SIZE[0] or height < MIN_SIZE[1]:
            raise ValueError(f"display must be at least {MIN_SIZE[0]}x{MIN_SIZE[1]} to fit a keyboard")
        self.width, self.height = width, height
        self.bar_h = round(height * 0.14)
        self.suggest_h = round(height * 0.17)
        self.top = self.bar_h + self.suggest_h
        self.suggestion_count = suggestions
        self.grid = KeyboardGrid(columns=columns, width=width, height=height - self.top)

    def target_at(self, x: float, y: float) -> Optional[Tuple[str, object]]:
        if not (0 <= x < self.width and self.bar_h <= y < self.height):
            return None
        if y < self.top:
            return "word", min(self.suggestion_count - 1, int(x / self.width * self.suggestion_count))
        key = self.grid.key_at(x, y - self.top)
        return ("key", key) if key else None

    def bounds(self, target: Tuple[str, object]) -> Tuple[float, float, float, float]:
        kind, value = target
        if kind == "word":
            w = self.width / self.suggestion_count
            return value * w, self.bar_h, (value + 1) * w, self.top
        x0, y0, x1, y1 = self.grid.key_bounds(value)
        return x0, y0 + self.top, x1, y1 + self.top

    def center(self, target: Tuple[str, object]) -> Tuple[float, float]:
        x0, y0, x1, y1 = self.bounds(target)
        return (x0 + x1) / 2, (y0 + y1) / 2


def _center_text(draw, box, text, size, fill):
    draw.text(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), text, font=_font(size), fill=fill, anchor="mm")


def draw_message(size: Tuple[int, int], lines: Sequence[str]) -> Image.Image:
    image = Image.new("L", size, 0)
    draw = ImageDraw.Draw(image)
    step = size[1] / (len(lines) + 2)
    for i, line in enumerate(lines):
        font = int(min(size[1] / 14, size[0] / max(12, len(line)) * 1.7))
        draw.text((size[0] / 2, step * (i + 1.5)), line, font=_font(font), fill=255, anchor="mm")
    return image


def draw_target(size: Tuple[int, int], point: Tuple[float, float], progress: float, tracking: bool) -> Image.Image:
    image = Image.new("L", size, 0)
    draw = ImageDraw.Draw(image)
    x, y = point
    outer = max(6, size[1] // 28) * (1.6 - 0.6 * progress)
    inner = max(2, size[1] // 140)
    if tracking:
        draw.ellipse((x - outer, y - outer, x + outer, y + outer), fill=255)
        draw.ellipse((x - inner, y - inner, x + inner, y + inner), fill=0)
    else:
        # hollow until an eye is found
        draw.ellipse((x - outer, y - outer, x + outer, y + outer), outline=255, width=max(1, size[1] // 200))
    return image


def draw_keyboard(
    layout: KeyboardLayout,
    text: str,
    suggestions: List[str],
    cursor: Optional[Tuple[float, float]],
    progress: float = 0.0,
    flash: Optional[Tuple[str, object]] = None,
    tracking: bool = True,
    mono: bool = False,
) -> Image.Image:
    """Turn off gray levels for 1-bit panels."""
    width, height = layout.width, layout.height
    image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(image)
    draw.fontmode = "1" if mono else "L"
    line = max(1, height // 360)
    pad = max(1, height // 120)

    font = _font(int(layout.bar_h * 0.62))
    shown = text + "_"
    while len(shown) > 1 and draw.textlength(shown, font=font) > width * 0.96:
        shown = shown[1:]
    draw.text((width * 0.02, layout.bar_h / 2), shown, font=font, fill=255, anchor="lm")

    hovered = layout.target_at(*cursor) if cursor else None
    targets = [("word", i) for i in range(layout.suggestion_count)] + [("key", k) for k in layout.grid.keys]
    for target in targets:
        x0, y0, x1, y1 = layout.bounds(target)
        box = (x0 + pad, y0 + pad, x1 - pad, y1 - pad)
        kind, value = target
        if kind == "word":
            label = suggestions[value] if value < len(suggestions) else ""
            size = int(min((y1 - y0) * 0.5, (x1 - x0) / max(4, len(label)) * 1.4))
        else:
            label = (SMALL_LABELS if mono else LABELS).get(value, value)
            size = int(min((y1 - y0) * 0.6, (x1 - x0) / len(label) * (1.3 if len(label) > 1 else 1)))
        lit = target == flash
        draw.rectangle(box, fill=255 if lit else 0, outline=255 if target == hovered else (0 if mono else 90), width=line * (3 if target == hovered and not mono else 1))
        if target == hovered and progress > 0 and not lit:
            done = min(1.0, progress)
            if mono:
                draw.rectangle((box[0], box[3] - 1, box[0] + (box[2] - box[0]) * done, box[3]), fill=255)
            else:
                draw.rectangle((box[0], box[3] - (box[3] - box[1]) * done, box[2], box[3]), fill=110)
        _center_text(draw, box, label, size, 0 if lit else 255)

    if cursor and tracking and not mono:
        r = max(2, height // 90)
        x, y = cursor
        draw.ellipse((x - r, y - r, x + r, y + r), fill=255, outline=0, width=line)
    if not tracking:
        _center_text(draw, (width * 0.7, 0, width, layout.bar_h), "NO EYE", int(layout.bar_h * 0.4), 255)
    return image
