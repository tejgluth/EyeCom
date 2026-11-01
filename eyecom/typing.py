"""On-screen keyboard grid and text buffer."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

DEFAULT_KEYS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", ".", ",", "?", "SPACE", "DEL", "CLR"]


class KeyboardGrid:
    def __init__(
        self,
        keys: Optional[Sequence[str]] = None,
        columns: int = 6,
        width: int = 1280,
        height: int = 720,
    ):
        self.keys = list(keys or DEFAULT_KEYS)
        if columns <= 0 or width <= 0 or height <= 0:
            raise ValueError("invalid grid dimensions")
        self.columns = columns
        self.width = width
        self.height = height
        self.rows = (len(self.keys) + columns - 1) // columns
        self.cell_w = width / columns
        self.cell_h = height / max(1, self.rows)

    def key_bounds(self, key: str) -> Tuple[float, float, float, float]:
        try:
            index = self.keys.index(key)
        except ValueError as exc:
            raise KeyError(key) from exc
        col = index % self.columns
        row = index // self.columns
        return (col * self.cell_w, row * self.cell_h, (col + 1) * self.cell_w, (row + 1) * self.cell_h)

    def key_at(self, x: float, y: float) -> Optional[str]:
        if x < 0 or y < 0 or x >= self.width or y >= self.height:
            return None
        col = min(self.columns - 1, int(x / self.cell_w))
        row = min(self.rows - 1, int(y / self.cell_h))
        index = row * self.columns + col
        return self.keys[index] if index < len(self.keys) else None


class TypingBuffer:
    def __init__(self, max_length: int = 280):
        self.max_length = max_length
        self._chars: List[str] = []

    @property
    def text(self) -> str:
        return "".join(self._chars)

    def press(self, key: str) -> None:
        if key == "SPACE":
            self._append(" ")
        elif key == "DEL":
            self.backspace()
        elif key == "CLR":
            self.clear()
        elif len(key) == 1:
            self._append(key)
        else:
            raise ValueError(f"unknown key: {key}")

    def _append(self, char: str) -> None:
        if len(self._chars) < self.max_length:
            self._chars.append(char)

    def backspace(self) -> None:
        if self._chars:
            self._chars.pop()

    def clear(self) -> None:
        self._chars.clear()
