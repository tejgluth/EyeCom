"""Simulated wearer that looks at keys for demos and tests."""

from __future__ import annotations

from dataclasses import replace
from typing import Callable, Optional, Tuple

import numpy as np

from .session import CALIBRATING, Session
from .synthetic_eye import EyeStyle, close_eye, render_eye

Point = Tuple[float, float]


class VirtualUser:
    def __init__(
        self,
        phrase: str = "HELLO",
        seed: int = 0,
        reaction: float = 0.25,
        jitter: float = 0.012,
        blink_every: float = 5.0,
        style: Optional[EyeStyle] = None,
        warp: Optional[Callable[[Point], Point]] = None,
        use_suggestions: bool = False,
    ):
        self.phrase = phrase.upper()
        self.rng = np.random.default_rng(seed)
        self.reaction, self.jitter, self.blink_every = reaction, jitter, blink_every
        self.style = style or EyeStyle(texture_seed=seed)
        self.warp = warp  # changes where the eye points for a given target, to imitate drift
        self.use_suggestions = use_suggestions
        self.goal: Optional[Point] = None
        self.gaze: Point = (0.0, 0.0)
        self._next: Optional[Tuple[Point, float]] = None

    def done(self, session: Session) -> bool:
        return session.text.strip() == self.phrase.strip()

    def _choose(self, session: Session) -> Point:
        if session.state == CALIBRATING:
            return session.target
        typed = session.text
        if not self.phrase.startswith(typed):
            return session.layout.center(("key", "DEL"))
        rest = self.phrase[len(typed):]
        if not rest:
            return session.layout.width / 2, session.layout.bar_h / 2
        if self.use_suggestions:
            word = (typed.rpartition(" ")[2] + rest).split(" ")[0]
            if rest[0] != " " and word in session.suggestions:
                return session.layout.center(("word", session.suggestions.index(word)))
        return session.layout.center(("key", "SPACE" if rest[0] == " " else rest[0]))

    def look(self, session: Session, now: float) -> Tuple[Point, bool]:
        wanted = self._choose(session)
        if self._next is None or self._next[0] != wanted:
            self._next = (wanted, now + self.reaction)
        if now >= self._next[1]:
            self.goal = wanted
        x, y = self.goal or (session.size[0] / 2, session.size[1] / 2)
        gaze = (2 * x / session.size[0] - 1, 2 * y / session.size[1] - 1)
        if self.warp and session.state != CALIBRATING:
            gaze = self.warp(gaze)
        self.gaze = tuple(np.asarray(gaze) + self.rng.normal(0, self.jitter, 2))
        blinking = self.blink_every > 0 and (now % self.blink_every) > self.blink_every - 0.15
        return self.gaze, blinking

    def frame(self, session: Session, now: float) -> np.ndarray:
        gaze, blinking = self.look(session, now)
        style = close_eye(self.style) if blinking else replace(self.style)
        return render_eye(gaze, style, self.rng)[0]
