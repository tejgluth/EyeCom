"""Temple button and status LED."""

from __future__ import annotations

from ..config import ControlsConfig
from ..session import CALIBRATING, PAUSED


class Controls:
    """Temple button and LED; short press pauses, 1.5 s hold recalibrates."""

    def __init__(self, config: ControlsConfig):
        from gpiozero import PWMLED, Button

        self.pending: list = []
        self._held = False
        self._mode = None
        self.led = PWMLED(config.led_pin)
        self.button = Button(config.button_pin, pull_up=True, bounce_time=0.03, hold_time=1.5)
        self.button.when_held = self._on_hold
        self.button.when_released = self._on_release

    # callbacks run on another thread, so just queue them
    def _on_hold(self) -> None:
        self._held = True
        self.pending.append("recalibrate")

    def _on_release(self) -> None:
        if not self._held:
            self.pending.append("toggle_pause")
        self._held = False

    def update(self, session) -> None:
        while self.pending:
            getattr(session, self.pending.pop(0))()
        mode = session.state if session.state in (CALIBRATING, PAUSED) else session.tracking
        if mode == self._mode:
            return
        self._mode = mode
        if mode == CALIBRATING:
            self.led.blink(0.3, 0.3)
        elif mode == PAUSED:
            self.led.pulse(1.5, 1.5)
        else:
            self.led.value = 0.3 if mode else 0.03

    def close(self) -> None:
        self.led.close()
        self.button.close()


class NoControls:
    def update(self, session) -> None:
        pass

    def close(self) -> None:
        pass
