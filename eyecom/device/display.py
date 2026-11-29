"""Display backends."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .. import protocol
from ..config import DisplayConfig


def _render(session, config: DisplayConfig, mono: bool = False) -> Image.Image:
    image = session.render(mono)
    return ImageOps.mirror(image) if config.mirror else image


class OledDisplay:
    """OLED panel through luma.oled."""

    def __init__(self, config: DisplayConfig):
        import luma.oled.device as drivers
        from luma.core.interface.serial import i2c, spi

        self.config = config
        if config.bus == "spi":
            link = spi(port=0, device=0, gpio_RST=config.reset_pin)
        else:
            self._reset(config.reset_pin)
            link = i2c(port=1, address=config.address)
        self.device = getattr(drivers, config.driver)(link, width=config.size[0], height=config.size[1])

    def _reset(self, pin: int) -> None:
        from gpiozero import OutputDevice

        line = OutputDevice(pin, active_high=False)
        line.on()
        time.sleep(0.01)
        line.off()
        time.sleep(0.05)
        self.reset_line = line  # keep a reference so the pin stays claimed

    def show(self, session) -> None:
        mono = self.device.mode == "1"
        image = _render(session, self.config, mono)
        self.device.display(image.point(lambda v: 255 * (v > 127), "1") if mono else image.convert(self.device.mode))

    def close(self) -> None:
        self.device.cleanup()


class FramebufferDisplay:
    """Linux framebuffer display."""

    def __init__(self, config: DisplayConfig, sysfs: Path | None = None):
        self.config = config
        info = sysfs or Path("/sys/class/graphics") / Path(config.device).name
        self.width, self.height = (int(v) for v in (info / "virtual_size").read_text().split(","))
        self.bits = int((info / "bits_per_pixel").read_text())
        self.stride = int((info / "stride").read_text())
        if self.bits not in (16, 32):
            raise RuntimeError(f"unsupported framebuffer depth: {self.bits} bits")
        self.handle = open(config.device, "r+b", buffering=0)

    def show(self, session) -> None:
        gray = np.asarray(_render(session, self.config).resize((self.width, self.height)))
        if self.bits == 16:
            level = gray.astype(np.uint16)
            pixels = ((level >> 3) << 11 | (level >> 2) << 5 | level >> 3).astype("<u2")
        else:
            pixels = np.repeat(gray[:, :, None], 4, axis=2)
        rows = np.zeros((self.height, self.stride), np.uint8)
        packed = np.ascontiguousarray(pixels).view(np.uint8).reshape(self.height, -1)
        rows[:, : packed.shape[1]] = packed
        self.handle.seek(0)
        self.handle.write(rows.tobytes())

    def close(self) -> None:
        self.handle.close()


class SerialDisplay:
    """Serial display board."""

    def __init__(self, config: DisplayConfig, port=None):
        if port is None:
            import serial

            port = serial.Serial(config.device, 115200, write_timeout=0.1)
        self.port, self.seq, self.presses = port, 0, 0

    def show(self, session) -> None:
        clicked = len(session.presses) > self.presses
        self.presses = len(session.presses)
        flags = (protocol.FLAG_CLICK if clicked else 0) | (protocol.FLAG_TRACKING if session.tracking else 0)
        x, y = session.target or session.cursor or (0, 0)
        self.port.write(protocol.encode_frame(self.seq, x, y, flags))
        self.seq = (self.seq + 1) % 256

    def close(self) -> None:
        self.port.close()


class NoDisplay:
    def __init__(self, config: DisplayConfig):
        pass

    def show(self, session) -> None:
        session.render()

    def close(self) -> None:
        pass


KINDS = {"oled": OledDisplay, "framebuffer": FramebufferDisplay, "serial": SerialDisplay, "none": NoDisplay}


def open_display(config: DisplayConfig):
    if config.kind not in KINDS:
        raise ValueError(f"display kind must be one of {', '.join(KINDS)}")
    return KINDS[config.kind](config)
