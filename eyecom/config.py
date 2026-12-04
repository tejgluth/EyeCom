"""Glasses settings loaded from TOML."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Tuple


@dataclass
class CameraConfig:
    source: str = "picamera"  # or "virtual" for a rendered eye
    size: Tuple[int, int] = (640, 480)
    crop: Tuple[int, int, int, int] = (0, 0, 640, 480)  # x, y, width, height around the eye
    flip: bool = False
    fps: float = 30.0


@dataclass
class DisplayConfig:
    kind: str = "oled"  # oled, framebuffer, serial or none
    size: Tuple[int, int] = (128, 64)
    driver: str = "ssd1306"  # any luma.oled driver
    bus: str = "i2c"  # or "spi"
    address: int = 0x3C
    reset_pin: int = 17
    device: str = "/dev/fb0"  # framebuffer path, or the serial port for "serial"
    mirror: bool = False  # flip left-right, for a single-mirror combiner


@dataclass
class ControlsConfig:
    enabled: bool = True
    button_pin: int = 27
    led_pin: int = 22


@dataclass
class PowerConfig:
    steady_fps: float = 20.0
    warm_c: float = 70.0
    warm_fps: float = 15.0
    hot_c: float = 78.0
    hot_fps: float = 8.0
    battery_adc: bool = False  # needs an ADS1115 on the I2C bus; the Pi has no analog input
    battery_address: int = 0x48
    battery_low_v: float = 3.4


@dataclass
class TypingConfig:
    dwell_time: float = 0.8
    cooldown: float = 0.5
    smoothing: float = 0.3
    adapt: bool = False


@dataclass
class Config:
    model: str = ""  # empty uses the bundled model
    calibration: str = "~/.local/share/eyecom/calibration.json"
    camera: CameraConfig = field(default_factory=CameraConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)
    controls: ControlsConfig = field(default_factory=ControlsConfig)
    power: PowerConfig = field(default_factory=PowerConfig)
    typing: TypingConfig = field(default_factory=TypingConfig)


def _fill(target, data: dict, where: str) -> None:
    known = {f.name for f in fields(target)}
    for key, value in data.items():
        if key not in known:
            raise ValueError(f"unknown setting: {where}{key}")
        current = getattr(target, key)
        if isinstance(value, dict):
            _fill(current, value, f"{where}{key}.")
        elif isinstance(current, tuple):
            if len(value) != len(current):
                raise ValueError(f"{where}{key} needs {len(current)} numbers")
            setattr(target, key, tuple(value))
        else:
            setattr(target, key, value)


def load_config(path: str | Path | None = None) -> Config:
    config = Config()
    if path:
        with open(path, "rb") as handle:
            _fill(config, tomllib.load(handle), "")
    return config
