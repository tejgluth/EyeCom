"""Main program on the glasses.

    python -m eyecom.device.main --config config/glasses.toml
    python -m eyecom.device.main --virtual --frames 3000     no hardware needed
    python -m eyecom.device.main --benchmark                 time the gaze network here
"""

from __future__ import annotations

import argparse
import logging
import signal
import time
from pathlib import Path

import numpy as np

from ..config import Config, load_config
from ..eye_net import DEFAULT_MODEL, EyeNet
from ..session import Session
from ..svr import load_calibration
from ..synthetic_eye import render_eye
from ..tracking import GlassesTracker
from .camera import PiCamera
from .controls import Controls, NoControls
from .display import open_display
from .power import Battery, FrameRateGovernor, read_temperature

log = logging.getLogger("eyecom")


class VirtualCamera:
    def __init__(self, phrase: str):
        from ..virtual_user import VirtualUser

        self.user = VirtualUser(phrase)
        self.session = None
        self.now = 0.0

    def read(self) -> np.ndarray:
        return self.user.frame(self.session, self.now)

    def close(self) -> None:
        pass


def load_saved(path: Path):
    try:
        return load_calibration(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (ValueError, KeyError, OSError) as exc:
        log.warning("ignoring unreadable calibration %s: %s", path, exc)
        return None


def save_calibration(calibration, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text(calibration.to_json(), encoding="utf-8")
    partial.replace(path)
    log.info("saved calibration to %s", path)


def run(config: Config, frames: int = 0, phrase: str = "HELLO") -> Session:
    virtual = config.camera.source == "virtual"
    path = Path(config.calibration).expanduser() if config.calibration else None
    tracker = GlassesTracker(EyeNet(config.model or DEFAULT_MODEL))
    typing = config.typing
    session = Session(
        tuple(config.display.size),
        calibration=load_saved(path) if path else None,
        dwell_time=typing.dwell_time, cooldown=typing.cooldown, smoothing=typing.smoothing, adapt=typing.adapt,
        on_calibrated=(lambda c: save_calibration(c, path)) if path else None,
    )
    governor = FrameRateGovernor(config.power, config.camera.fps)
    running = [True]
    signal.signal(signal.SIGTERM, lambda *_: running.clear())

    opened = []
    try:
        display = open_display(config.display)
        opened.append(display)
        controls = Controls(config.controls) if config.controls.enabled else NoControls()
        opened.append(controls)
        camera = VirtualCamera(phrase) if virtual else PiCamera(config.camera)
        opened.append(camera)
        if virtual:
            camera.session = session
        battery = Battery(config.power) if config.power.battery_adc else None

        count, next_check, now = 0, 0.0, 0.0
        while running and (not frames or count < frames):
            started = time.monotonic()
            # The virtual wearer runs on its own clock, as fast as the computer can go.
            now = count / config.camera.fps if virtual else started
            if virtual:
                camera.now = now
            session.update(tracker.features(camera.read()), now)
            controls.update(session)
            display.show(session)
            count += 1
            if virtual:
                if camera.user.done(session):
                    break
                continue
            if started >= next_check:
                next_check = started + 5.0
                governor.set_temperature(read_temperature())
                if battery and battery.is_low():
                    log.warning("battery low: %.2f V", battery.volts())
            fps = governor.fps(session.cursor, session.size[1] / 20, started)
            time.sleep(max(0.0, 1.0 / fps - (time.monotonic() - started)))
    except KeyboardInterrupt:
        pass
    finally:
        for part in reversed(opened):
            part.close()
    return session


def benchmark(config: Config, count: int = 100) -> float:
    net = EyeNet(config.model or DEFAULT_MODEL)
    image, _ = render_eye((0.2, 0.1))
    net.predict(image)
    times = []
    for _ in range(count):
        started = time.perf_counter()
        net.predict(image)
        times.append((time.perf_counter() - started) * 1000)
    print(f"gaze network: median {np.median(times):.1f} ms, 95th percentile {np.percentile(times, 95):.1f} ms per frame")
    return float(np.median(times))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--virtual", action="store_true", help="rendered eye, no display, button or LED")
    parser.add_argument("--phrase", default="HELLO", help="what the virtual wearer types")
    parser.add_argument("--frames", type=int, default=0, help="stop after this many frames")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)
    if args.benchmark:
        benchmark(config)
        return 0
    if args.virtual:
        config.camera.source, config.display.kind, config.controls.enabled = "virtual", "none", False
        config.calibration = ""
    session = run(config, frames=args.frames, phrase=args.phrase)
    if args.virtual:
        print(f"typed {session.text!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
