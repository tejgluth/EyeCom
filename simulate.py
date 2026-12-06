#!/usr/bin/env python3
"""Try EyeCom on a computer.

    python simulate.py                     look around with your webcam
    python simulate.py --tracker model     webcam, using the glasses' own gaze network
    python simulate.py --input mouse       the mouse pointer stands in for your gaze
    python simulate.py --input demo        a rendered eye types by itself

Keys: Esc quit, C recalibrate, P pause, D show the camera.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from eyecom.session import CALIBRATING, Session

WINDOW = "EyeCom"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", choices=("webcam", "mouse", "demo"), default="webcam")
    parser.add_argument("--tracker", choices=("mediapipe", "model"), default="mediapipe",
                        help="webcam eye tracking: MediaPipe irises (default) or the glasses' DenseElNet")
    parser.add_argument("--model", type=Path, help="gaze network to use instead of the bundled one")
    parser.add_argument("--mapper", choices=("svr", "ridge"), default="svr",
                        help="gaze-to-screen model: SVR from Gaze Mouse Control (default) or the glasses' ridge fit")
    parser.add_argument("--camera", type=int, default=0, help="webcam number")
    parser.add_argument("--size", default="1280x720", help="virtual display size, e.g. 640x400 for the glasses")
    parser.add_argument("--dwell", type=float, default=0.8, help="seconds to hold your gaze to press a key")
    parser.add_argument("--adapt", action="store_true", help="experimental: keep correcting the calibration while typing")
    parser.add_argument("--windowed", action="store_true", help="do not fill the screen (less accurate with a webcam)")
    parser.add_argument("--phrase", default="HELLO I NEED WATER", help="what the demo types")
    parser.add_argument("--headless", action="store_true", help="demo only: no window, run as fast as possible")
    parser.add_argument("--save", type=Path, help="write the last screen to this PNG")
    args = parser.parse_args(argv)
    try:
        width, height = (int(v) for v in args.size.lower().split("x"))
    except ValueError:
        parser.error("--size must look like 1280x720")
    args.size = (width, height)
    if args.headless and args.input != "demo":
        parser.error("--headless only works with --input demo")
    return args


class WebcamInput:
    def __init__(self, camera: int, tracker: str, model=None):
        import cv2

        from eyecom.eye_net import DEFAULT_MODEL, EyeNet
        from eyecom.tracking import WebcamNetTracker, WebcamTracker

        self.tracker = WebcamNetTracker(EyeNet(model or DEFAULT_MODEL)) if tracker == "model" else WebcamTracker()
        self.capture = cv2.VideoCapture(camera)
        if not self.capture.isOpened():
            raise RuntimeError("could not open the webcam. Check it is connected and that your terminal has camera permission.")
        self.preview = None

    def read(self, session, now):
        ok, frame = self.capture.read()
        if not ok:
            raise RuntimeError("the webcam stopped sending frames")
        features = self.tracker.features(frame)
        crop = getattr(self.tracker, "last_crop", None)
        self.preview = frame if crop is None else crop
        return features

    def close(self):
        self.capture.release()


class MouseInput:
    """Pointer position, scaled to look like iris features. Still goes through calibration."""

    preview = None

    def __init__(self, size):
        self.size, self.position = size, None

    def on_mouse(self, event, x, y, flags, param):
        self.position = (x / self.size[0], y / self.size[1])

    def read(self, session, now):
        time.sleep(1 / 60)
        if self.position is None:
            return None
        x, y = 0.4 + 0.2 * self.position[0], 0.4 + 0.2 * self.position[1]
        return [x, y, x, y]

    def close(self):
        pass


class DemoInput:
    def __init__(self, phrase: str):
        from eyecom.tracking import GlassesTracker
        from eyecom.virtual_user import VirtualUser

        self.user, self.tracker, self.preview = VirtualUser(phrase), GlassesTracker(), None

    def read(self, session, now):
        self.preview = self.user.frame(session, now)
        return self.tracker.features(self.preview)

    def close(self):
        pass


def make_session(args) -> Session:
    from eyecom.svr import MAPPERS

    return Session(args.size, fit=MAPPERS[args.mapper].fit, dwell_time=args.dwell, adapt=args.adapt)


def run_headless(args, session: Session, source: DemoInput, limit: float = 240.0) -> bool:
    now = 0.0
    while now < limit and not source.user.done(session):
        session.update(source.read(session, now), now)
        now += 1 / 30
    print(f"typed {session.text!r} in {now:.1f} simulated seconds with {len(session.presses)} key presses")
    return source.user.done(session)


def run_window(args, session: Session, source) -> None:
    import cv2

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    if args.windowed:
        cv2.resizeWindow(WINDOW, *args.size)
    else:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    if isinstance(source, MouseInput):
        cv2.setMouseCallback(WINDOW, source.on_mouse)
    show_camera = args.input == "demo"
    fps, last = 0.0, time.monotonic()
    while True:
        now = time.monotonic()
        fps = 0.9 * fps + 0.1 / max(1e-3, now - last)
        last = now
        session.update(source.read(session, now), now)
        screen = cv2.cvtColor(np.asarray(session.render()), cv2.COLOR_GRAY2BGR)
        if show_camera and source.preview is not None:
            preview = source.preview if source.preview.ndim == 3 else cv2.cvtColor(source.preview, cv2.COLOR_GRAY2BGR)
            height = args.size[1] // 7
            preview = cv2.resize(preview, (height * preview.shape[1] // preview.shape[0], height))
            cv2.putText(preview, f"{fps:.0f} fps", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            screen[: preview.shape[0], -preview.shape[1]:] = preview
        cv2.imshow(WINDOW, screen)
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return
        if key == ord("c"):
            session.recalibrate()
        elif key == ord("p"):
            session.toggle_pause()
        elif key == ord("d"):
            show_camera = not show_camera


def main(argv=None) -> int:
    args = parse_args(argv)
    source = None
    try:
        session = make_session(args)
        if args.input == "webcam":
            source = WebcamInput(args.camera, args.tracker, args.model)
        elif args.input == "mouse":
            source = MouseInput(args.size)
        else:
            source = DemoInput(args.phrase)
        ok = True
        if args.headless:
            ok = run_headless(args, session, source)
        else:
            if session.state == CALIBRATING:
                print("Look at each dot until it moves. Then hold your gaze on a key to type it.")
            run_window(args, session, source)
            print(f"You typed: {session.text}")
        if args.save:
            session.render().save(args.save)
        return 0 if ok else 1
    except (RuntimeError, FileNotFoundError, ValueError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        if source:
            source.close()


if __name__ == "__main__":
    sys.exit(main())
