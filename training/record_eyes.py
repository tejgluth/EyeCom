"""Record labeled eye pictures for fine-tuning the gaze network.

    python -m training.record_eyes --out recordings/me.npz
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np

from eyecom import geometry
from eyecom.synthetic_eye import EYE_HEIGHT, EYE_WIDTH
from eyecom.tracking import LEFT_EYE, RIGHT_EYE, _FaceMesh, _openness, crop_eye

# MediaPipe has no pupil outline, so assume 0.4 of the iris radius
PUPIL_RATIO = 0.4
EYES = ((RIGHT_EYE, geometry.RIGHT_IRIS), (LEFT_EYE, geometry.LEFT_IRIS))


def label_frame(frame: np.ndarray, points, min_openness: float = 0.06):
    height, width = frame.shape[:2]
    for eye, iris in EYES:
        a, b = ((points[i][0] * width, points[i][1] * height) for i in eye[2:])
        scale = 72.0 / max(1.0, math.hypot(b[0] - a[0], b[1] - a[1]))
        cx, cy = geometry.iris_center(points, iris, width, height)
        rim = [(points[i][0] * width, points[i][1] * height) for i in iris[1:]]
        radius = scale * sum(math.hypot(x - cx, y - cy) for x, y in rim) / len(rim)
        x = (cx - (a[0] + b[0]) / 2) * scale + EYE_WIDTH / 2
        y = (cy - (a[1] + b[1]) / 2) * scale + EYE_HEIGHT / 2
        pupil = radius * PUPIL_RATIO
        ellipses = (x, y, radius, radius, x, y, pupil, pupil)
        yield crop_eye(frame, a, b), ellipses, _openness(points, eye, width, height) >= min_openness


def dot_position(t: float) -> tuple[float, float]:
    return 0.5 + 0.45 * math.sin(t * 0.9), 0.5 + 0.45 * math.sin(t * 1.27 + 0.7)


def save(path: Path, examples) -> None:
    crops, ellipses, opened = zip(*examples)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, images=np.stack(crops), ellipses=np.array(ellipses, np.float32), opened=np.array(opened))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("recordings/me.npz"))
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    import cv2

    face = _FaceMesh()
    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        print("Error: could not open the webcam. Check that your terminal has camera permission.")
        return 1
    cv2.namedWindow("Record", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("Record", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    examples, started = [], time.monotonic()
    try:
        while (elapsed := time.monotonic() - started) < args.seconds:
            screen = np.zeros((720, 1280), np.uint8)
            x, y = dot_position(elapsed)
            cv2.circle(screen, (int(x * 1280), int(y * 720)), 14, 255, -1)
            cv2.putText(screen, f"Follow the dot. Blink normally. {args.seconds - elapsed:.0f}s", (20, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 130, 1)
            cv2.imshow("Record", screen)
            if cv2.waitKey(1) & 0xFF == 27:
                break
            ok, frame = capture.read()
            points = face.landmarks(frame) if ok else None
            if points is not None:
                examples.extend(label_frame(frame, points))
    finally:
        capture.release()
        cv2.destroyAllWindows()
    if not examples:
        print("No eyes were found, so nothing was saved.")
        return 1
    save(args.out, examples)
    print(f"saved {len(examples)} eye pictures to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
