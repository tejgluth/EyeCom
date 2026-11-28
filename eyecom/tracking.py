"""Convert camera frames into the four gaze features used by calibration."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from . import geometry
from .eye_net import EyeNet, EyeResult
from .synthetic_eye import EYE_HEIGHT, EYE_WIDTH

Features = Optional[List[float]]

# Face Mesh indices: upper lid, lower lid, outer corner, inner corner.
RIGHT_EYE = (159, 145, 33, 133)
LEFT_EYE = (386, 374, 263, 362)


def result_features(result: Optional[EyeResult]) -> Features:
    if result is None:
        return None
    return [
        result.iris[0] / EYE_WIDTH, result.iris[1] / EYE_HEIGHT,
        result.pupil[0] / EYE_WIDTH, result.pupil[1] / EYE_HEIGHT,
    ]


class GlassesTracker:
    def __init__(self, net: Optional[EyeNet] = None):
        self.net = net or EyeNet()

    def features(self, gray: np.ndarray) -> Features:
        return result_features(self.net.predict(gray))


class _FaceMesh:
    def __init__(self) -> None:
        try:
            import mediapipe as mp

            face_mesh = mp.solutions.face_mesh
        except (ImportError, AttributeError) as exc:
            raise RuntimeError("the webcam needs mediapipe 0.10.21: pip install -r requirements-sim.txt") from exc
        self.mesh = face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)

    def landmarks(self, frame_bgr: np.ndarray) -> Optional[List[Tuple[float, float]]]:
        result = self.mesh.process(np.ascontiguousarray(frame_bgr[:, :, ::-1]))
        if not result.multi_face_landmarks:
            return None
        return [(p.x, p.y) for p in result.multi_face_landmarks[0].landmark]


def _openness(points, eye, width: int, height: int) -> float:
    upper, lower, outer, inner = ((points[i][0] * width, points[i][1] * height) for i in eye)
    return geometry.eye_aspect_ratio(upper, lower, outer, inner)


class WebcamTracker:
    def __init__(self, min_openness: float = 0.06):
        self.face = _FaceMesh()
        self.min_openness = min_openness

    def features(self, frame: np.ndarray) -> Features:
        points = self.face.landmarks(frame)
        if points is None:
            return None
        height, width = frame.shape[:2]
        if max(_openness(points, eye, width, height) for eye in (RIGHT_EYE, LEFT_EYE)) < self.min_openness:
            return None
        left = geometry.iris_center(points, geometry.LEFT_IRIS, width, height)
        right = geometry.iris_center(points, geometry.RIGHT_IRIS, width, height)
        if not geometry.frame_is_usable(left, right, (width, height)):
            return None
        return geometry.gaze_features(left, right, (width, height))


def crop_eye(frame: np.ndarray, corner_a, corner_b) -> np.ndarray:
    """Crop an eye to the model size with its corners in fixed positions."""
    import cv2

    (ax, ay), (bx, by) = corner_a, corner_b
    scale = 72.0 / max(1.0, float(np.hypot(bx - ax, by - ay)))
    cx, cy = (ax + bx) / 2, (ay + by) / 2
    matrix = np.float32([[scale, 0, EYE_WIDTH / 2 - scale * cx], [0, scale, EYE_HEIGHT / 2 - scale * cy]])
    crop = cv2.warpAffine(frame, matrix, (EYE_WIDTH, EYE_HEIGHT), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)


class CropLock:
    """Keeps the eye crop steady until the head moves enough."""

    def __init__(self, tolerance: float = 0.1):
        self.tolerance = tolerance  # as a fraction of the eye's width
        self.corners: Optional[np.ndarray] = None

    def update(self, corners) -> np.ndarray:
        corners = np.asarray(corners, float)
        if self.corners is not None:
            width = np.hypot(*(self.corners[1] - self.corners[0]))
            if np.abs(corners - self.corners).max() <= self.tolerance * width:
                return self.corners
        self.corners = corners
        return corners


class WebcamNetTracker:
    def __init__(self, net: Optional[EyeNet] = None):
        self.face = _FaceMesh()
        self.lock = CropLock()
        self.net = net or EyeNet()
        self.last_crop: Optional[np.ndarray] = None

    def features(self, frame: np.ndarray) -> Features:
        points = self.face.landmarks(frame)
        if points is None:
            return None
        height, width = frame.shape[:2]
        corners = [(points[i][0] * width, points[i][1] * height) for i in RIGHT_EYE[2:]]
        self.last_crop = crop_eye(frame, *self.lock.update(corners))
        return result_features(self.net.predict(self.last_crop))
