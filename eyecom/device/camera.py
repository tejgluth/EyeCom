"""Pi camera wrapper."""

from __future__ import annotations

import numpy as np

from ..config import CameraConfig


def crop_frame(gray: np.ndarray, config: CameraConfig) -> np.ndarray:
    x, y, w, h = config.crop
    view = gray[y : y + h, x : x + w]
    if view.shape != (h, w):
        raise ValueError(f"camera crop {config.crop} is outside the {gray.shape[1]}x{gray.shape[0]} frame")
    return np.ascontiguousarray(view[:, ::-1] if config.flip else view)


class PiCamera:
    def __init__(self, config: CameraConfig):
        from picamera2 import Picamera2

        self.config = config
        self.camera = Picamera2()
        self.camera.configure(self.camera.create_video_configuration(
            main={"size": tuple(config.size), "format": "YUV420"},
            controls={"FrameRate": config.fps}, buffer_count=2, queue=False,
        ))
        self.camera.start()

    def read(self) -> np.ndarray:
        width, height = self.config.size
        # top slice of a YUV420 frame is the luma plane
        return crop_frame(self.camera.capture_array("main")[:height, :width], self.config)

    def close(self) -> None:
        self.camera.stop()
        self.camera.close()
