"""EyeCom gaze tracking and typing pipeline."""

from .calibration import CalibrationModel, CalibrationSample, make_grid
from .dwell import DwellClick
from .geometry import eye_aspect_ratio, gaze_features, iris_center
from .pipeline import GazeEvent, GazePipeline
from .smoothing import DeadZone, EmaSmoother, clamp_point
from .typing import KeyboardGrid, TypingBuffer

__all__ = [
    "CalibrationModel",
    "CalibrationSample",
    "DeadZone",
    "DwellClick",
    "EmaSmoother",
    "GazeEvent",
    "GazePipeline",
    "KeyboardGrid",
    "TypingBuffer",
    "clamp_point",
    "eye_aspect_ratio",
    "gaze_features",
    "iris_center",
    "make_grid",
]
