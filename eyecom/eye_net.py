"""Run the quantized DenseElNet and extract iris and pupil centers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .synthetic_eye import EYE_HEIGHT, EYE_WIDTH

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "dense_el_net_int8.tflite"
SEG_STRIDE = 2


@dataclass(frozen=True)
class EyeResult:
    iris: Tuple[float, float]
    pupil: Tuple[float, float]
    iris_radius: float
    openness: float


def _load_interpreter(path: Path, threads: int):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            try:
                import tensorflow as tf

                Interpreter = tf.lite.Interpreter
            except ImportError as exc:
                raise RuntimeError("install ai-edge-litert to run the gaze model") from exc
    return Interpreter(model_path=str(path), num_threads=threads)


def resize_gray(image: np.ndarray, width: int = EYE_WIDTH, height: int = EYE_HEIGHT) -> np.ndarray:
    if image.shape == (height, width):
        return image
    from PIL import Image

    return np.asarray(Image.fromarray(image).resize((width, height), Image.BOX if image.shape[1] > width else Image.BILINEAR))


class EyeNet:
    def __init__(self, path: Path | str = DEFAULT_MODEL, threads: int = 4, min_open: float = 0.5):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"gaze model not found: {path}")
        self.interpreter = _load_interpreter(path, threads)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        # identify outputs by shape instead of name
        self.outputs = {}
        for detail in self.interpreter.get_output_details():
            shape = tuple(detail["shape"])
            name = "seg" if len(shape) == 4 else {8: "ellipse", 1: "open"}[shape[-1]]
            self.outputs[name] = detail
        self.min_open = min_open
        self._yy, self._xx = np.mgrid[0 : EYE_HEIGHT // SEG_STRIDE, 0 : EYE_WIDTH // SEG_STRIDE] * SEG_STRIDE + (SEG_STRIDE - 1) / 2

    def _output(self, name: str) -> np.ndarray:
        detail = self.outputs[name]
        scale, zero = detail["quantization"]
        value = self.interpreter.get_tensor(detail["index"])[0].astype(np.float32)
        return (value - zero) * scale if scale else value

    def predict(self, gray: np.ndarray) -> Optional[EyeResult]:
        """Return None for a blink or when no eye is found."""
        image = resize_gray(gray).astype(np.float32) / 255.0
        scale, zero = self.input["quantization"]
        if scale:
            image = np.clip(np.round(image / scale + zero), -128, 127)
        self.interpreter.set_tensor(self.input["index"], image[None, :, :, None].astype(self.input["dtype"]))
        self.interpreter.invoke()

        openness = float(self._output("open")[0])
        if openness < self.min_open:
            return None
        logits = self._output("seg")
        probs = np.exp(logits - logits.max(-1, keepdims=True))
        probs /= probs.sum(-1, keepdims=True)
        iris = self._centroid(probs[:, :, 1] + probs[:, :, 2])
        if iris is None:
            return None
        pupil = self._centroid(probs[:, :, 2]) or iris
        return EyeResult(iris[:2], pupil[:2], iris[2], openness)

    def _centroid(self, prob: np.ndarray, min_pixels: float = 6.0):
        weight = np.where(prob > 0.4, prob, 0.0)
        total = float(weight.sum())
        if total < min_pixels:
            return None
        x, y = float((weight * self._xx).sum() / total), float((weight * self._yy).sum() / total)
        return x, y, float(np.sqrt(total * SEG_STRIDE**2 / np.pi))
