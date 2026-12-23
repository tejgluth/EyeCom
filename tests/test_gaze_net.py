import contextlib
import io
import unittest

import numpy as np

from eyecom.eye_net import DEFAULT_MODEL, EyeNet
from eyecom.synthetic_eye import EyeStyle, close_eye, label_mask, render_eye

try:
    NET = EyeNet()
except (RuntimeError, FileNotFoundError):
    NET = None


class RendererTests(unittest.TestCase):
    def test_labels_follow_the_gaze(self):
        image, center = render_eye((0, 0))
        _, right = render_eye((1, 0))
        self.assertEqual((image.shape, image.dtype), ((96, 128), np.uint8))
        self.assertGreater(right.iris[0], center.iris[0] + 10)
        self.assertEqual(set(np.unique(label_mask(center))), {0, 1, 2})
        self.assertFalse(render_eye((0, 0), close_eye(EyeStyle()))[1].is_open)


@unittest.skipUnless(NET, "needs ai-edge-litert and the trained model")
class GazeNetTests(unittest.TestCase):
    def test_model_is_fully_int8(self):
        self.assertEqual(NET.input["dtype"], np.int8)
        self.assertLess(DEFAULT_MODEL.stat().st_size, 200_000)

    def test_finds_iris_and_pupil(self):
        for gaze in ((0, 0), (-0.8, -0.6), (0.8, 0.6), (-0.8, 0.6)):
            image, label = render_eye(gaze)
            result = NET.predict(image)
            self.assertLess(np.hypot(*np.subtract(result.iris, label.iris[:2])), 2.5, gaze)
            self.assertLess(np.hypot(*np.subtract(result.pupil, label.pupil[:2])), 2.5, gaze)

    def test_accepts_the_full_camera_frame(self):
        image, label = render_eye((0.3, 0.2))
        big = np.kron(image, np.ones((5, 5), np.uint8))
        self.assertLess(np.hypot(*np.subtract(NET.predict(big).iris, label.iris[:2])), 2.5)

    def test_closed_eye_is_not_tracked(self):
        self.assertIsNone(NET.predict(render_eye((0, 0), close_eye(EyeStyle()))[0]))

    def test_glasses_program_types_a_phrase(self):
        from eyecom.config import Config
        from eyecom.device.main import run

        config = Config(calibration="")
        config.camera.source, config.display.kind, config.controls.enabled = "virtual", "none", False
        self.assertEqual(run(config, frames=2500, phrase="HELP ME").text, "HELP ME")

    def test_simulator_demo_command(self):
        import simulate

        with contextlib.redirect_stdout(io.StringIO()):
            code = simulate.main(["--input", "demo", "--headless", "--mapper", "ridge", "--phrase", "HI"])
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
