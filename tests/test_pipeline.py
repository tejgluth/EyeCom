import unittest

from eyecom.calibration import CalibrationModel, CalibrationSample, make_grid
from eyecom.dwell import DwellClick
from eyecom.pipeline import GazePipeline
from tools.synthetic_trace import features_for_target, generate_trace


def linear_model():
    samples = []
    for nx, ny in make_grid(3, 3, margin=0.1):
        samples.append(CalibrationSample(features_for_target((nx, ny)), (nx * 1280.0, ny * 720.0)))
    return CalibrationModel.fit(samples)


class PipelineTests(unittest.TestCase):
    def test_pipeline_produces_clamped_events_and_click(self):
        pipeline = GazePipeline(linear_model(), screen_size=(1280, 720), dwell=DwellClick(dwell_time=0.1, radius_px=50))
        features = features_for_target((0.5, 0.5))
        first = pipeline.process(features, now=0.0)
        self.assertAlmostEqual(first.x, 640.0, places=2)
        self.assertAlmostEqual(first.y, 360.0, places=2)
        self.assertFalse(first.click)
        second = pipeline.process(features, now=0.2)
        self.assertTrue(second.click)
        self.assertAlmostEqual(second.x, 640.0, places=2)

    def test_reset_clears_state(self):
        pipeline = GazePipeline(linear_model(), screen_size=(1280, 720))
        pipeline.process(features_for_target((0.8, 0.9)), now=0.0)
        pipeline.reset()
        event = pipeline.process(features_for_target((0.2, 0.3)), now=1.0)
        self.assertAlmostEqual(event.x, 0.2 * 1280, places=1)

    def test_synthetic_trace_bounded(self):
        trace = generate_trace([(0.25, 0.75)], duration=0.1, hz=60, noise=0.001, seed=4)
        self.assertEqual(len(trace), 6)
        for _, features in trace:
            self.assertEqual(len(features), 4)
            pipeline = GazePipeline(linear_model(), screen_size=(1280, 720))
            event = pipeline.process(features, 0.0)
            self.assertGreaterEqual(event.x, 0.0)
            self.assertLessEqual(event.x, 1279.0)
        with self.assertRaises(ValueError):
            generate_trace([(0.5, 0.5)], duration=0)


if __name__ == "__main__":
    unittest.main()
