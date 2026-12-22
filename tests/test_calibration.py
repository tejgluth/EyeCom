import json
import unittest

from eyecom.calibration import CalibrationModel, CalibrationSample, make_grid
from tools.synthetic_trace import features_for_target


class CalibrationTests(unittest.TestCase):
    def _linear_model(self):
        samples = []
        for x, y in make_grid(3, 3, margin=0.1):
            samples.append(CalibrationSample(features_for_target((x, y)), (x * 1280.0, y * 720.0)))
        return CalibrationModel.fit(samples)

    def test_make_grid_spacing(self):
        grid = make_grid(3, 3, margin=0.2)
        self.assertEqual(len(grid), 9)
        self.assertEqual(grid[0], (0.2, 0.2))
        self.assertEqual(grid[-1], (0.8, 0.8))
        with self.assertRaises(ValueError):
            make_grid(1, 3)

    def test_fit_recovers_linear_mapping(self):
        model = self._linear_model()
        x, y = model.predict(features_for_target((0.35, 0.65)))
        self.assertAlmostEqual(x, 0.35 * 1280.0, places=1)
        self.assertAlmostEqual(y, 0.65 * 720.0, places=1)
        self.assertEqual(model.num_samples, 9)

    def test_too_few_samples_rejected(self):
        with self.assertRaises(ValueError):
            CalibrationModel.fit([CalibrationSample([0.5, 0.5, 0.5, 0.5], (1.0, 2.0))])

    def test_json_round_trip(self):
        model = self._linear_model()
        restored = CalibrationModel.from_json(model.to_json())
        self.assertEqual(model.coef_x, restored.coef_x)
        self.assertEqual(model.num_samples, restored.num_samples)
        self.assertEqual(json.loads(model.to_json())["num_samples"], 9)
        with self.assertRaises(ValueError):
            model.predict([0.5, 0.5])


if __name__ == "__main__":
    unittest.main()
