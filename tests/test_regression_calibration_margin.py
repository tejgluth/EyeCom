import unittest

from eyecom.calibration import make_grid


class CalibrationMarginRegressionTests(unittest.TestCase):
    def test_margin_of_one_half_is_rejected(self):
        with self.assertRaises(ValueError):
            make_grid(3, 3, margin=0.5)


if __name__ == "__main__":
    unittest.main()
