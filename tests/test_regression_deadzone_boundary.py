import unittest

from eyecom.smoothing import DeadZone


class DeadZoneBoundaryRegressionTests(unittest.TestCase):
    def test_movement_exactly_on_radius_is_not_suppressed(self):
        zone = DeadZone(radius=10)
        self.assertEqual(zone.apply(0.0, 0.0), (0.0, 0.0))
        self.assertEqual(zone.apply(10.0, 0.0), (10.0, 0.0))


if __name__ == "__main__":
    unittest.main()
