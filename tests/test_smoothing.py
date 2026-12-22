import unittest

from eyecom.smoothing import DeadZone, EmaSmoother, MovingMedianFilter, clamp_point


class SmoothingTests(unittest.TestCase):
    def test_clamp_point_bounds(self):
        self.assertEqual(clamp_point(-5, 900, 1280, 720), (0.0, 719.0))
        self.assertEqual(clamp_point(2000, -1, 1280, 720), (1279.0, 0.0))
        with self.assertRaises(ValueError):
            clamp_point(1, 2, 0, 720)

    def test_ema_smoother_tracks_input(self):
        smoother = EmaSmoother(0.5)
        self.assertEqual(smoother.update(10, 20), (10, 20))
        self.assertEqual(smoother.update(20, 40), (15.0, 30.0))
        smoother.reset()
        self.assertEqual(smoother.update(7, 8), (7, 8))
        with self.assertRaises(ValueError):
            EmaSmoother(0)

    def test_deadzone_holds_small_movements(self):
        zone = DeadZone(radius=10)
        self.assertEqual(zone.apply(100, 100), (100, 100))
        self.assertEqual(zone.apply(105, 105), (100, 100))
        self.assertEqual(zone.apply(115, 100), (115, 100))
        zone.reset()
        self.assertEqual(zone.apply(0, 0), (0, 0))

    def test_moving_median_filters_spike(self):
        median = MovingMedianFilter(3)
        for point in [(0, 0), (0, 0), (50, 50)]:
            result = median.update(*point)
        self.assertEqual(result, (0, 0))
        self.assertEqual(median.update(0, 0), (0, 0))


if __name__ == "__main__":
    unittest.main()
