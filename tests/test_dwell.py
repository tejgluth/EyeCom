import unittest

from eyecom.dwell import DwellClick


class DwellTests(unittest.TestCase):
    def test_click_after_dwell_time(self):
        dwell = DwellClick(dwell_time=1.0, radius_px=30, cooldown=0.5)
        self.assertFalse(dwell.update(10, 10, 0.0))
        self.assertFalse(dwell.update(15, 10, 0.5))
        self.assertAlmostEqual(dwell.progress(15, 10, 0.5), 0.5)
        self.assertTrue(dwell.update(20, 10, 1.0))
        self.assertEqual(dwell.progress(20, 10, 1.1), 0.0)

    def test_moving_outside_radius_resets_anchor(self):
        dwell = DwellClick(dwell_time=0.5, radius_px=10)
        dwell.update(0, 0, 0.0)
        self.assertFalse(dwell.update(50, 50, 0.25))
        self.assertFalse(dwell.update(50, 50, 0.5))
        self.assertTrue(dwell.update(50, 50, 0.76))

    def test_cooldown_blocks_immediate_click(self):
        dwell = DwellClick(dwell_time=0.5, radius_px=10, cooldown=1.0)
        dwell.update(0, 0, 0.0)
        self.assertTrue(dwell.update(0, 0, 0.5))
        self.assertFalse(dwell.update(0, 0, 1.0))
        self.assertFalse(dwell.update(0, 0, 1.4))
        self.assertTrue(dwell.update(0, 0, 1.9))

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            DwellClick(dwell_time=0)
        with self.assertRaises(ValueError):
            DwellClick(radius_px=-1)


if __name__ == "__main__":
    unittest.main()
