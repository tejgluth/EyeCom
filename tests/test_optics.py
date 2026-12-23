import unittest

from optics.comsol.scan_analysis import bandwidth_nm, loss_db, parse_scan, peak_efficiency, summarize_scan


ROWS = [
    {"wavelength_nm": "520", "coupling_efficiency": "0.41"},
    {"wavelength_nm": "532", "coupling_efficiency": "0.71"},
    {"wavelength_nm": "535", "coupling_efficiency": "0.68"},
    {"wavelength_nm": "550", "coupling_efficiency": "0.33"},
]


class OpticsTests(unittest.TestCase):
    def test_parse_and_peak(self):
        points = parse_scan(ROWS)
        self.assertEqual(len(points), 4)
        self.assertEqual(points[0][0], 520.0)
        self.assertEqual(peak_efficiency(points), (532.0, 0.71))
        with self.assertRaises(ValueError):
            parse_scan([{"wavelength_nm": "bad"}])

    def test_loss_and_bandwidth(self):
        self.assertAlmostEqual(loss_db(0.5), 3.0103, places=3)
        self.assertEqual(loss_db(0.0), float("inf"))
        self.assertAlmostEqual(bandwidth_nm(parse_scan(ROWS)), 15.0)
        summary = summarize_scan(ROWS)
        self.assertEqual(summary["peak_wavelength_nm"], 532.0)
        self.assertEqual(summary["points"], 4)
        with self.assertRaises(ValueError):
            peak_efficiency([])


if __name__ == "__main__":
    unittest.main()
