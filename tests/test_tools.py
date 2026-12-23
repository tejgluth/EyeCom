import json
import unittest

from eyecom.calibration import CalibrationModel, CalibrationSample, make_grid
from tools.field_eval import error_stats, selection_rate, summarize_session
from tools.replay_session import load_samples, replay
from tools.synthetic_trace import features_for_target


class ToolTests(unittest.TestCase):
    def test_error_stats_and_selection_rate(self):
        stats = error_stats([1, 2, 3, 4, 10])
        self.assertEqual(stats["count"], 5)
        self.assertAlmostEqual(stats["mean"], 4.0)
        self.assertEqual(stats["median"], 3.0)
        self.assertEqual(stats["max"], 10.0)
        self.assertEqual(error_stats([])["count"], 0)
        self.assertAlmostEqual(selection_rate([True, False, True, True]), 0.75)
        self.assertEqual(selection_rate([]), 0.0)

    def test_summarize_session_validates_lengths(self):
        summary = summarize_session([(0, 0), (3, 4)], [(0, 0), (0, 0)], [True, False])
        self.assertAlmostEqual(summary["mean"], 2.5)
        self.assertAlmostEqual(summary["selection_rate"], 0.5)
        with self.assertRaises(ValueError):
            summarize_session([(0, 0)], [(0, 0), (1, 1)], [True])

    def test_replay_jsonl(self):
        samples = load_samples([
            json.dumps({"t": 0.0, "features": [0.5, 0.5, 0.5, 0.5]}),
            "",
            json.dumps({"t": 0.5, "features": [0.5, 0.5, 0.5, 0.5]}),
        ])
        model = CalibrationModel([0.0] * 7, [0.0] * 7)
        model = CalibrationModel.fit([
            CalibrationSample(features_for_target((x, y)), (x * 500, y * 400))
            for x, y in make_grid(3, 3)
        ])
        events = replay(model, samples, screen_size=(500, 400))
        self.assertEqual(len(events), 2)
        self.assertIn("click", events[0])
        with self.assertRaises(ValueError):
            load_samples([json.dumps({"t": 1})])


if __name__ == "__main__":
    unittest.main()
