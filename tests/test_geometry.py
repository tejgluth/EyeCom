import math
import unittest

from eyecom.geometry import (
    LEFT_IRIS,
    RIGHT_IRIS,
    eye_aspect_ratio,
    frame_is_usable,
    gaze_features,
    inter_eye_distance,
    iris_center,
)


class GeometryTests(unittest.TestCase):
    def test_iris_center_averages_normalized_landmarks(self):
        landmarks = [(0.0, 0.0)] * 500
        for i in RIGHT_IRIS:
            landmarks[i] = (0.5, 0.25)
        landmarks[RIGHT_IRIS[0]] = (0.52, 0.27)
        center = iris_center(landmarks, RIGHT_IRIS, 640, 480)
        self.assertAlmostEqual(center[0], 0.504 * 640)
        self.assertAlmostEqual(center[1], 0.254 * 480)

    def test_iris_center_rejects_bad_input(self):
        self.assertIsNone(iris_center([], RIGHT_IRIS, 640, 480))
        self.assertIsNone(iris_center([(float("nan"), 0.5)] * 500, RIGHT_IRIS, 640, 480))
        with self.assertRaises(ValueError):
            iris_center([(0.5, 0.5)] * 500, RIGHT_IRIS, 0, 480)

    def test_gaze_features_normalizes_pixels(self):
        features = gaze_features((320.0, 240.0), (480.0, 240.0), (640, 480))
        self.assertEqual(features, [0.5, 0.5, 0.75, 0.5])

    def test_gaze_features_rejects_non_finite(self):
        with self.assertRaises(ValueError):
            gaze_features((math.inf, 0.0), (1.0, 1.0), (640, 480))

    def test_inter_eye_distance_and_quality(self):
        left, right = (200.0, 240.0), (440.0, 240.0)
        self.assertAlmostEqual(inter_eye_distance(left, right), 240.0)
        self.assertTrue(frame_is_usable(left, right, (640, 480)))
        self.assertFalse(frame_is_usable(None, right, (640, 480)))
        self.assertFalse(frame_is_usable((0.0, 0.0), (5.0, 0.0), (640, 480)))

    def test_eye_aspect_ratio(self):
        self.assertAlmostEqual(eye_aspect_ratio((0.0, 0.1), (0.0, -0.1), (-0.5, 0.0), (0.5, 0.0)), 0.1)
        self.assertEqual(eye_aspect_ratio((0.0, 0.1), (0.0, -0.1), (0.0, 0.0), (0.0, 0.0)), 0.0)


if __name__ == "__main__":
    unittest.main()
