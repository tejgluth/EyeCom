import tempfile
import unittest
from pathlib import Path

import numpy as np

from eyecom.synthetic_eye import EYE_HEIGHT, EYE_WIDTH, render_eye
from eyecom.tracking import CropLock
from training.record_eyes import dot_position, save
from training.train_gaze_net import SCALE, load_real, make_examples


class CropLockTests(unittest.TestCase):
    def test_ignores_small_shifts_and_follows_the_head(self):
        lock = CropLock()
        first = lock.update([(100, 100), (200, 100)])
        self.assertIs(lock.update([(106, 104), (206, 104)]), first)
        self.assertEqual(lock.update([(130, 100), (230, 100)]).tolist(), [[130, 100], [230, 100]])


class TrainingDataTests(unittest.TestCase):
    def test_rendered_examples(self):
        images, masks, ellipses, opened = make_examples((20, 3))
        self.assertEqual(images.shape, (20, EYE_HEIGHT, EYE_WIDTH, 1))
        for mask, is_open in zip(masks, opened[:, 0]):
            self.assertEqual(bool(mask.any()), bool(is_open))
        self.assertTrue(((ellipses > 0) & (ellipses < 1)).all())

    def test_recorded_labels_move_with_the_shifted_picture(self):
        image, label = render_eye((0.4, 0.2))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "me.npz"
            save(path, [(image, label.iris + label.pupil, True)] * 3)
            images, masks, ellipses, opened = load_real(path, 10)
        self.assertEqual((len(images), opened.min()), (10, 1.0))
        self.assertGreater(np.ptp(ellipses[:, 0]), 0)
        for mask, ellipse in zip(masks, ellipses * SCALE):
            ys, xs = np.nonzero(mask)
            self.assertAlmostEqual(xs.mean() * 2 + 0.5, ellipse[0], delta=0.5)
            self.assertAlmostEqual(ys.mean() * 2 + 0.5, ellipse[1], delta=0.5)

    def test_dot_stays_on_screen(self):
        points = np.array([dot_position(t / 10) for t in range(600)])
        self.assertTrue(((points > 0) & (points < 1)).all())


if __name__ == "__main__":
    unittest.main()
