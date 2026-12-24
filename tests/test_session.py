import json
import unittest

import numpy as np

from eyecom.adaptation import AdaptiveCalibration
from eyecom.calibration import CalibrationModel, CalibrationSample, make_grid
from eyecom.language import WordModel
from eyecom.session import CALIBRATING, PAUSED, TYPING, Session
from eyecom.ui import KeyboardLayout
from eyecom.virtual_user import VirtualUser


def drive(session, user, limit=120.0, fps=30.0):
    """Skip the camera: hand the wearer's true gaze to the session."""
    now = 0.0
    while now < limit and not user.done(session):
        (x, y), blinking = user.look(session, now)
        features = None if blinking else [0.5 + 0.1 * x, 0.5 + 0.06 * y] * 2
        session.update(features, now)
        now += 1.0 / fps
    return now


class LanguageTests(unittest.TestCase):
    def test_predicts_and_completes(self):
        words = WordModel(["the", "water", "watch"])
        self.assertEqual(words.confident_letter("I WA"), ("T", 1.0))
        self.assertIsNone(words.confident_letter("I "))
        self.assertEqual(words.suggest("I WAT"), ["WATER", "WATCH"])
        self.assertEqual(words.confident_letter("THE"), ("SPACE", 1.0))
        self.assertEqual(words.next_letter("ZZ"), {})
        self.assertAlmostEqual(sum(words.next_letter("").values()), 1.0)

    def test_bundled_words_can_all_be_typed(self):
        keys = set(KeyboardLayout(640, 400).grid.keys)
        for word in WordModel().weights:
            self.assertTrue(set(word.upper()) <= keys, word)


class LayoutTests(unittest.TestCase):
    def test_every_target_center_maps_back(self):
        for size in ((128, 64), (640, 400), (1280, 720)):
            layout = KeyboardLayout(*size)
            for target in [("word", i) for i in range(3)] + [("key", k) for k in layout.grid.keys]:
                self.assertEqual(layout.target_at(*layout.center(target)), target)
        self.assertIsNone(KeyboardLayout(640, 400).target_at(5, 5))
        with self.assertRaises(ValueError):
            KeyboardLayout(64, 32)


class SessionTests(unittest.TestCase):
    def test_types_a_phrase_on_each_display_size(self):
        for size in ((128, 64), (640, 400), (1280, 720)):
            session, user = Session(size), VirtualUser("HELLO I NEED HELP")
            drive(session, user)
            self.assertEqual(session.text, "HELLO I NEED HELP", size)
            self.assertNotIn("DEL", session.presses)
            self.assertEqual(session.render().size, size)

    def test_word_suggestions_save_key_presses(self):
        session, user = Session(), VirtualUser("THANK YOU DOCTOR", use_suggestions=True)
        drive(session, user)
        self.assertEqual(session.text.strip(), "THANK YOU DOCTOR")
        self.assertLess(len(session.presses), len("THANK YOU DOCTOR"))

    def test_calibration_waits_while_no_eye_is_seen(self):
        session = Session()
        first = session.target
        for i in range(300):
            session.update(None, i / 30)
        self.assertEqual((session.state, session.target), (CALIBRATING, first))

    def test_eyes_closed_never_types(self):
        session, user = Session(), VirtualUser("A")
        now = drive(session, user)
        for i in range(300):
            session.update(None, now + i / 30)
        self.assertEqual(session.text, "A")
        self.assertFalse(session.tracking)

    def test_pause_stops_typing_and_resumes(self):
        session, user = Session(), VirtualUser("A")
        now = drive(session, user)
        session.toggle_pause()
        self.assertEqual(session.state, PAUSED)
        for i in range(120):
            session.update([0.5] * 4, now + i / 30)
        self.assertEqual(session.text, "A")
        session.render()
        session.toggle_pause()
        self.assertEqual(session.state, TYPING)

    def test_saved_calibration_skips_calibrating(self):
        saved = []
        drive(Session(on_calibrated=saved.append), VirtualUser("A"))
        model = CalibrationModel.from_dict(json.loads(saved[0].to_json()))
        session = Session(calibration=model)
        self.assertEqual(session.state, TYPING)
        drive(session, VirtualUser("HI"))
        self.assertEqual(session.text, "HI")


class AdaptationTests(unittest.TestCase):
    def setUp(self):
        self.base = CalibrationModel.fit(
            CalibrationSample([x, y, x, y], (x * 1000, y * 500)) for x, y in make_grid()
        )

    def test_learns_a_uniform_shift(self):
        model = AdaptiveCalibration(self.base, (1000, 500))
        rng = np.random.default_rng(0)
        for _ in range(30):
            x, y = rng.uniform((100, 100), (900, 450))
            model.propose((x + 40, y - 20), (x, y))
        model.settle(True)
        x, y = model.correct((540, 230))
        self.assertAlmostEqual(x, 500, delta=5)
        self.assertAlmostEqual(y, 250, delta=5)
        self.assertLess(model.drift()["offset_px"][0], -30)

    def test_corrected_mistakes_are_not_learned(self):
        model = AdaptiveCalibration(self.base, (1000, 500))
        for _ in range(20):
            model.propose((540, 230), (500, 250))
            model.settle(False)
        self.assertEqual(len(model.examples), 0)
        self.assertEqual(model.correct((540, 230)), (540.0, 230.0))


if __name__ == "__main__":
    unittest.main()
