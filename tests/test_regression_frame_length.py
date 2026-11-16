import unittest

from eyecom.protocol import FrameDecoder


class FrameLengthRegressionTests(unittest.TestCase):
    def test_short_declared_frame_is_dropped_instead_of_raising(self):
        decoder = FrameDecoder()
        malformed = bytes([0xEC, 5]) + bytes(7)
        self.assertEqual(decoder.feed(malformed), [])
        self.assertGreater(decoder.seen_dropped if hasattr(decoder, "seen_dropped") else decoder.dropped, 0)


if __name__ == "__main__":
    unittest.main()
