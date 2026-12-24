import unittest

from eyecom.protocol import FLAG_CLICK, FLAG_TRACKING, FrameDecoder, crc8, encode_frame


class ProtocolTests(unittest.TestCase):
    def test_crc8_known_vector(self):
        self.assertEqual(crc8(b"123456789"), 0xF4)

    def test_encode_decode_round_trip(self):
        decoder = FrameDecoder()
        frame = encode_frame(7, 640.4, 360.6, FLAG_CLICK | FLAG_TRACKING)
        decoded = decoder.feed(frame)
        self.assertEqual(len(decoded), 1)
        self.assertEqual(decoded[0].seq, 7)
        self.assertEqual((decoded[0].x, decoded[0].y), (640, 361))
        self.assertEqual(decoded[0].flags, 3)
        self.assertEqual(decoder.dropped, 0)

    def test_decoder_resyncs_after_noise_and_bad_crc(self):
        decoder = FrameDecoder()
        good = encode_frame(1, 100, 200)
        bad = bytearray(good)
        bad[-1] ^= 0xFF
        data = b"\x00\x00" + bytes(bad) + b"\x01" + good
        frames = decoder.feed(data)
        self.assertEqual([f.seq for f in frames], [1])
        self.assertGreater(decoder.dropped, 0)

    def test_decoder_handles_partial_frames(self):
        decoder = FrameDecoder()
        frame = encode_frame(2, 10, 20)
        self.assertEqual(decoder.feed(frame[:4]), [])
        self.assertEqual(len(decoder.feed(frame[4:])), 1)
        with self.assertRaises(ValueError):
            encode_frame(300, 0, 0)


if __name__ == "__main__":
    unittest.main()
