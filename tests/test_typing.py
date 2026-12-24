import unittest

from eyecom.typing import KeyboardGrid, TypingBuffer


class TypingTests(unittest.TestCase):
    def test_grid_maps_pixel_to_key(self):
        grid = KeyboardGrid(keys=["A", "B", "C", "D"], columns=2, width=100, height=100)
        self.assertEqual(grid.key_at(10, 10), "A")
        self.assertEqual(grid.key_at(60, 10), "B")
        self.assertEqual(grid.key_at(60, 60), "D")
        self.assertIsNone(grid.key_at(150, 10))
        self.assertEqual(grid.key_bounds("C"), (0.0, 50.0, 50.0, 100.0))

    def test_typing_buffer_actions(self):
        buffer = TypingBuffer(max_length=5)
        for key in ["H", "I", "SPACE", "X", "DEL", "DEL", "CLR"]:
            buffer.press(key)
        self.assertEqual(buffer.text, "")
        for key in ["A", "B", "C", "D", "E", "F"]:
            buffer.press(key)
        self.assertEqual(buffer.text, "ABCDE")
        buffer.backspace()
        self.assertEqual(buffer.text, "ABCD")
        with self.assertRaises(ValueError):
            buffer.press("ENTER")

    def test_default_grid_has_space_and_delete(self):
        grid = KeyboardGrid()
        self.assertIn("SPACE", grid.keys)
        self.assertIn("DEL", grid.keys)


if __name__ == "__main__":
    unittest.main()
