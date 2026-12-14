import unittest

from tools.field_eval import error_stats


class P95IndexRegressionTests(unittest.TestCase):
    def test_p95_uses_ceiling_index_for_twenty_samples(self):
        stats = error_stats(list(range(1, 21)))
        self.assertEqual(stats["p95"], 19.0)


if __name__ == "__main__":
    unittest.main()
