import unittest

from score_fair_local_blend import mape


class FairLocalBlendTests(unittest.TestCase):
    def test_mape_is_absolute_relative_error(self):
        self.assertAlmostEqual(mape([1.1, 0.9], [1.0, 1.0]), 10.0)


if __name__ == "__main__":
    unittest.main()
