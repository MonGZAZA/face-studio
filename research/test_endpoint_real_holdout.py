import unittest

import numpy as np

from score_endpoint_real_holdout import paired_stats


class EndpointRealHoldoutTests(unittest.TestCase):
    def test_equal_errors_have_zero_change(self):
        values = np.array([1.0, 2.0, 3.0])
        report = paired_stats(values, values, draws=2000)
        self.assertEqual(report["delta_mape_pp"], 0.0)
        self.assertEqual(report["bootstrap_ci95_pp"], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
