import unittest

import numpy as np

from statistical_benchmark_report import paired_uncertainty, summarize


class StatisticalReportTests(unittest.TestCase):
    def test_summary(self):
        result = summarize(np.array([1.0, 2.0, 3.0]))
        self.assertEqual(result["n"], 3)
        self.assertAlmostEqual(result["mape_percent"], 2.0)

    def test_identical_methods_have_zero_delta(self):
        values = np.array([1.0, 3.0, 2.0])
        result = paired_uncertainty(values, values, draws=2000)
        self.assertEqual(result["delta_mape_pp"], 0.0)
        self.assertEqual(result["bootstrap_ci95_pp"], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
