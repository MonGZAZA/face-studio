import unittest

from build_final_comparison_table import row


class FinalTableTests(unittest.TestCase):
    def test_difference_fields(self):
        result = row("x", "y", "z", 2, 10, 9, 12, 12)
        self.assertEqual(result["absolute_difference_vs_original_pp"], -2.0)
        self.assertAlmostEqual(result["relative_difference_vs_original_percent"], -16.666666666666668)


if __name__ == "__main__":
    unittest.main()
