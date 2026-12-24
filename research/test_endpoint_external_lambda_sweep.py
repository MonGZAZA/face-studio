import unittest

import numpy as np


class ExternalSweepTests(unittest.TestCase):
    def test_lambda_grid_is_numeric(self):
        values = (.01, .1, 1., 10., 100.)
        self.assertTrue(np.all(np.asarray(values) > 0))
        self.assertEqual(len(values), 5)


if __name__ == "__main__":
    unittest.main()
