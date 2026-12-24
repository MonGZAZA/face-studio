import unittest

import numpy as np

from score_endpoint_pairwise_cohort_holdout import paired_bootstrap


class PairwiseCohortTests(unittest.TestCase):
    def test_bootstrap_shape(self):
        interval = paired_bootstrap(np.array([-1., 0., 1.]), draws=2000)
        self.assertEqual(len(interval), 2)
        self.assertLessEqual(interval[0], interval[1])


if __name__ == "__main__":
    unittest.main()
