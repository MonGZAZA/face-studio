import unittest

import numpy as np

from score_endpoint_pairwise_head import evaluate


class EndpointPairwiseTests(unittest.TestCase):
    def test_evaluate_keeps_subject_alignment(self):
        def row(value, truth):
            return {"feature": np.array([value, value + 1.]), "target_delta": np.zeros(12),
                    "points": np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]]),
                    "truth_ratio": truth, "raw": 1.}
        real = [row(0., 1.), row(1., 1.1), row(2., .9)]
        pan = [row(3., 1.), row(4., 1.1)]
        chosen, cv, predictions, truth = evaluate(real, pan, (.1,))
        self.assertEqual(chosen, .1)
        self.assertEqual(len(predictions), len(truth))
        self.assertIn("0.1", cv)


if __name__ == "__main__":
    unittest.main()
