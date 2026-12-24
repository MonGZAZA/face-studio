import unittest

import numpy as np

from ratio_geometry import project
from score_joint_endpoint_bundle import optimize_endpoints


class JointEndpointBundleTests(unittest.TestCase):
    def test_perfect_observations_keep_initial_endpoints(self):
        cameras = np.array([
            [[100.0, 0.0, 0.0, 0.0], [0.0, 100.0, 0.0, 0.0], [0.0, 0.0, 1.0, 5.0]],
            [[100.0, 0.0, 0.0, 0.5], [0.0, 100.0, 0.0, 0.0], [0.0, 0.0, 1.0, 5.0]],
            [[100.0, 0.0, 0.0, -0.5], [0.0, 100.0, 0.0, 0.0], [0.0, 0.0, 1.0, 5.0]],
        ])
        initial = np.array([
            [-0.35, 0.0, 0.0], [0.35, 0.0, 0.0],
            [-0.9, 0.8, 0.0], [0.9, 0.8, 0.0],
        ])
        observed = project(cameras, initial)
        refined, diagnostics = optimize_endpoints(initial, cameras, observed, 0.05)
        np.testing.assert_allclose(refined, initial, atol=1e-7)
        self.assertTrue(diagnostics["success"])


if __name__ == "__main__":
    unittest.main()
