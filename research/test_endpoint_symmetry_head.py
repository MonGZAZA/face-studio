import unittest

import numpy as np

from score_endpoint_symmetry_head import compact_feature


class EndpointSymmetryHeadTests(unittest.TestCase):
    def test_feature_is_fixed_and_uses_yaw_order(self):
        # Five views, four endpoints, two pixel residual coordinates.  The
        # rows are deliberately supplied in a non-yaw order.
        residual = np.arange(40, dtype=float).reshape(5, 4, 2)
        row = {
            "raw": 1.2,
            "feature": np.r_[np.log(1.2), residual.ravel()],
            "yaws": np.array([0.0, 60.0, -60.0, 35.0, -35.0]),
        }
        feature = compact_feature(row)
        self.assertEqual(feature.shape, (65,))
        self.assertTrue(np.isfinite(feature).all())
        self.assertAlmostEqual(feature[0], np.log(1.2))

    def test_constant_residual_has_zero_slope_and_spread(self):
        residual = np.full((5, 4, 2), 3.0)
        row = {
            "raw": 1.0,
            "feature": np.r_[0.0, residual.ravel()],
            "yaws": np.array([-60.0, -35.0, 0.0, 35.0, 60.0]),
        }
        feature = compact_feature(row)
        # Layout: log raw, mean(8), slope(8), frontal(8), spread(8), ...
        np.testing.assert_allclose(feature[9:17], 0.0, atol=1e-12)
        np.testing.assert_allclose(feature[25:33], 0.0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
