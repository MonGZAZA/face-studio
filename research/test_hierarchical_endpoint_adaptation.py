import unittest

import numpy as np

from hierarchical_endpoint_adaptation import HierarchicalEndpointAdapter


class HierarchicalEndpointAdaptationTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.ast_x = rng.normal(size=(40, 3))
        self.ast_y = self.ast_x @ np.array([0.2, -0.1, 0.05])

    def test_zero_target_uses_ast_only(self):
        model = HierarchicalEndpointAdapter().fit(self.ast_x, self.ast_y)
        self.assertEqual(model.mode, 'ast_only')
        self.assertEqual(model.intercept, 0.0)
        self.assertEqual(model.predict_log_correction(self.ast_x[:2]).shape, (2,))

    def test_low_shot_adapts_intercept_without_changing_slopes(self):
        target_x = self.ast_x[:2]
        target_y = target_x @ np.array([0.2, -0.1, 0.05]) + 0.4
        model = HierarchicalEndpointAdapter(full_head_min_subjects=4).fit(
            self.ast_x, self.ast_y, target_x, target_y)
        self.assertEqual(model.mode, 'target_intercept')
        residual = model.predict_log_correction(target_x) - target_y
        np.testing.assert_allclose(residual.mean(), 0.0, atol=1e-10)

    def test_four_targets_switch_to_full_head(self):
        target_x = self.ast_x[:4]
        target_y = target_x @ np.array([0.2, -0.1, 0.05]) + 0.4
        model = HierarchicalEndpointAdapter(full_head_min_subjects=4).fit(
            self.ast_x, self.ast_y, target_x, target_y)
        self.assertEqual(model.mode, 'full_mixed_head')


if __name__ == '__main__':
    unittest.main()
