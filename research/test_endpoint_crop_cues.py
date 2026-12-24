"""Unit checks for the local gradient descriptor used in the crop ablation."""
import unittest

import numpy as np

from score_endpoint_crop_cues import crop_descriptor


class EndpointCropCueTests(unittest.TestCase):
    def test_descriptor_is_finite_and_compact(self):
        image = np.zeros((80, 80, 3), dtype=np.uint8)
        image[:, 40:] = 255
        feature = crop_descriptor(image, (40, 40), 50)
        self.assertEqual(feature.shape, (32,))
        self.assertTrue(np.isfinite(feature).all())
        self.assertGreater(float(np.linalg.norm(feature)), 0.0)

    def test_flat_crop_has_finite_zero_descriptor(self):
        feature = crop_descriptor(np.full((64, 64, 3), 127, dtype=np.uint8), (32, 32), 40)
        self.assertEqual(feature.shape, (32,))
        self.assertTrue(np.isfinite(feature).all())
        self.assertAlmostEqual(float(np.linalg.norm(feature)), 0.0)


if __name__ == "__main__":
    unittest.main()
