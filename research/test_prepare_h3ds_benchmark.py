import unittest

import numpy as np

from prepare_h3ds_benchmark import choose_views


class H3DSPreparationTests(unittest.TestCase):
    def test_selects_unique_views_near_targets(self):
        cameras = []
        for yaw in np.deg2rad([-60, -30, 0, 30, 60, 90]):
            center = np.array([np.sin(yaw), 0.0, np.cos(yaw)])
            cameras.append((np.eye(3), np.c_[np.eye(3), -center]))
        selected = choose_views(cameras)
        self.assertEqual(len(selected), 5)
        self.assertEqual(len(set(selected)), 5)


if __name__ == "__main__":
    unittest.main()
