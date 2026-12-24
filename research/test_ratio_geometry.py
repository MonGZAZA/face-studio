import unittest

import numpy as np

from ratio_geometry import project, renderer_cameras, triangulate


class RenderCameraTest(unittest.TestCase):
    def test_recovers_known_points_from_all_five_views(self):
        views = [{'yawDeg': yaw, 'pitchDeg': pitch} for yaw, pitch in
                 [(0, 0), (35, 2), (-35, -1), (60, -2), (-60, 3)]]
        width = 640
        focal = width / (2 * np.tan(np.deg2rad(22.5)))
        intrinsics = np.array([[focal, 0, 320], [0, focal, 320], [0, 0, 1]])
        points = np.array([[-1.8, -1, 3], [1.9, -1.1, 3], [-1.6, 0.4, 2], [1.6, 0.4, 2]])
        independent_pixels = []
        for view in views:
            a = np.deg2rad(view['yawDeg'])
            b = np.deg2rad(view['pitchDeg'])
            x, y, z = points.T
            rotated_x = np.cos(a) * x + np.sin(a) * z
            rotated_z = -np.sin(a) * x + np.cos(a) * z
            rotated_y = np.cos(b) * y - np.sin(b) * rotated_z
            depth = 35 - (np.sin(b) * y + np.cos(b) * rotated_z)
            independent_pixels.append(np.column_stack((320 + focal * rotated_x / depth, 320 - focal * rotated_y / depth)))
        cameras = renderer_cameras(views, 35)
        np.testing.assert_allclose(project(intrinsics @ cameras, points), independent_pixels, atol=1e-10)
        np.testing.assert_allclose(triangulate(intrinsics, cameras, np.array(independent_pixels)), points, atol=1e-10)


if __name__ == '__main__':
    unittest.main()
