import unittest

import numpy as np

from ratio_view_reliability import camera_rays, eye_width_reliability, nose_view_reliability


class ViewReliabilityTest(unittest.TestCase):
    def test_eye_width_weights_measure_foreshortening_independent_of_camera_scale(self):
        eyes = np.array([[-1., 0, 0], [1., 0, 0]])
        cameras = np.repeat(np.eye(3, 4)[None], 2, axis=0)
        cameras[:, :, 3] = [[0, 0, 8], [-8, 0, 0]]
        np.testing.assert_allclose(camera_rays(cameras, eyes.mean(axis=0, keepdims=True))[:, 0],
                                   [[0, 0, -1], [1, 0, 0]])
        np.testing.assert_allclose(eye_width_reliability(cameras, eyes), [1., .15])
        np.testing.assert_allclose(eye_width_reliability(cameras * 3.5, eyes), [1., .15])

    def test_occluded_nasal_anchor_has_zero_geometric_weight(self):
        front = np.array([[-2., -2., 0], [2., -2., 0], [0, 2., 0]])
        back = front + [0, 0, 1.]
        mesh = np.vstack([front, back])
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        camera = np.array([[[1., 0, 0, 0], [0, 1., 0, 0], [0, 0, 1., 8]]])
        weights = [.25, .25, .50]
        anchors = [{'face': face, 'weights': weights} for face in faces]
        points = np.asarray(weights) @ mesh[faces]
        reliability = nose_view_reliability(mesh, faces, camera, anchors, points)
        np.testing.assert_allclose(reliability[0], [1., 0., 1., 1.])


if __name__ == '__main__':
    unittest.main()
