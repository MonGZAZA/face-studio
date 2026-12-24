import tempfile
import unittest
from pathlib import Path

import numpy as np

from dense_ply_io import TriangleMesh, read_ply, write_ply
from score_dense_benchmark import barycentric, measure, subdivide


class DenseBenchmarkTest(unittest.TestCase):
    def test_ply_roundtrip_after_pruning(self):
        vertices = np.arange(15).reshape(5, 3) / 7
        mesh = TriangleMesh(vertices, np.array([[0, 2, 4], [1, 2, 3], [2, 3, 4], [2, 2, 4]]))
        mesh.remove_vertices_by_index([1]).remove_degenerate_triangles()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'mesh.ply'
            write_ply(path, mesh)
            points, triangles = read_ply(path)
        np.testing.assert_array_equal(points, vertices[[0, 2, 3, 4]])
        np.testing.assert_array_equal(triangles, [[0, 1, 3], [1, 2, 3]])

    def test_uv_point_survives_subdivision(self):
        uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
        vertices = np.column_stack((uv, [0.1, 0.2, 0.4]))
        faces = np.array([[0, 1, 2]])
        refined, triangles, refined_uv = subdivide(vertices, faces, uv)
        point = np.array([0.6, 0.2])
        index, weights = barycentric(point, refined_uv[triangles])
        self.assertEqual(len(index), 1)
        np.testing.assert_allclose(weights[0] @ refined[triangles[index[0]]], [0.6, 0.2, 0.22])

    def test_ratio_is_invariant_to_global_alignment(self):
        points = np.array([[-1., 0., 0.], [1., 0., 0.], [-2., 3., 0.], [2., 3., 0.]])
        anchors = [{'weights': [1., 0., 0.], 'face': [i, (i + 1) % 4, (i + 2) % 4]} for i in range(4)]
        posed = 3 * points[:, [2, 0, 1]] + [1.7, 2.1, 5.2]
        self.assertAlmostEqual(measure(posed, anchors)[0], 0.5)


if __name__ == '__main__':
    unittest.main()
