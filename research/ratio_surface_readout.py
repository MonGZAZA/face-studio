"""Train an anatomically local, scale-free readout on fixed-topology meshes."""
import numpy as np

from score_dense_benchmark import FRONTAL_ANCHORS, barycentric


class SurfaceReadout:
    def __init__(self, template, faces):
        grid = np.array([(dx, dy) for dx in np.linspace(-.06, .06, 7)
                         for dy in np.linspace(-.06, .06, 7)])
        triangles = template[faces, :2]

        def point(xy):
            hits, weights = barycentric(xy, triangles)
            if not len(hits):
                return None
            index = np.argmax((template[faces[hits], 2] * weights).sum(axis=1))
            return faces[hits[index]], weights[index]

        self.exocanthions = [point(xy) for xy in [(-.405, .215), (.405, .215)]]
        candidates = []
        for group in (FRONTAL_ANCHORS[:2], FRONTAL_ANCHORS[2:]):
            pairs = [group + offset * np.array([[-1, 1], [1, 1]]) for offset in grid]
            candidates.append([[point(xy) for xy in pair] for pair in pairs])
        valid = np.array([all(point is not None for pair in group_pairs for point in pair)
                          for group_pairs in zip(*candidates, strict=True)])
        self.offsets = grid[valid]
        self.pairs = [[pair for pair, present in zip(group, valid, strict=True) if present] for group in candidates]
        self.penalty = .005 * np.linalg.norm(self.offsets, axis=1) / .06

    def widths(self, mesh):
        def width(pair):
            a, b = (w @ mesh[triangle] for triangle, w in pair)
            return np.linalg.norm(a - b)

        normalizer = width(self.exocanthions)
        if normalizer <= 0:
            raise ValueError('Collapsed outer-eye points')
        return np.asarray([[width(pair) / normalizer for pair in candidates] for candidates in self.pairs])

    def train(self, candidates, reference):
        relative_error = np.abs(candidates / reference[:, :, None] - 1).mean(axis=0)
        return (relative_error + self.penalty).argmin(axis=1)

    @staticmethod
    def ratio(candidates, indices):
        return candidates[..., 0, indices[0]] / candidates[..., 1, indices[1]]
