"""Regression check for transferring the fixed facial anchors between UV atlases."""
import unittest
from pathlib import Path

import numpy as np

from ratio_realdenseface import DenseLandmarkPrior
from run_mica_multiface import mica_readout
from score_cross_dataset_ratios import uv_assets


class UVTransferTest(unittest.TestCase):
    def test_fixed_anchors_match_vertex_topology(self):
        data = Path('research-data')
        asset = data / 'dense-weights/realdenseface-flame-assets.npz'
        head = data / 'pixel3dmm/assets/head_template.obj'
        if not asset.exists() or not head.exists():
            self.skipTest('Downloaded research assets are unavailable')
        model = DenseLandmarkPrior.__new__(DenseLandmarkPrior)
        with np.load(asset) as flame:
            model.vertex_uv = flame['vertex_uvs'].copy()
            transferred = mica_readout(data, flame['faces'])
        lines = head.read_text().splitlines()
        model.source_uv = np.array([line.split()[1:3] for line in lines if line.startswith('vt ')], dtype=float)
        model.source_uv[:, 1] = 1 - model.source_uv[:, 1]
        model.source_corners = np.array([[p.split('/')[:2] for p in line.split()[1:]]
                                         for line in lines if line.startswith('f ')], dtype=int) - 1
        assets = uv_assets(data)
        mapped = model.transfer_reference_uv([anchor['uv'] for anchor in assets[3]])
        expected = np.asarray([weight @ model.vertex_uv[indices] for indices, weight in transferred])
        np.testing.assert_allclose(mapped, expected, atol=1e-7, rtol=0)


if __name__ == '__main__':
    unittest.main()
