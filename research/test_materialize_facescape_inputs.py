import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from materialize_facescape_inputs import materialize


class MaterializeFaceScapeTest(unittest.TestCase):
    def test_writes_five_pngs_and_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            source.mkdir()
            mesh = source / "mesh.ply"
            mesh.write_bytes(b"mesh")
            images = []
            for i in range(5):
                path = source / f"{i}.jpg"
                self.assertTrue(cv2.imwrite(str(path), np.full((8, 10, 3), i, dtype=np.uint8)))
                images.append({"view": i, "image": str(path), "K": [[5, 0, 4], [0, 5, 4], [0, 0, 1]],
                               "Rt": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1]], "width": 10, "height": 8,
                               "distortion": [0, 0, 0, 0, 0]})
            manifest = source / "manifest.json"
            manifest.write_text(json.dumps({"protocol": {}, "rows": [{"identity": "1", "expression": "1_neutral",
                "mesh": str(mesh), "truth_ratio": 1.2, "landmark_indices": {"left_alare": 1, "right_alare": 2,
                "left_endocanthion": 3, "right_endocanthion": 4}, "views": images}]}))
            out = root / "out"
            result = materialize(manifest, out)
            self.assertEqual(len(result["rows"]), 1)
            self.assertEqual(len(list((out / "captures" / "1_1_neutral").glob("*.png"))), 5)
            saved = json.loads((out / "input-manifest.json").read_text())
            self.assertEqual(saved["rows"][0]["truth_ratio"], 1.2)


if __name__ == "__main__":
    unittest.main()
