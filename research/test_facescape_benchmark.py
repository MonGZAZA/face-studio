import json
import tempfile
import unittest
from pathlib import Path

from prepare_facescape_benchmark import build_manifest, read_params, select_five_views


class FaceScapeBenchmarkTest(unittest.TestCase):
    def test_selects_five_distinct_views_by_yaw(self):
        views = [{"view": i, "yaw_deg": yaw, "K": [], "Rt": [], "width": 1, "height": 1}
                 for i, yaw in enumerate((-60, -30, 0, 30, 60, 90))]
        selected = select_five_views(views)
        self.assertEqual([row["view"] for row in selected], [0, 1, 2, 3, 4])

    def test_rejects_missing_yaw_coverage(self):
        views = [{"view": i, "yaw_deg": yaw, "K": [], "Rt": [], "width": 1, "height": 1}
                 for i, yaw in enumerate((-60, -30, 0, 5, 10))]
        with self.assertRaises(ValueError):
            select_five_views(views)

    def test_manifest_uses_explicit_mesh_indices(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = root / "images" / "1" / "1_neutral"
            mesh = root / "meshes" / "1"
            image.mkdir(parents=True); mesh.mkdir(parents=True)
            params = {}
            for i, yaw in enumerate((-60, -30, 0, 30, 60)):
                import math
                center = [math.sin(math.radians(yaw)), 0, math.cos(math.radians(yaw))]
                rt = [[1, 0, 0, -center[0]], [0, 1, 0, -center[1]], [0, 0, 1, -center[2]]]
                params.update({f"{i}_valid": True, f"{i}_K": [[1]], f"{i}_Rt": rt,
                               f"{i}_width": 10, f"{i}_height": 10})
            (image / "params.json").write_text(json.dumps(params))
            for i in range(5): (image / f"{i}.jpg").write_bytes(b"x")
            vertices = [(-1, 0, 0), (1, 0, 0), (-.5, 2, 0), (.5, 2, 0)]
            body = "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\nelement face 0\nproperty list uchar int vertex_indices\nend_header\n" + "\n".join("%s %s %s" % p for p in vertices) + "\n"
            (mesh / "1_neutral.ply").write_text(body)
            result = build_manifest(root / "images", root / "meshes",
                                    {"left_alare": 0, "right_alare": 1, "left_endocanthion": 2, "right_endocanthion": 3})
            self.assertEqual(len(result["rows"]), 1)
            self.assertAlmostEqual(result["rows"][0]["truth_ratio"], 2 / 1)


if __name__ == "__main__":
    unittest.main()
