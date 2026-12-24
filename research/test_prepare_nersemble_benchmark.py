import csv
import tempfile
import unittest
from pathlib import Path

from prepare_nersemble_benchmark import prepare


class NeRSemblePreparationTests(unittest.TestCase):
    def test_explicit_rows_allow_multiple_images_per_subject(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("a.png", "b.png", "a.ply", "b.ply"):
                (root / name).write_bytes(b"fixture")
            manifest = root / "rows.csv"
            with manifest.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=("subject", "image", "pointcloud", "track"))
                writer.writeheader()
                writer.writerow({"subject": "001", "image": "a.png", "pointcloud": "a.ply", "track": "posed"})
                writer.writerow({"subject": "001", "image": "b.png", "pointcloud": "b.ply", "track": "neutral"})
            output = root / "prepared.json"
            result = prepare(root, manifest, output)
            self.assertEqual(result["subjects"], ["001"])
            self.assertEqual(len(result["rows"]), 2)
            self.assertTrue(output.exists())

    def test_rejects_invalid_track(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "a.png").write_bytes(b"fixture")
            (root / "a.ply").write_bytes(b"fixture")
            manifest = root / "rows.csv"
            manifest.write_text("subject,image,pointcloud,track\n001,a.png,a.ply,unknown\n")
            with self.assertRaises(ValueError):
                prepare(root, manifest, root / "prepared.json")

    def test_rejects_duplicate_subject_image(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "a.png").write_bytes(b"fixture")
            (root / "a.ply").write_bytes(b"fixture")
            manifest = root / "rows.csv"
            manifest.write_text(
                "subject,image,pointcloud,track\n001,a.png,a.ply,posed\n001,a.png,a.ply,posed\n"
            )
            with self.assertRaises(ValueError):
                prepare(root, manifest, root / "prepared.json")


if __name__ == "__main__":
    unittest.main()
