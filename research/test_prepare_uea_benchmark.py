import csv
import tempfile
import unittest
from pathlib import Path

from prepare_uea_benchmark import prepare


class UeaPreparationTests(unittest.TestCase):
    def test_explicit_five_view_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("front.jpg", "lp.jpg", "rp.jpg", "lt.jpg", "rt.jpg", "scan.obj"):
                (root / name).write_bytes(b"fixture")
            manifest = root / "subjects.csv"
            with manifest.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=("subject", "frontal", "left_profile", "right_profile", "left_threequarter", "right_threequarter", "scan"))
                writer.writeheader()
                writer.writerow({"subject": "001", "frontal": "front.jpg", "left_profile": "lp.jpg", "right_profile": "rp.jpg", "left_threequarter": "lt.jpg", "right_threequarter": "rt.jpg", "scan": "scan.obj"})
            output = root / "prepared.json"
            result = prepare(root, manifest, output)
            self.assertEqual(len(result["subjects"]), 1)
            self.assertEqual(result["views"], ["frontal", "left_profile", "right_profile", "left_threequarter", "right_threequarter"])
            self.assertTrue(output.exists())

    def test_rejects_missing_orientation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "subjects.csv"
            manifest.write_text("subject,frontal,left_profile,right_profile,left_threequarter,right_threequarter,scan\n001,,,,,,\n")
            with self.assertRaises(ValueError):
                prepare(root, manifest, root / "prepared.json")


if __name__ == "__main__":
    unittest.main()
