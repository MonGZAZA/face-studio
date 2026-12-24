import tempfile
import unittest
from pathlib import Path

from prepare_now_validation import build_manifest


class NowValidationTests(unittest.TestCase):
    def test_missing_official_index_is_explicit(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(FileNotFoundError, "official NoW validation"):
                build_manifest(Path(root))

    def test_manifest_requires_all_images_and_scan_assets(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            (base / "imagepathsvalidation.txt").write_text("NoW_Dataset/a.png\n", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                build_manifest(base)
            (base / "NoW_Dataset").mkdir()
            (base / "NoW_Dataset/a.png").write_bytes(b"fixture")
            (base / "scans").mkdir()
            (base / "scans_lmks_onlypp").mkdir()
            manifest = build_manifest(base)
            self.assertEqual(manifest["image_count"], 1)


if __name__ == "__main__":
    unittest.main()

