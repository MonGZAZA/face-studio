import tempfile
import unittest
from pathlib import Path

from verify_research_deliverables import verify


class DeliverableVerificationTests(unittest.TestCase):
    def test_current_repository_is_complete_for_declared_artifacts(self):
        result = verify()
        self.assertGreaterEqual(result["comparison_rows"], 6)
        self.assertTrue(result["limitations_recorded"])

    def test_missing_artifact_is_not_silent(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(AssertionError):
                verify(root)


if __name__ == "__main__":
    unittest.main()
