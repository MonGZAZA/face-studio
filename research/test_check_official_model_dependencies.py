import unittest

from check_official_model_dependencies import check


class OfficialDependencyTests(unittest.TestCase):
    def test_current_environment_has_official_preprocessing_dependencies(self):
        result = check()
        self.assertEqual(result["modules"], ["torch", "torchvision", "timm", "facer"])


if __name__ == "__main__":
    unittest.main()
