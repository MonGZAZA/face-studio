"""Structural test for the detector-only visibility utility report."""
from pathlib import Path
import json

REPORT = Path(__file__).resolve().parents[1] / "research-data" / "realdenseface-detector-visibility-utility.json"


def main():
    doc = json.loads(REPORT.read_text())
    assert doc["protocol"].startswith("Detector-only")
    assert doc["train_subjects"] >= 200 and doc["validation_subjects"] >= 10
    assert set(doc["regions"]) == {"nose", "eyes", "mouth", "jaw"}
    print("detector visibility utility report: OK")


if __name__ == "__main__":
    main()
