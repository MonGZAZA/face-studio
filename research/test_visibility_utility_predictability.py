"""Structural test for the visibility utility report."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "research-data" / "realdenseface-visibility-utility-predictability.json"


def main():
    doc = json.loads(REPORT.read_text())
    assert doc["train_subjects"] >= 200
    assert doc["validation_subjects"] >= 10
    assert set(doc["regions"]) == {"nose", "eyes", "mouth", "jaw"}
    for row in doc["regions"].values():
        assert row["feature_dimension"] == 60
        assert row["combined_feature_dimension"] > row["feature_dimension"]
        assert len(row["validation_selection"]["rows"]) == doc["validation_subjects"]
    print("visibility utility predictability report: OK")


if __name__ == "__main__":
    main()
