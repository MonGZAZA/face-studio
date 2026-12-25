"""Structural test for the frozen external transfer benchmark."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "research-data" / "multiface-detector-regional-blend-transfer.json"


def main():
    doc = json.loads(REPORT.read_text())
    assert doc["trainingSource"] == "realdenseface"
    assert doc["regionsRefined"] == ["nose", "mouth", "jaw"]
    assert doc["frozenRadiusIod"] == 0.5
    assert doc["frozenStrength"] == 1.0
    assert set(doc["cohorts"]) >= {"multiface-holdout", "multiface-expansion"}
    assert all(v["subjects"] > 0 for v in doc["cohorts"].values())
    print("Multiface detector regional blend transfer report: OK")


if __name__ == "__main__":
    main()
