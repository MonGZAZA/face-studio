"""Structural test for the frozen calibration experiment."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "research-data" / "realdenseface-calibrated-visibility-blend.json"


def main():
    doc = json.loads(REPORT.read_text())
    assert doc["validation"]["subjects"] == 11
    assert doc["validation"]["calibratedMapePercent"] < doc["validation"]["baselineMapePercent"]
    assert doc["validation"]["gainVsBlendPp"] > 0
    assert set(doc["external"]) >= {"multiface-holdout", "multiface-expansion"}
    print("calibrated visibility blend report: OK")


if __name__ == "__main__":
    main()
