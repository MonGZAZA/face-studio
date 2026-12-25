"""Structural test for the uncertainty-aware visibility experiment."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "research-data" / "realdenseface-uncertainty-aware-visibility-blend.json"


def main():
    doc = json.loads(REPORT.read_text())
    assert doc["selectedK"] in {0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0}
    assert doc["validation"]["subjects"] == 11
    assert set(doc["external"]) >= {"multiface-holdout", "multiface-expansion"}
    assert all(v["subjects"] > 0 for v in doc["external"].values())
    print("uncertainty-aware visibility blend report: OK")


if __name__ == "__main__":
    main()
