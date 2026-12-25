"""Structural test for the target-free OOD gate experiment."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "research-data" / "realdenseface-ood-gated-visibility-blend.json"


def main():
    doc = json.loads(REPORT.read_text())
    assert doc["validation"]["subjects"] == 11
    assert set(doc["external"]) >= {"multiface-holdout", "multiface-expansion", "multiface-fresh-v1"}
    assert doc["external"]["multiface-fresh-v1"]["gatedSubjects"] == 2
    print("OOD-gated visibility blend report: OK")


if __name__ == "__main__":
    main()
