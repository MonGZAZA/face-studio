"""Structural test for the direct ratio-error selector ablation."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "research-data" / "realdenseface-ratio-aware-counterfactual-selector.json"


def main():
    doc = json.loads(REPORT.read_text())
    assert doc["trainingSubjects"] == 232
    assert doc["validationSubjects"] == 11
    assert set(doc["external"]) >= {"multiface-holdout", "multiface-expansion"}
    assert doc["validation"]["candidateRatioMapePercent"] > doc["validation"]["baselineRatioMapePercent"]
    print("ratio-aware counterfactual selector report: OK")


if __name__ == "__main__":
    main()
