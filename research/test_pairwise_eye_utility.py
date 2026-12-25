"""Structural check for the pairwise ranking negative control."""
from __future__ import annotations
import json
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1] / "research-data" / "realdenseface-pairwise-eye-utility.json"


def main():
    d = json.loads(REPORT.read_text(encoding="utf-8"))
    assert d["train_subjects"] == 232 and d["validation_subjects"] == 11
    assert d["validation"]["selected_gain_mm"] < 0
    print("pairwise eye utility report: OK")


if __name__ == "__main__": main()
