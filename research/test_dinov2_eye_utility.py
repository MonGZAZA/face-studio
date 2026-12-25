"""Structural checks for the frozen DINOv2 utility experiment."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "research-data" / "realdenseface-dinov2-eye-utility.json"
CACHE = ROOT / "research-data" / "realdenseface-eye-dinov2-view-cache.npy"


def main() -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    assert report["train_subjects"] == 232
    assert report["validation_subjects"] == 11
    assert CACHE.is_file()
    for region in ("nose", "eyes", "mouth", "jaw"):
        assert "validation" in report["regions"][region]
        assert "selection" in report["regions"][region]["validation"]
    # Keep the negative eye result explicit when the cache/report is regenerated.
    assert report["regions"]["eyes"]["validation"]["selection"]["selected_gain_mm"] < 0
    print("DINOv2 eye utility report: OK")


if __name__ == "__main__":
    main()
