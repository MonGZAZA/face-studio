"""Structural regression test for the regional utility predictability report."""
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "research-data" / "realdenseface-counterfactual-utility-predictability.json"


def main() -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    assert "232 train identities" in report["protocol"]
    assert report["train_subjects"] == 232
    assert report["validation_subjects"] == 11
    for region in ("nose", "eyes", "mouth", "jaw"):
        rows = report["regions"][region]
        for feature_set in ("full", "mesh_anchor_only", "residual_only", "eye_local", "camera_eye", "image_eye", "camera_image"):
            assert "train_oof" in rows[feature_set]
            assert "validation" in rows[feature_set]
            assert "selection" in rows[feature_set]["validation"]
        assert "full_relative" in rows
        assert "shuffled" in rows
    # The eye gate is deliberately a negative result; keep it from silently
    # turning positive if the report is regenerated with changed inputs.
    assert report["regions"]["eyes"]["camera_eye"]["validation"]["selection"]["selected_gain_mm"] < 0
    print("counterfactual utility predictability report: OK")


if __name__ == "__main__":
    main()
