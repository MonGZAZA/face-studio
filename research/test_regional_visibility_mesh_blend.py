"""Structural test for the regional visibility mesh-blend experiment."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "research-data" / "realdenseface-regional-visibility-mesh-blend.json"


def main():
    doc = json.loads(REPORT.read_text())
    assert doc["regionsRefined"] == ["nose", "mouth", "jaw"]
    assert doc["poseMode"].startswith("detector-only")
    assert doc["eyesPolicy"] == "baseline frozen; all eye utility predictors failed locked validation"
    assert doc["validation"]["subjects"] == 11
    assert len(doc["validation"]["rows"]) == 11
    assert doc["selected"]["radiusIod"] > 0
    assert 0 < doc["selected"]["strength"] <= 1
    print("regional visibility mesh blend report: OK")


if __name__ == "__main__":
    main()
