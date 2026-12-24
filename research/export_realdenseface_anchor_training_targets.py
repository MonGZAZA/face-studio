"""Export scan-anchor-consistent training targets for a frozen phone transfer."""
from __future__ import annotations

import json
from pathlib import Path

from score_realdenseface_anchor_corrected_shape import corrected_target
from score_realdenseface_calibrated_uv_triangulation import DATA, TARGETS_PATH


def main() -> None:
    source = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))
    model_report = json.loads((DATA / "realdenseface-anchor-corrected-shape-predictions.json").read_text())
    rows = source["datasets"]["train"]["rows"]
    payload = {
        "protocol": "Direct scan-atlas targets replace the four measured Face Studio endpoint targets; other vertices retain aligned nearest-surface targets. Hyperparameters are copied from the frozen training-only selection in the completed RealDenseFace scorer.",
        "subjects": len(rows),
        "selected": model_report["selected"],
        "ratioSelected": model_report["ratioSelected"],
        "rows": [{"subject": int(row["subject"]),
                  "observedPositionsCm": row["positionsCm"],
                  "targetPositionsCm": corrected_target(row).reshape(-1).tolist()}
                 for row in rows],
    }
    output = DATA / "realdenseface-anchor-corrected-training-targets.json"
    output.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "subjects": len(rows),
                      "selected": payload["selected"]}, indent=2))


if __name__ == "__main__":
    main()
