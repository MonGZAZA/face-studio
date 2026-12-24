"""Tune a scan-1 Faro face crop against its existing manual reference only.

This is a single-scan feasibility audit. The chosen crop must not be treated as
validated on the other 87 scans because those scans have no manual face masks.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pye57

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
SCAN = DATA / "3dwf-scan1.e57"
OUT = DATA / "3dwf-face-crop-grid-scan1.json"


def main() -> None:
    e57 = pye57.E57(str(SCAN))
    try:
        scan = e57.read_scan(0, ignore_missing_fields=True)
    finally:
        e57.close()
    points = np.column_stack([scan["cartesianX"], scan["cartesianY"], scan["cartesianZ"]]).astype(np.float64)
    points = points[np.isfinite(points).all(axis=1)]
    # Existing subject-1 manual face crop from score_3dwf_faro_scan1_pilot.py.
    truth = ((points[:, 0] > -.25) & (points[:, 0] < .05) &
             (points[:, 1] > .78) & (points[:, 1] < 1.02) &
             (points[:, 2] > -.05) & (points[:, 2] < .25))
    rows = []
    for quantile in (.995, .9975, .999):
        top = float(np.quantile(points[:, 1], .999))
        seed = points[points[:, 1] >= np.quantile(points[:, 1], quantile)]
        center = np.median(seed[:, [0, 2]], axis=0)
        for depth in (.16, .18, .20, .22, .24):
            for above in (0.0, .01, .02, .05):
                for radius in (.12, .14, .16, .18, .20, .22, .25, .30, .35):
                    candidate = ((points[:, 1] >= top - depth) & (points[:, 1] <= top + above) &
                                 (np.linalg.norm(points[:, [0, 2]] - center, axis=1) <= radius))
                    overlap = int(np.count_nonzero(candidate & truth))
                    rows.append({"seedQuantile": quantile, "depthBelowTopM": depth,
                                 "heightAboveTopM": above, "xzRadiusM": radius,
                                 "candidatePoints": int(candidate.sum()), "manualPoints": int(truth.sum()),
                                 "recall": overlap / max(int(truth.sum()), 1),
                                 "precision": overlap / max(int(candidate.sum()), 1),
                                 "f1": 2 * overlap / max(int(candidate.sum()) + int(truth.sum()), 1)})
    feasible = [r for r in rows if r["recall"] >= .95]
    best = max(feasible, key=lambda r: (r["precision"], r["recall"])) if feasible else None
    result = {"dataset": "3DWF Faro scan 1", "subjectsWithManualFaceCrop": 1,
              "scanPoints": int(len(points)), "manualFacePoints": int(truth.sum()),
              "status": "single-subject crop-rule feasibility; not external validation",
              "oldRule": {"seedQuantile": .995, "depthBelowTopM": .20, "heightAboveTopM": .01,
                          "xzRadiusM": .35}, "bestAtRecallAtLeast95Percent": best,
              "grid": rows}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "grid"}, indent=2))


if __name__ == "__main__":
    main()
