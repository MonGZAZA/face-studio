"""Test whether a broad top-of-scan crop still supports face registration.

Subject 1 has a manual Faro crop and is the only scan with that reference.
The comparison is strictly a registration feasibility diagnostic, not
multi-subject validation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pye57

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = DATA / "3dwf-auto-crop-registration-scan1.json"

import sys
sys.path.insert(0, str(ROOT / "research"))
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks  # noqa: E402
from score_3dwf_faro_scan1_pilot import register_cloud_to_scan, scan_crop, transform  # noqa: E402


def main() -> None:
    with __import__("zipfile").ZipFile(DATA / "3dwf-2k.zip") as archive:
        cloud = parse_cloud(archive, 1)
        marks = parse_landmarks(archive, 1)
    e57 = pye57.E57(str(DATA / "3dwf-scan1.e57"))
    try:
        scan = e57.read_scan(0, ignore_missing_fields=True)
    finally:
        e57.close()
    full = np.column_stack([scan["cartesianX"], scan["cartesianY"], scan["cartesianZ"]]).astype(np.float64)
    full = full[np.isfinite(full).all(axis=1)]
    top = float(np.quantile(full[:, 1], .999))
    seed = full[full[:, 1] >= np.quantile(full[:, 1], .995)]
    center = np.median(seed[:, [0, 2]], axis=0)
    auto = ((full[:, 1] >= top - .20) & (full[:, 1] <= top + .01) &
            (np.linalg.norm(full[:, [0, 2]] - center, axis=1) <= .35))
    manual_target = scan_crop(full)
    manual_transform, manual_stats = register_cloud_to_scan(cloud, manual_target)
    auto_transform, auto_stats = register_cloud_to_scan(cloud, full[auto])
    manual_marks = transform(marks, manual_transform)
    auto_marks = transform(marks, auto_transform)
    deviations = np.linalg.norm(auto_marks - manual_marks, axis=1) * 1000
    result = {
        "dataset": "3DWF Faro scan 1",
        "status": "single-subject registration feasibility only",
        "manualTargetPoints": int(len(manual_target)), "automaticTargetPoints": int(auto.sum()),
        "manualRegistration": manual_stats, "automaticCropRegistration": auto_stats,
        "manualMappedIodMm": float(np.linalg.norm(manual_marks[0] - manual_marks[1]) * 1000),
        "automaticMappedIodMm": float(np.linalg.norm(auto_marks[0] - auto_marks[1]) * 1000),
        "landmarkTransformDeviationFromManualMm": {
            "mean": float(deviations.mean()), "median": float(np.median(deviations)),
            "max": float(deviations.max()), "perLandmark": deviations.tolist()},
        "interpretation": "The manual crop alignment is only a within-subject reference. Similarity does not validate the automatic registration on other subjects.",
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
