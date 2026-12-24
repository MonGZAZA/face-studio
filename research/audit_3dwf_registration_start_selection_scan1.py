"""Inspect every rigid-orientation start for the 3DWF scan-1 broad crop."""
from __future__ import annotations

import itertools
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pye57
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = DATA / "3dwf-registration-start-selection-scan1.json"
sys.path.insert(0, str(ROOT / "research"))
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks  # noqa: E402
from score_3dwf_faro_scan1_pilot import fit_rigid, scan_crop, transform  # noqa: E402


def main() -> None:
    with zipfile.ZipFile(DATA / "3dwf-2k.zip") as archive:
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
    mask = ((full[:, 1] >= top - .20) & (full[:, 1] <= top + .01) &
            (np.linalg.norm(full[:, [0, 2]] - center, axis=1) <= .35))
    target = full[mask]
    rng = np.random.default_rng(5)
    target_fit = target[rng.choice(len(target), min(20000, len(target)), replace=False)]
    tree = cKDTree(target_fit)
    manual_transform, manual_stats = __import__("score_3dwf_faro_scan1_pilot").register_cloud_to_scan(
        cloud, scan_crop(full))
    manual_marks = transform(marks, manual_transform)
    found = []
    for perm in itertools.permutations(range(3)):
        permutation = np.eye(3)[:, perm]
        for signs in itertools.product((-1, 1), repeat=3):
            initial_rotation = permutation @ np.diag(signs)
            if np.linalg.det(initial_rotation) < 0:
                continue
            moved0 = (cloud - cloud.mean(0)) @ initial_rotation
            initial_scale = float(np.median(np.ptp(target_fit, axis=0)) / np.median(np.ptp(moved0, axis=0)))
            moved = initial_scale * cloud @ initial_rotation + target_fit.mean(0) - initial_scale * cloud.mean(0) @ initial_rotation
            total_rotation, total_translation = initial_rotation, target_fit.mean(0) - initial_scale * cloud.mean(0) @ initial_rotation
            for _ in range(80):
                distances, indices = tree.query(moved)
                keep = distances < np.quantile(distances, .8)
                rotation, translation = fit_rigid(moved[keep], target_fit[indices[keep]])
                moved = moved @ rotation + translation
                total_translation = total_translation @ rotation + translation
                total_rotation = total_rotation @ rotation
            distances = tree.query(moved)[0]
            mapped = transform(marks, (initial_scale, total_rotation, total_translation))
            deviation = np.linalg.norm(mapped - manual_marks, axis=1) * 1000
            iod = float(np.linalg.norm(mapped[0] - mapped[1]) * 1000)
            found.append({"medianResidualMm": float(np.median(distances) * 1000),
                          "p90ResidualMm": float(np.quantile(distances, .9) * 1000),
                          "scale": initial_scale, "iodMm": iod,
                          "meanLandmarkDeviationFromManualMm": float(deviation.mean()),
                          "maxLandmarkDeviationFromManualMm": float(deviation.max()),
                          "plausibleIod40to90": bool(40 <= iod <= 90)})
    found.sort(key=lambda row: row["medianResidualMm"])
    plausible = [row for row in found if row["plausibleIod40to90"]]
    result = {"dataset": "3DWF scan 1, automatic top-of-scan crop",
              "status": "single-subject start-selection audit; not cohort validation",
              "automaticCropPoints": int(len(target)), "manualAlignment": manual_stats,
              "orientationStarts": len(found), "bestByResidual": found[0],
              "bestPlausibleIodByResidual": min(plausible, key=lambda row: row["medianResidualMm"]) if plausible else None,
              "allStartsSortedByResidual": found}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "allStartsSortedByResidual"}, indent=2))


if __name__ == "__main__":
    main()
