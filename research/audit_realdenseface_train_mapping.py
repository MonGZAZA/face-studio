"""Audit that transferred inner-eye endpoints project above alar endpoints."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def audit(capture: Path) -> dict:
    manifest_path = capture / "input-manifest.json"
    refs_path = capture / "reference-ratios.json"
    manifest_bytes, refs_bytes = manifest_path.read_bytes(), refs_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    references = json.loads(refs_bytes)["subjects"]
    rows = []
    failures = []
    margins = []
    for subject_row in manifest["rows"]:
        subject = str(subject_row["subject"])
        points = np.asarray(references[subject]["reference_points_world"], dtype=float)
        if points.shape != (4, 3) or not np.isfinite(points).all():
            raise ValueError(f"Invalid endpoint coordinates for subject {subject}")
        for photo in subject_row["photos"]:
            extrinsics = np.asarray(photo["extrinsics"], dtype=float)
            intrinsics = np.asarray(photo["intrinsics"], dtype=float)
            if extrinsics.shape != (3, 4) or intrinsics.shape != (3, 3):
                raise ValueError(f"Invalid camera matrix for subject {subject}, view {photo['view']}")
            camera_points = points @ extrinsics[:, :3].T + extrinsics[:, 3]
            if not np.isfinite(camera_points).all() or np.any(camera_points[:, 2] <= 0):
                margin = None
                failure = "endpoint behind camera or nonfinite projection"
            else:
                image_y = intrinsics[1, 1] * camera_points[:, 1] / camera_points[:, 2] + intrinsics[1, 2]
                margin = float(np.mean(image_y[:2]) - np.mean(image_y[2:]))
                failure = "inner-eye midpoint not above alar midpoint" if margin <= 0 else None
            if margin is not None:
                margins.append(margin)
            if failure:
                failures.append({"subject": int(subject), "view": int(photo["view"]),
                                 "camera_id": str(photo["camera_id"]), "margin_px": margin,
                                 "reason": failure})
            rows.append({"subject": int(subject), "view": int(photo["view"]),
                         "camera_id": str(photo["camera_id"]), "eye_above_alar_margin_px": margin})
    finite_margins = np.asarray([value for value in margins if np.isfinite(value)], dtype=float)
    result = {
        "dataset": manifest.get("dataset"),
        "split": manifest.get("subject_split"),
        "subjects": len(manifest["rows"]),
        "views": len(rows),
        "passed_views": len(rows) - len(failures),
        "failed_views": failures,
        "minimum_eye_above_alar_margin_px": float(finite_margins.min()) if finite_margins.size else None,
        "median_eye_above_alar_margin_px": float(np.median(finite_margins)) if finite_margins.size else None,
        "p01_eye_above_alar_margin_px": float(np.quantile(finite_margins, .01)) if finite_margins.size else None,
        "input_sha256": {
            "input-manifest.json": hashlib.sha256(manifest_bytes).hexdigest(),
            "reference-ratios.json": hashlib.sha256(refs_bytes).hexdigest(),
        },
        "rows": rows,
    }
    output = capture / "endpoint-mapping-audit.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if failures:
        raise SystemExit(f"{len(failures)}/{len(rows)} projected views failed endpoint-order check; see {output}")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))
    return result


if __name__ == "__main__":
    audit(Path("research-data/realdenseface-av256-train"))
