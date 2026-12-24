"""Re-read and audit exported generic-DINOv2 blend meshes and mesh ratios."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dense_ply_io import read_ply
import experiment_normal_guided_local_alar_correction as alar
import experiment_normal_guided_image_crop_blend as exp


BASE = exp.BASE
RESULT = BASE / "generic-dinov2-face-studio-mesh-blend.json"
NORMAL_REPORT = BASE / "generic-dinov2-normal-guided-mesh-validation.json"
RATIO_REPORT = BASE / "generic-dinov2-ratio-recalibration.json"
MESH_DIR = BASE / "generic-dinov2-face-studio-mesh-blend-meshes"
OUT = BASE / "generic-dinov2-blend-mesh-audit.json"


def main() -> None:
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    normal_rows = {int(row["subject"]): row for row in json.loads(NORMAL_REPORT.read_text(encoding="utf-8"))["rows"]}
    ratio_rows = {int(row["subject"]): row for row in json.loads(RATIO_REPORT.read_text(encoding="utf-8"))["validation"]["rows"]}
    alpha = float(result["validation"]["blendWeight"])
    faces = np.asarray(json.loads(exp.FS.read_text(encoding="utf-8"))["triangles"], dtype=np.int64).reshape(-1, 3)
    records = []
    totals = {key: 0 for key in ("degenerate", "orientationFlips", "areaRatioBelow0_1", "areaRatioAbove10")}
    errors = []
    for sid in sorted(normal_rows):
        path = MESH_DIR / f"realdenseface-validation-{sid:03d}.ply"
        vertices, ply_faces = read_ply(path)
        if len(vertices) != 468 or not np.array_equal(ply_faces, faces):
            raise ValueError(f"Unexpected topology for {path}")
        base = np.asarray(normal_rows[sid]["faceStudioPositionsMm"], dtype=np.float64)
        corrected, corrected_faces = read_ply(
            BASE / "generic-dinov2-ratio-recalibrated-meshes" / f"realdenseface-validation-{sid:03d}.ply")
        if not np.array_equal(corrected_faces, faces):
            raise ValueError(f"Unexpected corrected topology for subject {sid}")
        expected = (1. - alpha) * base + alpha * corrected
        reconstruction_error = float(np.max(np.abs(vertices - expected)))
        if reconstruction_error > 1e-8:
            raise ValueError(f"Export does not match selected blend for subject {sid}: {reconstruction_error}")
        quality = alar.mesh_quality(base, vertices, faces)
        for key, value in quality.items():
            totals[key] += value
        measured_ratio = alar.ratio(vertices)
        stored_ratio = float(ratio_rows[sid]["referenceRatio"])
        ape = abs(measured_ratio / stored_ratio - 1.) * 100.
        errors.append(ape)
        records.append({"subject": sid, "vertices": len(vertices), "triangles": len(faces),
                        "maxBlendReconstructionErrorMm": reconstruction_error,
                        "actualMeshRatio": measured_ratio, "ratioApePercent": ape, "quality": quality})
    stored_mape = float(result["validation"]["ratioMapePercent"])
    if abs(float(np.mean(errors)) - stored_mape) > 1e-9:
        raise ValueError("Re-read PLY ratio MAPE differs from reported value")
    audit = {"meshes": len(records), "totalVertices": sum(row["vertices"] for row in records),
             "totalTriangles": sum(row["triangles"] for row in records),
             "actualRatioMapePercentFromPly": float(np.mean(errors)), "storedRatioMapePercent": stored_mape,
             "maxVertexReconstructionErrorMm": max(row["maxBlendReconstructionErrorMm"] for row in records),
             "triangleQualityTotals": totals, "allSafe": not any(totals.values()), "rows": records}
    OUT.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in audit.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
