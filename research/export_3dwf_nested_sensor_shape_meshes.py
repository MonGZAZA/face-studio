"""Export meshes from the nested 3DWF sensor-shape correction experiment."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
RESULT = DATA / "3dwf-nested-sensor-shape-correction.json"
MESH_FILE = DATA / "3dwf-full-fusion-meshes.json"
TOPOLOGY = DATA / "3dwf-dense-pilot-meshes.json"
ARCHIVE = DATA / "3dwf-2k.zip"
OUT_DIR = DATA / "3dwf-nested-sensor-shape-correction-meshes"
sys.path.insert(0, str(ROOT / "research"))
from evaluate_3dwf_nested_sensor_shape_correction import (  # noqa: E402
    estimate_template_residual, fold_for,
)
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks  # noqa: E402


def main() -> None:
    report = json.loads(RESULT.read_text(encoding="utf-8"))
    mesh_data = json.loads(MESH_FILE.read_text(encoding="utf-8"))
    topo_data = json.loads(TOPOLOGY.read_text(encoding="utf-8"))
    faces = np.asarray(topo_data["rows"][0]["triangles"], dtype=np.int64).reshape(-1, 3)
    records = {int(r["subject"]): {"vertices": np.asarray(r["positionsCm"], dtype=np.float64).reshape(-1, 3)}
               for r in mesh_data["rows"]}
    clouds, marks = {}, {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for sid in records:
            clouds[sid] = parse_cloud(archive, sid)
            marks[sid] = parse_landmarks(archive, sid)
    fold_rows = {int(row["outerFold"]): row for row in report["outerFolds"]}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    exported, quality = [], []
    for outer in range(5):
        test_ids = sorted(sid for sid in records if fold_for(sid) == outer)
        train_ids = sorted(sid for sid in records if fold_for(sid) != outer)
        residual, support = estimate_template_residual(train_ids, records, clouds, marks)
        alpha = float(fold_rows[outer]["selectedAlpha"])
        for sid in test_ids:
            base = records[sid]["vertices"]
            candidate = base + alpha * residual
            base_tri = base[faces]
            cand_tri = candidate[faces]
            base_normals = np.cross(base_tri[:, 1] - base_tri[:, 0], base_tri[:, 2] - base_tri[:, 0])
            cand_normals = np.cross(cand_tri[:, 1] - cand_tri[:, 0], cand_tri[:, 2] - cand_tri[:, 0])
            base_area2 = np.linalg.norm(base_normals, axis=1)
            cand_area2 = np.linalg.norm(cand_normals, axis=1)
            flip = (np.einsum("ij,ij->i", base_normals, cand_normals) < 0) & (base_area2 > 1e-10)
            area_ratio = cand_area2 / np.maximum(base_area2, 1e-12)
            iod = float(np.linalg.norm(marks[sid][0] - marks[sid][1]))
            residual_mm_iod = np.linalg.norm(alpha * residual, axis=1) / max(
                np.linalg.norm(base[133] - base[362]), 1e-8)
            output_path = OUT_DIR / f"subject-{sid:03d}.ply"
            trimesh.Trimesh(vertices=candidate, faces=faces, process=False).export(output_path)
            exported.append({"subject": sid, "outerFold": outer, "selectedAlpha": alpha,
                             "candidatePly": output_path.name,
                             "positionsCm": candidate.tolist(),
                             "meshAlarWidthToIodRatio": float(np.linalg.norm(candidate[129] - candidate[358]) /
                                                               np.linalg.norm(candidate[133] - candidate[362]))})
            quality.append({"subject": sid, "supportedCorrectionVertices": int(support.sum()),
                            "maxCorrectionIod": float(residual_mm_iod.max()),
                            "degenerateTriangles": int((cand_area2 <= 1e-10).sum()),
                            "triangleFlipsVsBaseline": int(flip.sum()),
                            "triangleAreaRatioMedian": float(np.median(area_ratio)),
                            "triangleAreaRatioP01": float(np.quantile(area_ratio, .01)),
                            "triangleAreaRatioP99": float(np.quantile(area_ratio, .99)),
                            "alignmentIodCloudUnits": float(iod)})
    ratios = np.asarray([r["meshAlarWidthToIodRatio"] for r in exported])
    quality_summary = {
        "subjects": len(quality),
        "degenerateTrianglesTotal": int(sum(r["degenerateTriangles"] for r in quality)),
        "triangleFlipsTotal": int(sum(r["triangleFlipsVsBaseline"] for r in quality)),
        "maxCorrectionIodP90": float(np.quantile([r["maxCorrectionIod"] for r in quality], .9)),
        "minimumTriangleAreaRatioP01": float(min(r["triangleAreaRatioP01"] for r in quality)),
        "maximumTriangleAreaRatioP99": float(max(r["triangleAreaRatioP99"] for r in quality)),
        "meanMeshDerivedAlarWidthToIod": float(ratios.mean()),
        "medianMeshDerivedAlarWidthToIod": float(np.median(ratios)),
        "meshRatioIsGroundTruthScored": False,
    }
    out = {"dataset": "3DWF", "method": report["method"],
           "coordinateUnits": "centimeters in the original Face Studio mesh frame",
           "selection": "per-subject nested five-fold; each mesh correction trained on the other four outer folds",
           "topology": faces.tolist(), "qualitySummary": quality_summary,
           "meshQualityPerSubject": quality, "meshes": exported}
    path = OUT_DIR / "meshes-and-measurements.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(path), "plyDirectory": str(OUT_DIR),
                      "qualitySummary": quality_summary}, indent=2))


if __name__ == "__main__":
    main()
