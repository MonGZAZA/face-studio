"""Frozen rank-100 transfer to manually marked five-view Multiface subjects."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

from score_realdenseface_anchor_corrected_shape import corrected_target, ratio
from score_realdenseface_dense_surface_shape_cues import canonical_fs, dense_shape, fit_model, predict
from score_realdenseface_dense_uv_correction import measurements, write_ply
from score_spiga_ratio import reference
from dense_ply_io import read_ply
from benchmark_uv_surface_projection import project_template

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
RAW = DATA / "realdenseface-rank100-multiface-raw.json"
OUT = DATA / "realdenseface-rank100-multiface-transfer-score.json"
MESHES = DATA / "realdenseface-rank100-multiface-meshes"


def main() -> None:
    targets = json.loads((DATA / "realdenseface-shape-correction-targets.json").read_text())
    train = targets["datasets"]["train"]["rows"]
    x = np.asarray([row["positionsCm"] for row in train], dtype=float)
    y = np.asarray([corrected_target(row).reshape(-1) for row in train], dtype=float)
    uv, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    fs_template, fs_faces = canonical_fs()
    face_ids, bary, _ = project_template(fs_template, uv, uv_faces)
    train_root = DATA / "dense-benchmark/uvfacefusion/realdenseface-av256-train-all/subjects"
    dense_train = np.asarray([dense_shape(int(row["subject"]), train_root, face_ids, bary,
        np.asarray(row["positionsCm"]).reshape(468, 3), uv_faces) for row in train])
    model = fit_model(x, y, dense_train, "coordinates_plus_dense_shape", 100.0, rank=100)
    raw = json.loads(RAW.read_text())
    results, rows = [], []
    for source in raw["rows"]:
        dataset = source["dataset"]
        root = DATA / dataset
        manifest = json.loads((root / "input-manifest.json").read_text())
        item = next(r for r in manifest["rows"] if str(r["subject"]) == source["subject"])
        marks_by_identity = json.loads((root / "reference-marks.json").read_text())
        marks = [marks_by_identity[source["identity"]][photo["camera"]] for photo in item["annotation_photos"]]
        ref_points = reference(item["annotation_photos"], marks)
        ref_ratio = float(np.linalg.norm(ref_points[0] - ref_points[1]) / np.linalg.norm(ref_points[2] - ref_points[3]))
        subject_id = int(source["subject"])
        uv_path = DATA / "dense-benchmark/uvfacefusion" / f"{dataset}-all/subjects/{subject_id}/result.ply"
        uv_vertices, uv_topology = read_ply(uv_path)
        if not np.array_equal(uv_topology, uv_faces):
            raise ValueError(f"{dataset}/{subject_id}: UVFaceFusion topology mismatch")
        base = np.asarray(source["positionsCm"], dtype=float).reshape(468, 3)
        dense_mapped = np.einsum("ij,ijk->ik", bary, uv_vertices[uv_faces[face_ids]])
        stable = np.asarray([33, 133, 362, 263, 61, 291, 152])
        from score_realdenseface_shape_correction_surface import similarity_transform
        r, s, t = similarity_transform(dense_mapped[stable] * 10, base[stable] * 10)
        dense_mapped = ((s * dense_mapped * 10) @ r + t) / 10
        pred = predict(model, base.reshape(1, -1), dense_mapped.reshape(1, 468, 3))[0].reshape(468, 3)
        raw_ratio = ratio(base.reshape(-1))
        pred_ratio = ratio(pred.reshape(-1))
        MESHES.mkdir(exist_ok=True)
        mesh_path = MESHES / f"{dataset}-{subject_id}.ply"
        write_ply(mesh_path, pred, fs_faces)
        row = {"dataset": dataset, "subject": subject_id, "identity": source["identity"],
               "referenceRatio": ref_ratio, "rawRatio": raw_ratio, "candidateRatio": pred_ratio,
               "rawApePercent": abs(raw_ratio / ref_ratio - 1) * 100,
               "candidateApePercent": abs(pred_ratio / ref_ratio - 1) * 100,
               "rawNoseWidthCm": measurements(base.reshape(-1))["alarWidthCm"],
               "candidateMeasurementsCm": measurements(pred.reshape(-1)),
               "meshPly": str(mesh_path.relative_to(DATA))}
        rows.append(row)
    delta = np.asarray([r["candidateApePercent"] - r["rawApePercent"] for r in rows])
    rng = np.random.default_rng(20261223)
    boot = rng.choice(delta, size=(50_000, len(delta)), replace=True).mean(axis=1)
    results = {"dataset": "three independent Multiface real-photo five-view cohorts",
        "subjects": len(rows), "method": "frozen RealDenseFace rank-100/ridge-100 coordinates-plus-UVFaceFusion-shape correction; no Multiface tuning",
        "reference": "Four manually marked alar/inner-eye points triangulated from separate annotation-camera images using official camera calibration; annotation views are not reconstruction inputs.",
        "ratio": "3D mesh alar width (Face Studio vertices 129-358) divided by 3D inner-canthal distance (vertices 133-362).",
        "rawMapePercent": float(np.mean([r["rawApePercent"] for r in rows])),
        "candidateMapePercent": float(np.mean([r["candidateApePercent"] for r in rows])),
        "candidateMinusRawMapePp": float(delta.mean()),
        "pairedSubjectBootstrapCi95Pp": [float(v) for v in np.quantile(boot, [.025, .975])],
        "subjectsImproved": int(np.sum(delta < 0)), "subjectsWorsened": int(np.sum(delta > 0)),
        "limitation": "Manual scan-derived reference supports this ratio only; Multiface evaluation does not establish full-surface mesh accuracy or ground truth for nose length/height/depth.", "rows": rows}
    OUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: results[k] for k in ("subjects", "rawMapePercent", "candidateMapePercent", "candidateMinusRawMapePp", "pairedSubjectBootstrapCi95Pp", "subjectsImproved", "subjectsWorsened")}, indent=2))


if __name__ == "__main__":
    main()
