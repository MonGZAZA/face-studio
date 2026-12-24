"""Transfer the train-selected two-view dense-shape correction to 3dMDLab."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from dense_ply_io import read_ply
from benchmark_uv_surface_projection import project_template
from score_realdenseface_anchor_corrected_shape import corrected_target, ratio
from score_realdenseface_dense_surface_shape_cues import canonical_fs, dense_shape, fit_model, predict
from score_realdenseface_dense_uv_correction import measurements, write_ply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TARGETS = DATA / "realdenseface-two-view-shape-targets.json"
PREDICTIONS = DATA / "realdenseface-two-view-dense-shape-correction-predictions.json"
FS_INPUTS = DATA / "3dmdlab-face-studio-meshes.json"
UV_3DMD = DATA / "dense-benchmark/uvfacefusion/3dmdlab-real-all/subjects"
UV_TRAIN = DATA / "dense-benchmark/uvfacefusion/realdenseface-two-view-train-all/subjects"
OUT = DATA / "3dmdlab-two-view-dense-shape-correction-transfer.json"


def main() -> None:
    target_data = json.loads(TARGETS.read_text(encoding="utf-8"))
    tr = target_data["datasets"]["train"]["rows"]
    selected = json.loads(PREDICTIONS.read_text(encoding="utf-8"))["selected"]
    fs_data = json.loads(FS_INPUTS.read_text(encoding="utf-8"))
    fs_template, _ = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    face_ids, bary, mapping_dist = project_template(fs_template, uv_template, uv_faces)
    x = np.asarray([r["positionsCm"] for r in tr], dtype=np.float64)
    y = np.asarray([corrected_target(r).reshape(-1) for r in tr], dtype=np.float64)
    dense_train = np.asarray([dense_shape(int(r["subject"]), UV_TRAIN, face_ids, bary,
        np.asarray(r["positionsCm"]).reshape(468, 3), uv_faces) for r in tr])
    model = fit_model(x, y, dense_train, selected["mode"], selected["ridge"], rank=50)
    out_dir = DATA / "3dmdlab-two-view-dense-shape-correction-meshes"
    out_dir.mkdir(exist_ok=True)
    rows = []
    for row in fs_data["rows"]:
        subject = int(row["subject"])
        source = np.asarray(row["geometry"]["positionsCm"], dtype=np.float64).reshape(468, 3)
        cue = dense_shape(subject, UV_3DMD, face_ids, bary, source, uv_faces)
        unblended = predict(model, source.reshape(1, -1), cue[None])[0].reshape(468, 3)
        positions = source + float(selected["blendAlpha"]) * (unblended - source)
        mesh = out_dir / f"subject-{subject:02d}.ply"
        write_ply(mesh, positions, np.asarray(fs_data["canonicalTemplateTriangles"], dtype=np.int64))
        rows.append({"subject": subject, "positionsCm": positions.reshape(-1).tolist(),
                     "ratio": ratio(positions), "measurements": measurements(positions),
                     "meshPly": str(mesh.relative_to(DATA))})
    result = {"dataset": "iBUG 3dMDLab real external two-view transfer pilot",
              "trainingDataset": "RealDenseFace-Ava256 official train identities", "trainingSubjects": len(tr),
              "selectedTwoViewConfiguration": selected, "adaptedOn3dMDLab": False,
              "viewCount": 2, "inputManifestSha256": fs_data["detectorInputManifestSha256"],
              "mappingDistanceCanonicalUnits": {"mean": float(mapping_dist.mean()), "p95": float(np.quantile(mapping_dist, .95))},
              "rows": rows,
              "limitations": ["Four independent external subjects.", "External view poses differ from the fixed RealDenseFace pair.", "No 3dMDLab scan labels used for selection or fitting."]}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selected": selected, "subjects": len(rows),
                      "meanRatio": float(np.mean([r["ratio"] for r in rows]))}, indent=2))


if __name__ == "__main__":
    main()
