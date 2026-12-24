"""Apply the training-fold-selected anatomical-weighted correction to 3dMDLab."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from experiment_realdenseface_two_view_anatomical_balanced import nasal_output_weights
from score_realdenseface_anchor_corrected_shape import corrected_target, ratio
from score_realdenseface_dense_surface_shape_cues import canonical_fs, dense_shape, fit_model, predict
from score_realdenseface_dense_uv_correction import measurements, write_ply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TARGETS = DATA / "realdenseface-two-view-shape-targets.json"
TRAIN_UV = DATA / "dense-benchmark/uvfacefusion/realdenseface-two-view-train-all/subjects"
UV_3DMD = DATA / "dense-benchmark/uvfacefusion/3dmdlab-real-all/subjects"
FS_INPUTS = DATA / "3dmdlab-face-studio-meshes.json"
EXPERIMENT = DATA / "realdenseface-two-view-anatomical-balanced-predictions.json"
OUT = DATA / "3dmdlab-two-view-anatomical-balanced-transfer.json"


def main() -> None:
    data = json.loads(TARGETS.read_text(encoding="utf-8"))
    train = data["datasets"]["train"]["rows"]
    selected = json.loads(EXPERIMENT.read_text(encoding="utf-8"))["selected"]
    fs_data = json.loads(FS_INPUTS.read_text(encoding="utf-8"))
    fs_template, _ = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    face_ids, bary, mapping_dist = project_template(fs_template, uv_template, uv_faces)
    x = np.asarray([r["positionsCm"] for r in train], dtype=np.float64).reshape(-1, 468, 3)
    y = np.asarray([corrected_target(r) for r in train], dtype=np.float64)
    cues = np.asarray([dense_shape(int(r["subject"]), TRAIN_UV, face_ids, bary, x[i], uv_faces)
                       for i, r in enumerate(train)])
    weights = nasal_output_weights(fs_template, float(selected["nasalWeightPeak"]))
    model = fit_model(x.reshape(len(x), -1), (y * weights[None, :, :]).reshape(len(y), -1), cues,
                      selected["mode"], selected["ridge"], rank=50)
    out_dir = DATA / "3dmdlab-two-view-anatomical-balanced-meshes"
    out_dir.mkdir(exist_ok=True)
    rows = []
    for item in fs_data["rows"]:
        subject = int(item["subject"])
        source = np.asarray(item["geometry"]["positionsCm"], dtype=np.float64).reshape(468, 3)
        cue = dense_shape(subject, UV_3DMD, face_ids, bary, source, uv_faces)
        pred = predict(model, source.reshape(1, -1), cue[None])[0].reshape(468, 3) / weights
        positions = source + float(selected["blendAlpha"]) * (pred - source)
        mesh = out_dir / f"subject-{subject:02d}.ply"
        write_ply(mesh, positions, np.asarray(fs_data["canonicalTemplateTriangles"], dtype=np.int64))
        rows.append({"subject": subject, "positionsCm": positions.reshape(-1).tolist(),
                     "ratio": ratio(positions), "measurements": measurements(positions),
                     "meshPly": str(mesh.relative_to(DATA))})
    result = {"dataset": "iBUG 3dMDLab real external two-view transfer pilot",
              "trainingDataset": "RealDenseFace-Ava256 official train identities", "trainingSubjects": len(train),
              "selectedTrainingOnlyConfiguration": selected, "adaptedOn3dMDLab": False,
              "viewCount": 2, "inputManifestSha256": fs_data["detectorInputManifestSha256"],
              "mappingDistanceCanonicalUnits": {"mean": float(mapping_dist.mean()), "p95": float(np.quantile(mapping_dist, .95))},
              "rows": rows,
              "limitations": ["Four independent external subjects.",
                              "External view poses differ from the fixed RealDenseFace pair.",
                              "No 3dMDLab scan labels used for selection or fitting."]}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selected": selected, "subjects": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
