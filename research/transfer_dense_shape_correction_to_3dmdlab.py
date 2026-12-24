"""Apply the train-selected dense-shape correction unchanged to 3dMDLab."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from dense_ply_io import read_ply
from score_realdenseface_anchor_corrected_shape import corrected_target, ratio
from score_realdenseface_dense_surface_shape_cues import (
    UV_ROOT, canonical_fs, dense_shape, fit_model, predict,
)
from score_realdenseface_dense_uv_correction import TARGETS_PATH, measurements, write_ply
from benchmark_uv_surface_projection import project_template

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
FS_PATH = DATA / "3dmdlab-face-studio-meshes.json"
OUT = DATA / "3dmdlab-dense-shape-correction-transfer.json"
UV_3DMD = DATA / "dense-benchmark" / "uvfacefusion" / "3dmdlab-real-all" / "subjects"


def main() -> None:
    target_data = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))
    tr = target_data["datasets"]["train"]["rows"]
    pred_data = json.loads((DATA / "realdenseface-anchor-corrected-dense-shape-cues-predictions.json").read_text(encoding="utf-8"))
    selected = pred_data["selected"]
    fs_data = json.loads(FS_PATH.read_text(encoding="utf-8"))
    fs_template, _ = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    face_ids, bary, mapping_dist = project_template(fs_template, uv_template, uv_faces)
    x = np.asarray([r["positionsCm"] for r in tr], dtype=np.float64)
    y = np.asarray([corrected_target(r).reshape(-1) for r in tr])
    dense_train = np.asarray([dense_shape(int(r["subject"]), UV_ROOT, face_ids, bary,
                                          np.asarray(r["positionsCm"]).reshape(468, 3), uv_faces) for r in tr])
    model = fit_model(x, y, dense_train, selected["mode"], selected["ridge"], rank=50)
    out_dir = DATA / "3dmdlab-dense-shape-correction-meshes"
    out_dir.mkdir(exist_ok=True)
    rows = []
    for row in fs_data["rows"]:
        subject = int(row["subject"])
        source = np.asarray(row["geometry"]["positionsCm"], dtype=np.float64).reshape(1, 468, 3)
        dense = dense_shape(subject, UV_3DMD, face_ids, bary, source[0], uv_faces)
        prediction = predict(model, source.reshape(1, -1), dense[None])
        positions = prediction.reshape(468, 3)
        filename = f"subject-{subject:02d}.ply"
        write_ply(out_dir / filename, positions, fs_data["canonicalTemplateTriangles"])
        rows.append({"subject": subject, "positionsCm": positions.reshape(-1).tolist(),
                     "ratio": ratio(positions), "measurements": measurements(positions),
                     "meshPly": str((out_dir / filename).relative_to(DATA))})
    result = {"dataset": "iBUG 3dMDLab real external transfer pilot",
              "trainingDataset": "RealDenseFace-Ava256 train split only", "trainingSubjects": len(tr),
              "selectedTrainCvConfiguration": selected, "adaptedOn3dMDLab": False,
              "inputManifestSha256": fs_data["detectorInputManifestSha256"],
              "denseCue": "UVFaceFusion predicted mesh, barycentrically mapped from the canonical dense topology to Face Studio's 468-vertex topology and aligned using seven non-nasal anchors.",
              "limits": ["Four independent subjects only.", "Two external input views versus five views in training.", "No 3dMDLab scan labels were used for fitting or hyperparameter selection."],
              "mappingDistanceCanonicalUnits": {"mean": float(mapping_dist.mean()), "p95": float(np.quantile(mapping_dist, .95))},
              "rows": rows}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selected": selected,
                      "meanRatio": float(np.mean([r["ratio"] for r in rows])), "subjects": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
