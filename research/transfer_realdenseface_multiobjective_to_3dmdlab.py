"""Transfer the frozen RealDenseFace multi-objective mesh correction to 3dMDLab."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from score_realdenseface_anchor_corrected_shape import corrected_target, ratio
from score_realdenseface_dense_surface_shape_cues import (
    UV_ROOT, canonical_fs, dense_shape, fit_model, predict,
)
from score_realdenseface_dense_uv_correction import TARGETS_PATH, measurements, write_ply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
SWEEP = DATA / "realdenseface-dense-cue-multiobjective-sweep.json"
FS_PATH = DATA / "3dmdlab-face-studio-meshes.json"
UV_3DMD = DATA / "dense-benchmark" / "uvfacefusion" / "3dmdlab-real-all" / "subjects"
OUT = DATA / "3dmdlab-realdenseface-multiobjective-transfer.json"
OUT_DIR = DATA / "3dmdlab-realdenseface-multiobjective-meshes"


def main() -> None:
    targets = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))
    train = targets["datasets"]["train"]["rows"]
    sweep = json.loads(SWEEP.read_text(encoding="utf-8"))
    selected = sweep["selected"]["jointMeasurementsWithinGeometryTolerance"]
    fs_data = json.loads(FS_PATH.read_text(encoding="utf-8"))

    fs_template, faces = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    face_ids, bary, mapping_dist = project_template(fs_template, uv_template, uv_faces)
    train_x = np.asarray([r["positionsCm"] for r in train], dtype=np.float64)
    train_y = np.asarray([corrected_target(r).reshape(-1) for r in train], dtype=np.float64)
    dense_train = np.asarray([
        dense_shape(int(row["subject"]), UV_ROOT, face_ids, bary,
                    np.asarray(row["positionsCm"]).reshape(468, 3), uv_faces)
        for row in train
    ])
    nose_weights = np.ones(468, dtype=np.float64)
    nose_weights[np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327], dtype=np.int64)] = selected["noseVertexWeight"]
    model = fit_model(train_x, train_y, dense_train, selected["mode"], selected["ridge"],
                      rank=int(selected["rank"]), vertex_weights=nose_weights)

    OUT_DIR.mkdir(exist_ok=True)
    rows = []
    for row in fs_data["rows"]:
        subject = int(row["subject"])
        source = np.asarray(row["geometry"]["positionsCm"], dtype=np.float64).reshape(468, 3)
        dense = dense_shape(subject, UV_3DMD, face_ids, bary, source, uv_faces)
        pred = predict(model, source.reshape(1, -1), dense[None]).reshape(468, 3)
        relative_mesh = OUT_DIR / f"subject-{subject:02d}.ply"
        write_ply(relative_mesh, pred, faces)
        rows.append({"subject": subject, "positionsCm": pred.reshape(-1).tolist(),
                     "ratio": ratio(pred), "measurements": measurements(pred),
                     "meshPly": str(relative_mesh.relative_to(DATA)),
                     "inputSha256": row["inputSha256"]})

    result = {
        "dataset": "iBUG 3dMDLab independent external scan pilot",
        "trainingDataset": "RealDenseFace-Ava256 official train split only",
        "trainingSubjects": len(train), "externalSubjects": len(rows),
        "configuration": selected,
        "selection": sweep["selection"],
        "adaptedOn3dMDLab": False,
        "inputManifestSha256": fs_data["detectorInputManifestSha256"],
        "viewCondition": "External method inputs are two photos per subject; training cues are generated from five-view Face Studio fusion. No 3dMDLab scan data was used for fitting or selection.",
        "mappingDistanceCanonicalUnits": {"mean": float(mapping_dist.mean()),
                                           "p95": float(np.quantile(mapping_dist, .95))},
        "rows": rows,
    }
    OUT.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selected": selected, "externalSubjects": len(rows),
                      "meshes": [r["meshPly"] for r in rows]}, indent=2))


if __name__ == "__main__":
    main()
