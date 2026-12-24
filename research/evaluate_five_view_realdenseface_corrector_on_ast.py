"""Transfer the fold-selected five-view RealDenseFace corrector to AST-Face."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from evaluate_realdenseface_corrector_on_ast import paired_delta, score, summarize
from score_realdenseface_anchor_corrected_shape import corrected_target
from score_realdenseface_dense_surface_shape_cues import canonical_fs, dense_shape, fit_model, predict
from score_realdenseface_dense_uv_correction import measurements, write_ply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = DATA / "dense-benchmark" / "five-view-realdenseface-corrector-ast-transfer.json"
MESH_DIR = DATA / "dense-benchmark" / "five-view-realdenseface-corrector-ast-meshes"


def main() -> None:
    train_data = json.loads((DATA / "realdenseface-shape-correction-targets.json").read_text())
    train = train_data["datasets"]["train"]["rows"]
    frozen = json.loads((DATA / "realdenseface-anchor-corrected-dense-shape-cues-predictions.json").read_text())
    selected = frozen["selected"]
    if int(frozen["trainingSubjects"]) != len(train):
        raise ValueError("Frozen model record and RealDenseFace training target count differ")

    fs_template, fs_faces = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    face_ids, bary, mapping_distance = project_template(fs_template, uv_template, uv_faces)
    train_uv = DATA / "dense-benchmark/uvfacefusion/realdenseface-av256-train-all/subjects"
    x_train = np.asarray([r["positionsCm"] for r in train], dtype=np.float64)
    y_train = np.asarray([corrected_target(r).reshape(-1) for r in train], dtype=np.float64)
    dense_train = np.asarray([
        dense_shape(int(r["subject"]), train_uv, face_ids, bary,
                    np.asarray(r["positionsCm"], dtype=np.float64).reshape(468, 3), uv_faces)
        for r in train
    ])
    model = fit_model(x_train, y_train, dense_train, selected["mode"], selected["ridge"], rank=50)

    replay = json.loads((DATA / "ast-face-five-photo-ratio-replay.json").read_text())
    fusion = json.loads((DATA / "five-view-mesh-predictions.json").read_text())
    fs_rows = {int(r["subject"]): r for r in fusion["rows"]}
    manifest = json.loads((DATA / "dense-benchmark/uvfacefusion/all/inputs.json").read_text())
    hashes = {(int(s), int(v)): h for s, v, h in manifest["input_images"]}
    uv_all = DATA / "dense-benchmark/uvfacefusion/all/subjects"
    truth_all = np.fromfile(DATA / "ast-face/registered.f32", "<f4").reshape(-1, 468, 3)
    rows = []
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    for item in replay["rows"]:
        sid = int(item["subject"])
        if sid not in fs_rows:
            continue
        if any(hashes.get((sid, view)) != digest for view, digest in enumerate(item["sha256"])):
            raise ValueError(f"AST/{sid}: exact view hashes differ")
        raw = np.asarray(fs_rows[sid]["currentFiveViewFusion"], dtype=np.float64).reshape(468, 3)
        _, actual_faces = read_ply(uv_all / str(sid) / "result.ply")
        if not np.array_equal(actual_faces, uv_faces):
            raise ValueError(f"AST/{sid}: UVFaceFusion topology mismatch")
        dense = dense_shape(sid, uv_all, face_ids, bary, raw, uv_faces)
        candidate = predict(model, raw.reshape(1, -1), dense.reshape(1, 468, 3))[0].reshape(468, 3)
        truth = np.asarray(truth_all[sid], dtype=np.float64)
        mesh_path = MESH_DIR / f"subject-{sid:03d}.ply"
        write_ply(mesh_path, candidate, fs_faces)
        result_score = score(candidate, truth)
        rows.append({"subject": sid, "inputSha256": item["sha256"],
                     "candidateMesh": str(mesh_path.relative_to(DATA)),
                     "meshDerivedMeasurementsCm": measurements(candidate.reshape(-1)),
                     "meshDerivedRatios": {"noseWidthOverInnerCanthal": result_score["widthIwdRatio"],
                                           "noseLengthOverInnerCanthal": result_score["noseLengthIwdRatio"],
                                           "nasalHeightOverInnerCanthal": result_score["noseHeightIwdRatio"]},
                     "FiveViewRealDenseFaceCorrector": result_score})
    # Populate matched baselines using the already scored exact subjects.
    previous = json.loads((DATA / "dense-benchmark/two-view-nasal-patch-ast-transfer.json").read_text())
    previous_rows = {int(r["subject"]): r for r in previous["rows"]}
    for row in rows:
        sid = int(row["subject"])
        row["FaceStudio"] = previous_rows[sid]["FaceStudio"]
        row["UVFaceFusion"] = previous_rows[sid]["UVFaceFusion"]

    result = {
        "dataset": "AST-Face registered neutral meshes; controlled renders", "subjects": len(rows),
        "trainDataset": "RealDenseFace-Ava256 five-view training split", "trainSubjects": len(train),
        "frozenModel": selected,
        "selectionProtocol": "The five-view model mode and ridge were selected by five-fold subject-held-out RealDenseFace train CV using whole-vertex target error. The published 11-subject validation split and AST-Face labels were excluded from model selection. Same five-view input condition at transfer.",
        "mappingProjectionP95CanonicalUnits": float(np.quantile(mapping_distance, .95)),
        "limitations": ["AST inputs are controlled renders from registered reference meshes, not ordinary photos.",
                        "AST-Face is independent of RealDenseFace training identities, but this remains one synthetic-render domain.",
                        "Registered AST correspondences and seven-landmark rigid scoring retain upstream annotation uncertainty."],
        "summary": {name: summarize(rows, name) for name in ("FaceStudio", "UVFaceFusion", "FiveViewRealDenseFaceCorrector")},
        "paired": {baseline: {metric: paired_delta(rows, "FiveViewRealDenseFaceCorrector", baseline, metric, seed)
                              for seed, metric in enumerate(("whole468MeanErrorMm", "nose12MeanErrorMm",
                                                             "widthIwdRatioApePercent", "noseLengthMaeMm",
                                                             "noseHeightMaeMm"), start=1330)}
                    for baseline in ("FaceStudio", "UVFaceFusion")},
        "rows": rows,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "subjects": len(rows), "frozenModel": selected,
                     "summary": result["summary"], "paired": result["paired"]}, indent=2))


if __name__ == "__main__":
    main()
