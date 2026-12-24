"""Frozen RealDenseFace-trained mesh correction transfer to controlled AST-Face.

The correction is trained and selected only on RealDenseFace-Ava256 training
subjects. AST-Face is used only for external scoring in this script. Its five
views are controlled renders from registered meshes, so this is not an
ordinary-photo generalization result.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from score_realdenseface_anchor_corrected_shape import corrected_target, ratio
from score_realdenseface_dense_surface_shape_cues import canonical_fs, dense_shape, fit_model, predict
from score_realdenseface_dense_uv_correction import measurements, write_ply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = DATA / "dense-benchmark" / "realdenseface-corrector-ast-transfer.json"
MESH_DIR = DATA / "dense-benchmark" / "realdenseface-corrector-ast-meshes"
ALIGN = np.asarray([33, 133, 263, 362, 2, 61, 291])
NOSE = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327])


def rigid_align_seven(prediction: np.ndarray, truth: np.ndarray) -> np.ndarray:
    a, b = prediction[ALIGN], truth[ALIGN]
    ac, bc = a.mean(axis=0), b.mean(axis=0)
    u, _, vt = np.linalg.svd((a - ac).T @ (b - bc))
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return (prediction - ac) @ r + bc


def score(prediction: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    aligned = rigid_align_seven(prediction, truth)
    err = np.linalg.norm(aligned - truth, axis=1)
    pm, tm = measurements(aligned.reshape(-1)), measurements(truth.reshape(-1))
    p_ratio, t_ratio = ratio(aligned), ratio(truth)
    return {
        "whole468MeanErrorMm": float(err.mean() * 10),
        "nose12MeanErrorMm": float(err[NOSE].mean() * 10),
        "widthIwdRatio": float(p_ratio),
        "widthIwdRatioApePercent": float(abs(p_ratio / t_ratio - 1) * 100),
        "noseLengthMm": float(pm["noseLengthCm"] * 10),
        "noseLengthMaeMm": float(abs(pm["noseLengthCm"] - tm["noseLengthCm"]) * 10),
        "noseLengthIwdRatio": float(pm["noseLengthCm"] / max(pm["innerCanthalDistanceCm"], 1e-10)),
        "noseHeightMm": float(pm["nasalHeightCm"] * 10),
        "noseHeightMaeMm": float(abs(pm["nasalHeightCm"] - tm["nasalHeightCm"]) * 10),
        "noseHeightIwdRatio": float(pm["nasalHeightCm"] / max(pm["innerCanthalDistanceCm"], 1e-10)),
    }


def summarize(rows: list[dict], name: str) -> dict:
    keys = [k for k, v in rows[0][name].items() if isinstance(v, (int, float))]
    return {key: float(np.mean([r[name][key] for r in rows])) for key in keys}


def paired_delta(rows: list[dict], method: str, baseline: str, key: str, seed: int) -> dict:
    delta = np.asarray([r[method][key] - r[baseline][key] for r in rows], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(delta, size=(30_000, len(delta)), replace=True).mean(axis=1)
    return {"meanCandidateMinusBaseline": float(delta.mean()),
            "bootstrap95CI": [float(x) for x in np.quantile(draws, [.025, .975])],
            "subjectsImproved": int((delta < 0).sum()), "subjectsWorse": int((delta > 0).sum()),
            "subjectsTied": int((delta == 0).sum())}


def main() -> None:
    target_data = json.loads((DATA / "realdenseface-two-view-shape-targets.json").read_text())
    train = target_data["datasets"]["train"]["rows"]
    selected = json.loads((DATA / "realdenseface-two-view-dense-shape-correction-predictions.json").read_text())["selected"]

    fs_template, fs_faces = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    face_ids, bary, mapping_dist = project_template(fs_template, uv_template, uv_faces)
    train_uv = DATA / "dense-benchmark/uvfacefusion/realdenseface-two-view-train-all/subjects"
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
    baseline_rows = {int(r["subject"]): r for r in fusion["rows"]}
    input_manifest = json.loads((DATA / "dense-benchmark/uvfacefusion/all/inputs.json").read_text())
    expected_hashes = {(int(s), int(v)): h for s, v, h in input_manifest["input_images"]}
    uv_root = DATA / "dense-benchmark/uvfacefusion/all/subjects"
    truth_all = np.fromfile(DATA / "ast-face/registered.f32", dtype="<f4").reshape(-1, 468, 3)

    rows = []
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    for ast_row in replay["rows"]:
        sid = int(ast_row["subject"])
        if sid not in baseline_rows:
            continue
        if any(expected_hashes.get((sid, view)) != digest
               for view, digest in enumerate(ast_row["sha256"])):
            raise ValueError(f"AST/{sid}: UVFaceFusion image hashes differ from exact Face Studio replay")
        raw = np.asarray(baseline_rows[sid]["currentFiveViewFusion"], dtype=np.float64).reshape(468, 3)
        uv_vertices, uv_faces_actual = read_ply(uv_root / str(sid) / "result.ply")
        if not np.array_equal(uv_faces_actual, uv_faces):
            raise ValueError(f"AST/{sid}: UVFaceFusion topology differs from canonical projection asset")
        dense = dense_shape(sid, uv_root, face_ids, bary, raw, uv_faces)
        candidate = predict(model, raw.reshape(1, -1), dense.reshape(1, 468, 3))[0].reshape(468, 3)
        truth = np.asarray(truth_all[sid], dtype=np.float64)
        raw_score = score(raw, truth)
        dense_score = score(dense, truth)
        candidate_score = score(candidate, truth)
        mesh_path = MESH_DIR / f"subject-{sid:03d}.ply"
        write_ply(mesh_path, candidate, fs_faces)
        rows.append({"subject": sid, "inputSha256": ast_row["sha256"],
                     "candidateMesh": str(mesh_path.relative_to(DATA)),
                     "meshDerivedMeasurementsCm": measurements(candidate.reshape(-1)),
                     "meshDerivedRatios": {
                         "noseWidthOverInnerCanthal": candidate_score["widthIwdRatio"],
                         "noseLengthOverInnerCanthal": candidate_score["noseLengthIwdRatio"],
                         "nasalHeightOverInnerCanthal": candidate_score["noseHeightIwdRatio"],
                     }, "FaceStudio": raw_score, "UVFaceFusion": dense_score,
                     "RealDenseFaceCorrector": candidate_score})

    if len(rows) < 90:
        raise ValueError(f"Expected at least 90 exact five-view subjects, found {len(rows)}")
    result = {
        "dataset": "AST-Face registered neutral meshes; controlled renders",
        "subjects": len(rows), "trainDataset": "RealDenseFace-Ava256 two-view train split",
        "trainSubjects": len(train), "selectedFrozenModel": selected,
        "protocol": "Exact five-view Face Studio fusion and UVFaceFusion inputs; UV dense mesh barycentrically mapped to Face Studio topology and aligned on seven stable non-nasal landmarks; frozen rank-50 RealDenseFace corrector; AST scans used only for final scoring; registered 468-point correspondence; seven-point rigid alignment for scoring.",
        "limitations": ["AST inputs are controlled renders generated from the reference facial geometry, not ordinary photos.",
                        "Seven-landmark rigid alignment uses ground-truth landmarks for scoring, as specified by this correspondence benchmark.",
                        "The existing AST registration is an upstream source of label uncertainty; this score measures agreement to those registered labels."],
        "mappingProjectionP95CanonicalUnits": float(np.quantile(mapping_dist, .95)),
        "summary": {name: summarize(rows, name) for name in ("FaceStudio", "UVFaceFusion", "RealDenseFaceCorrector")},
        "paired": {baseline: {metric: paired_delta(rows, "RealDenseFaceCorrector", baseline, metric, seed)
                               for seed, metric in enumerate(("whole468MeanErrorMm", "nose12MeanErrorMm",
                                                              "widthIwdRatioApePercent", "noseLengthMaeMm",
                                                              "noseHeightMaeMm"), start=470)}
                   for baseline in ("FaceStudio", "UVFaceFusion")},
        "rows": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "subjects": len(rows), "selectedFrozenModel": selected,
                     "summary": result["summary"], "paired": result["paired"]}, indent=2))


if __name__ == "__main__":
    main()
