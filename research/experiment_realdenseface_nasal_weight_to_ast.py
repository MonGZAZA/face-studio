"""Select a geometry-weighted nasal corrector on RealDenseFace folds, then transfer to AST."""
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
OUT = DATA / "dense-benchmark" / "nasal-weighted-corrector-ast-transfer.json"
MESH_DIR = DATA / "dense-benchmark" / "nasal-weighted-corrector-ast-meshes"
NOSE_IDS = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327])


def make_vertex_weights(template: np.ndarray, multiplier: float, sigma_cm: float) -> np.ndarray:
    anchors = template[NOSE_IDS]
    distance = np.linalg.norm(template[:, None, :] - anchors[None, :, :], axis=2).min(axis=1)
    local = np.exp(-.5 * (distance / sigma_cm) ** 2)
    return 1 + (multiplier - 1) * local


def objective(row_scores: list[tuple[dict, dict]]) -> float:
    base, cand = zip(*row_scores, strict=True)
    keys = ("nose12MeanErrorMm", "widthIwdRatioApePercent", "noseLengthMaeMm", "noseHeightMaeMm")
    return float(np.mean([np.mean(np.log((np.asarray([c[k] for c in cand]) + .1) /
                                  (np.asarray([b[k] for b in base]) + .1))) for k in keys]))


def main() -> None:
    data = json.loads((DATA / "realdenseface-two-view-shape-targets.json").read_text())
    train = data["datasets"]["train"]["rows"]
    ids = np.asarray([int(r["subject"]) for r in train])
    fs_template, fs_faces = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    face_ids, bary, mapping_dist = project_template(fs_template, uv_template, uv_faces)
    train_uv = DATA / "dense-benchmark/uvfacefusion/realdenseface-two-view-train-all/subjects"
    x = np.asarray([
        dense_shape(int(r["subject"]), train_uv, face_ids, bary,
                    np.asarray(r["positionsCm"], dtype=np.float64).reshape(468, 3), uv_faces)
        for r in train
    ])
    y = np.asarray([corrected_target(r).reshape(-1) for r in train], dtype=np.float64)
    candidates = [{"multiplier": m, "sigmaCm": s}
                  for m in (1., 2., 4., 8.) for s in (.15, .25, .35, .50)]
    fold_scores: dict[tuple[float, float], list[tuple[dict, dict]]] = { (c["multiplier"], c["sigmaCm"]): [] for c in candidates }
    fold_models: dict[tuple[int, float, float], dict] = {}
    for fold in range(5):
        fit_idx, hold_idx = np.flatnonzero(ids % 5 != fold), np.flatnonzero(ids % 5 == fold)
        if not len(hold_idx):
            continue
        for candidate in candidates:
            key = (candidate["multiplier"], candidate["sigmaCm"])
            weights = make_vertex_weights(fs_template, *key)
            model = fit_model(x[fit_idx].reshape(len(fit_idx), -1), y[fit_idx], x[fit_idx],
                              "coordinates", 10., rank=75, vertex_weights=weights)
            predictions = predict(model, x[hold_idx].reshape(len(hold_idx), -1), x[hold_idx])
            for local, index in enumerate(hold_idx):
                base_score = score(x[index], y[index].reshape(468, 3))
                candidate_score = score(predictions[local].reshape(468, 3), y[index].reshape(468, 3))
                fold_scores[key].append((base_score, candidate_score))

    baseline_scores = [pair[0] for pair in next(iter(fold_scores.values()))]
    base_mean = {k: float(np.mean([r[k] for r in baseline_scores])) for k in baseline_scores[0]}
    candidate_summary = []
    eligible = []
    for candidate in candidates:
        key = (candidate["multiplier"], candidate["sigmaCm"])
        pairs = fold_scores[key]
        scores = [pair[1] for pair in pairs]
        summary = {k: float(np.mean([r[k] for r in scores])) for k in scores[0]}
        summary.update(candidate)
        summary["objective"] = objective(pairs)
        summary["wholeGeometryWithinGate"] = summary["whole468MeanErrorMm"] <= base_mean["whole468MeanErrorMm"] + .10
        summary["nosePointsWithinGate"] = summary["nose12MeanErrorMm"] <= base_mean["nose12MeanErrorMm"] + .10
        candidate_summary.append(summary)
        if summary["wholeGeometryWithinGate"] and summary["nosePointsWithinGate"]:
            eligible.append(summary)
    if not eligible:
        raise RuntimeError("No nasal-weight setting met the fixed geometry gates; report the negative result")
    selected = min(eligible, key=lambda row: (row["objective"], row["whole468MeanErrorMm"], row["nose12MeanErrorMm"]))
    weights = make_vertex_weights(fs_template, selected["multiplier"], selected["sigmaCm"])
    model = fit_model(x.reshape(len(x), -1), y, x, "coordinates", 10., rank=75, vertex_weights=weights)

    replay = json.loads((DATA / "ast-face-five-photo-ratio-replay.json").read_text())
    fusion = json.loads((DATA / "five-view-mesh-predictions.json").read_text())
    fusion_rows = {int(r["subject"]): r for r in fusion["rows"]}
    previous = json.loads((DATA / "dense-benchmark/two-view-nasal-patch-ast-transfer.json").read_text())
    prev_rows = {int(r["subject"]): r for r in previous["rows"]}
    manifest = json.loads((DATA / "dense-benchmark/uvfacefusion/all/inputs.json").read_text())
    hashes = {(int(s), int(v)): h for s, v, h in manifest["input_images"]}
    uv_root = DATA / "dense-benchmark/uvfacefusion/all/subjects"
    truth_all = np.fromfile(DATA / "ast-face/registered.f32", "<f4").reshape(-1, 468, 3)
    rows = []
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    for replay_row in replay["rows"]:
        sid = int(replay_row["subject"])
        if sid not in fusion_rows or sid not in prev_rows:
            continue
        if any(hashes.get((sid, view)) != digest for view, digest in enumerate(replay_row["sha256"])):
            raise ValueError(f"AST/{sid}: replay images do not match UVFaceFusion inputs")
        raw = np.asarray(fusion_rows[sid]["currentFiveViewFusion"], dtype=np.float64).reshape(468, 3)
        _, actual_faces = read_ply(uv_root / str(sid) / "result.ply")
        if not np.array_equal(actual_faces, uv_faces):
            raise ValueError(f"AST/{sid}: UVFaceFusion topology mismatch")
        base = dense_shape(sid, uv_root, face_ids, bary, raw, uv_faces)
        prediction = predict(model, base.reshape(1, -1), base.reshape(1, 468, 3))[0].reshape(468, 3)
        truth = np.asarray(truth_all[sid], dtype=np.float64)
        mesh_path = MESH_DIR / f"subject-{sid:03d}.ply"
        write_ply(mesh_path, prediction, fs_faces)
        cand_score = score(prediction, truth)
        rows.append({"subject": sid, "inputSha256": replay_row["sha256"],
                     "candidateMesh": str(mesh_path.relative_to(DATA)),
                     "meshDerivedMeasurementsCm": measurements(prediction.reshape(-1)),
                     "meshDerivedRatios": {"noseWidthOverInnerCanthal": cand_score["widthIwdRatio"],
                                           "noseLengthOverInnerCanthal": cand_score["noseLengthIwdRatio"],
                                           "nasalHeightOverInnerCanthal": cand_score["noseHeightIwdRatio"]},
                     "FaceStudio": prev_rows[sid]["FaceStudio"], "UVFaceFusion": prev_rows[sid]["UVFaceFusion"],
                     "NasalWeightedCorrector": cand_score})
    result = {"dataset": "AST-Face registered neutral meshes; controlled renders", "subjects": len(rows),
              "trainDataset": "RealDenseFace-Ava256 two-view train split", "trainSubjects": len(train),
              "selectionProtocol": "Five-fold subject-held-out RealDenseFace train CV; select Gaussian nasal vertex weights by equal-weight log relative error across 12-point nose, width/IWD, nose length and nasal height, subject to +0.10 mm gates on whole-face and 12-point nose errors; AST labels excluded from all selection.",
              "fixedTrainingCVBaseline": base_mean, "selected": selected, "candidateScores": candidate_summary,
              "mappingProjectionP95CanonicalUnits": float(np.quantile(mapping_dist, .95)),
              "limitations": ["AST inputs are controlled renders from reference geometry, not ordinary photos.",
                              "The correction training uses two-view RealDenseFace and is transferred to five-view AST renders.",
                              "Registered AST correspondence and seven-point rigid score alignment carry upstream label uncertainty."],
              "summary": {name: summarize(rows, name) for name in ("FaceStudio", "UVFaceFusion", "NasalWeightedCorrector")},
              "paired": {baseline: {metric: paired_delta(rows, "NasalWeightedCorrector", baseline, metric, seed)
                                     for seed, metric in enumerate(("whole468MeanErrorMm", "nose12MeanErrorMm",
                                                                    "widthIwdRatioApePercent", "noseLengthMaeMm",
                                                                    "noseHeightMaeMm"), start=890)}
                         for baseline in ("FaceStudio", "UVFaceFusion")}, "rows": rows}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "subjects": len(rows), "selected": selected,
                     "summary": result["summary"], "paired": result["paired"]}, indent=2))


if __name__ == "__main__":
    main()
