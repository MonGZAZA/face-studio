"""Transfer the frozen RealDenseFace nasal-patch corrector to AST-Face."""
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
OUT = DATA / "dense-benchmark" / "two-view-nasal-patch-ast-transfer.json"
MESH_DIR = DATA / "dense-benchmark" / "two-view-nasal-patch-ast-meshes"


def local_patch(base: np.ndarray, prediction: np.ndarray, sigma_iod: float, beta: float) -> np.ndarray:
    base = np.asarray(base, dtype=np.float64).reshape(468, 3)
    prediction = np.asarray(prediction, dtype=np.float64).reshape(468, 3)
    eye = max(float(np.linalg.norm(base[133] - base[362])), 1e-8)
    anchors = base[np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327])]
    distance = np.linalg.norm(base[:, None, :] - anchors[None, :, :], axis=2).min(axis=1)
    weight = np.exp(-.5 * (distance / max(sigma_iod * eye, 1e-8)) ** 2)
    return base + beta * weight[:, None] * (prediction - base)


def main() -> None:
    target_data = json.loads((DATA / "realdenseface-two-view-shape-targets.json").read_text())
    train = target_data["datasets"]["train"]["rows"]
    frozen = json.loads((DATA / "two-view-uvfacefusion-local-nasal-patch-3dmdlab-results.json").read_text())
    model_cfg, patch_cfg = frozen["selectedModel"], frozen["selectedLocalNasalPatch"]

    fs_template, fs_faces = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    face_ids, bary, mapping_dist = project_template(fs_template, uv_template, uv_faces)
    train_uv = DATA / "dense-benchmark/uvfacefusion/realdenseface-two-view-train-all/subjects"
    train_base = np.asarray([
        dense_shape(int(r["subject"]), train_uv, face_ids, bary,
                    np.asarray(r["positionsCm"], dtype=np.float64).reshape(468, 3), uv_faces)
        for r in train
    ])
    train_truth = np.asarray([corrected_target(r).reshape(-1) for r in train], dtype=np.float64)
    model = fit_model(train_base.reshape(len(train), -1), train_truth, train_base,
                      "coordinates", float(model_cfg["ridge"]), rank=int(model_cfg["rank"]))

    replay = json.loads((DATA / "ast-face-five-photo-ratio-replay.json").read_text())
    fusion = json.loads((DATA / "five-view-mesh-predictions.json").read_text())
    fusion_rows = {int(r["subject"]): r for r in fusion["rows"]}
    baseline = json.loads((DATA / "dense-benchmark/realdenseface-corrector-ast-transfer.json").read_text())
    previous_rows = {int(r["subject"]): r for r in baseline["rows"]}
    input_manifest = json.loads((DATA / "dense-benchmark/uvfacefusion/all/inputs.json").read_text())
    expected_hashes = {(int(s), int(v)): h for s, v, h in input_manifest["input_images"]}
    uv_root = DATA / "dense-benchmark/uvfacefusion/all/subjects"
    truth_all = np.fromfile(DATA / "ast-face/registered.f32", dtype="<f4").reshape(-1, 468, 3)
    rows = []
    MESH_DIR.mkdir(parents=True, exist_ok=True)

    for ast_row in replay["rows"]:
        sid = int(ast_row["subject"])
        if sid not in fusion_rows or sid not in previous_rows:
            continue
        if any(expected_hashes.get((sid, view)) != digest
               for view, digest in enumerate(ast_row["sha256"])):
            raise ValueError(f"AST/{sid}: image hashes differ from UVFaceFusion")
        raw = np.asarray(fusion_rows[sid]["currentFiveViewFusion"], dtype=np.float64).reshape(468, 3)
        uv_vertices, actual_faces = read_ply(uv_root / str(sid) / "result.ply")
        if not np.array_equal(actual_faces, uv_faces):
            raise ValueError(f"AST/{sid}: unexpected UVFaceFusion topology")
        base = dense_shape(sid, uv_root, face_ids, bary, raw, uv_faces)
        full_prediction = predict(model, base.reshape(1, -1), base.reshape(1, 468, 3))[0].reshape(468, 3)
        candidate = local_patch(base, full_prediction,
                                float(patch_cfg["sigmaIOD"]), float(patch_cfg["beta"]))
        truth = np.asarray(truth_all[sid], dtype=np.float64)
        patch_score = score(candidate, truth)
        raw_score = previous_rows[sid]["FaceStudio"]
        uv_score = previous_rows[sid]["UVFaceFusion"]
        mesh_path = MESH_DIR / f"subject-{sid:03d}.ply"
        write_ply(mesh_path, candidate, fs_faces)
        rows.append({"subject": sid, "inputSha256": ast_row["sha256"],
                     "candidateMesh": str(mesh_path.relative_to(DATA)),
                     "meshDerivedMeasurementsCm": measurements(candidate.reshape(-1)),
                     "meshDerivedRatios": {
                         "noseWidthOverInnerCanthal": patch_score["widthIwdRatio"],
                         "noseLengthOverInnerCanthal": patch_score["noseLengthIwdRatio"],
                         "nasalHeightOverInnerCanthal": patch_score["noseHeightIwdRatio"],
                     }, "FaceStudio": raw_score, "UVFaceFusion": uv_score,
                     "NasalPatchCorrector": patch_score})
    if len(rows) < 90:
        raise ValueError(f"Expected at least 90 common subjects, found {len(rows)}")
    result = {
        "dataset": "AST-Face registered neutral meshes; controlled renders",
        "subjects": len(rows), "trainDataset": "RealDenseFace-Ava256 two-view train split",
        "trainSubjects": len(train), "frozenModel": model_cfg, "frozenLocalPatch": patch_cfg,
        "protocol": "Corrector and local patch settings selected on RealDenseFace training folds only. AST references not used for fitting or parameter selection. Same 96 image-hash-matched subjects and seven-point rigid scoring alignment as the frozen dense-corrector transfer.",
        "limitations": ["AST inputs are controlled renders generated from the reference facial geometry, not ordinary photos.",
                        "The source correction was trained for two-view captures and transferred here to five-view controlled renders.",
                        "Registered AST labels and seven-landmark evaluation alignment retain upstream annotation uncertainty."],
        "mappingProjectionP95CanonicalUnits": float(np.quantile(mapping_dist, .95)),
        "summary": {name: summarize(rows, name) for name in ("FaceStudio", "UVFaceFusion", "NasalPatchCorrector")},
        "paired": {baseline_name: {metric: paired_delta(rows, "NasalPatchCorrector", baseline_name, metric, seed)
                                    for seed, metric in enumerate(("whole468MeanErrorMm", "nose12MeanErrorMm",
                                                                   "widthIwdRatioApePercent", "noseLengthMaeMm",
                                                                   "noseHeightMaeMm"), start=680)}
                   for baseline_name in ("FaceStudio", "UVFaceFusion")},
        "rows": rows,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "subjects": len(rows),
                     "summary": result["summary"], "paired": result["paired"]}, indent=2))


if __name__ == "__main__":
    main()
