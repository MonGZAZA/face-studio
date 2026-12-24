"""Compose frozen local-shape and scan-calibrated nose-length corrections."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from evaluate_five_view_realdenseface_corrector_on_ast import paired_delta, score, summarize
from experiment_local_nasal_dense_corrector_ast import local_weights, mesh_quality
from score_realdenseface_anchor_corrected_shape import corrected_target
from score_realdenseface_dense_surface_shape_cues import canonical_fs, dense_shape, fit_model, predict
from experiment_scan_calibrated_nose_length_ast import apply_tip_edit
from score_realdenseface_dense_uv_correction import measurements, write_ply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
LOCAL_JSON = DATA / "dense-benchmark/local-nasal-dense-corrector-ast-transfer.json"
LENGTH_JSON = DATA / "dense-benchmark/scan-calibrated-nose-length-ast-transfer.json"
OUT = DATA / "dense-benchmark/composed-nasal-measurement-correction-ast-transfer.json"
MESH_DIR = DATA / "dense-benchmark/composed-nasal-measurement-correction-ast-meshes"


def read_ascii(path: Path) -> np.ndarray:
    lines = path.read_text(encoding="ascii").splitlines()
    n = int(next(line.split()[2] for line in lines if line.startswith("element vertex ")))
    end = lines.index("end_header")
    return np.asarray([[float(v) for v in line.split()[:3]] for line in lines[end + 1:end + 1 + n]], dtype=np.float64)


def main() -> None:
    local = json.loads(LOCAL_JSON.read_text(encoding="utf-8"))
    length = json.loads(LENGTH_JSON.read_text(encoding="utf-8"))
    local_rows = {int(row["subject"]): row for row in local["rows"]}
    length_rows = {int(row["subject"]): row for row in length["rows"]}
    truth_all = np.fromfile(DATA / "ast-face/registered.f32", "<f4").reshape(-1, 468, 3).astype(np.float64)
    alpha = float(length["selection"]["selected"]["alpha"])
    sigma = float(length["selection"]["selected"]["sigmaIwd"])
    _, fs_faces = canonical_fs()
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for sid in sorted(set(local_rows) & set(length_rows)):
        local_row, length_row = local_rows[sid], length_rows[sid]
        local_mesh = read_ascii(DATA / local_row["candidateMesh"])
        target_length = float(length_row["predictedTargetNoseLengthCm"])
        combined = apply_tip_edit(local_mesh, target_length, alpha, sigma)
        truth = truth_all[sid]
        combined_score = score(combined, truth)
        path = MESH_DIR / f"subject-{sid:03d}.ply"
        write_ply(path, combined, fs_faces)
        rows.append({"subject": sid, "inputSha256": local_row["inputSha256"], "predictedTargetNoseLengthCm": target_length,
                     "scores": {**local_row["scores"], "ComposedNasalCorrection": combined_score},
                     "meshDerivedMeasurementsCm": measurements(combined.reshape(-1)),
                     "meshQualityVsLocalNasalCorrector": mesh_quality(local_mesh, combined, fs_faces),
                     "candidateMesh": str(path.relative_to(DATA))})
    # Reconstruct the frozen composition on the disjoint registered-scan
    # validation identities. The cohort has prior project use, so this is an
    # exploratory sanity check and not a pristine final evaluation.
    target_data = json.loads((DATA / "realdenseface-shape-correction-targets.json").read_text(encoding="utf-8"))
    train = target_data["datasets"]["train"]["rows"]
    validation = target_data["datasets"]["validation"]["rows"]
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    fs_template, fs_faces = canonical_fs()
    face_ids, bary, _ = project_template(fs_template, uv_template, uv_faces)
    train_x = np.asarray([row["positionsCm"] for row in train], dtype=np.float64)
    train_y = np.asarray([corrected_target(row).reshape(-1) for row in train], dtype=np.float64)
    train_uv_root = DATA / "dense-benchmark/uvfacefusion/realdenseface-av256-train-all/subjects"
    train_uv = np.asarray([dense_shape(int(row["subject"]), train_uv_root, face_ids, bary,
                                       np.asarray(row["positionsCm"]).reshape(468, 3), uv_faces) for row in train])
    local_base = local["baseCorrector"]
    corrector = fit_model(train_x, train_y, train_uv, local_base["mode"], local_base["ridge"], rank=50)
    local_alpha = float(local["selectedBlend"]["alpha"])
    local_sigma = float(local["selectedBlend"]["sigmaIwd"])
    validation_uv_root = DATA / "dense-benchmark/uvfacefusion/realdenseface-av256-validation-all/subjects"
    length_slope = float(length["calibration"]["finalSlope"])
    length_intercept = float(length["calibration"]["finalInterceptCm"])
    val_rows = []
    for source in validation:
        sid = int(source["subject"])
        if not (validation_uv_root / str(sid) / "result.ply").is_file():
            continue
        fs = np.asarray(source["positionsCm"], dtype=np.float64).reshape(468, 3)
        truth = corrected_target(source).reshape(468, 3)
        uv = dense_shape(sid, validation_uv_root, face_ids, bary, fs, uv_faces)
        proposal = predict(corrector, fs.reshape(1, -1), uv.reshape(1, 468, 3))[0].reshape(468, 3)
        local_mesh = uv + (local_alpha * local_weights(uv, local_sigma))[:, None] * (proposal - uv)
        target_length = length_slope * float(np.linalg.norm(uv[4] - uv[168])) + length_intercept
        composed_mesh = apply_tip_edit(local_mesh, target_length, alpha, sigma)
        val_rows.append({"subject": sid, "viewHashes": source.get("viewHashes", []), "scores": {
            "FaceStudio": score(fs, truth), "UVFaceFusion": score(uv, truth),
            "LocalNasalDenseCorrector": score(local_mesh, truth),
            "ComposedNasalCorrection": score(composed_mesh, truth)}})
    val_names = ("FaceStudio", "UVFaceFusion", "LocalNasalDenseCorrector", "ComposedNasalCorrection")
    names = ("FaceStudio", "UVFaceFusion", "GlobalFiveViewCorrector", "LocalNasalDenseCorrector", "ComposedNasalCorrection")
    metrics = ("whole468MeanErrorMm", "nose12MeanErrorMm", "widthIwdRatioApePercent", "noseLengthMaeMm", "noseHeightMaeMm")
    result = {"dataset": "AST-Face registered neutral meshes; controlled five-view renders",
              "subjects": len(rows),
              "composition": "Apply the frozen RealDenseFace-trained local nasal dense corrector, then apply the independently selected scan-calibrated tip-local nose-length correction. No composition parameters were selected on AST.",
              "inputManifestSha256": hashlib.sha256((DATA / "dense-benchmark/uvfacefusion/all/inputs.json").read_bytes()).hexdigest(),
              "ASTRowViewHashes": "Per-row exact five-view SHA-256 values are recorded in each row's inputSha256 field.",
              "components": {"localNasalBlend": local["selectedBlend"], "tipLengthCalibration": length["calibration"],
                             "tipGate": {"alpha": alpha, "sigmaIwd": sigma}},
              "summary": {name: summarize([{name: row["scores"][name]} for row in rows], name) for name in names},
              "meshQualitySummaryVsLocal": {
                  "subjects": len(rows),
                  "degenerateTrianglesTotal": int(sum(row["meshQualityVsLocalNasalCorrector"]["degenerateTriangles"] for row in rows)),
                  "orientationReversalsTotal": int(sum(row["meshQualityVsLocalNasalCorrector"]["orientationReversalsVsReference"] for row in rows)),
                  "extremeAreaRatioTrianglesOutside005To20Total": int(sum(row["meshQualityVsLocalNasalCorrector"]["extremeAreaRatioTrianglesOutside005To20"] for row in rows)),
                  "reference": "Composed mesh versus local nasal mesh using same 468-point topology; not a self-intersection test."},
              "realdensefaceValidationExploratory": {
                  "subjects": len(val_rows),
                  "note": "RealDenseFace validation subjects were excluded from component fitting and selection but have extensive prior project use; exploratory sanity check only.",
                  "summary": {name: summarize([{name: row["scores"][name]} for row in val_rows], name) for name in val_names},
                  "paired": {baseline: {metric: paired_delta(
                      [{"ComposedNasalCorrection": row["scores"]["ComposedNasalCorrection"], baseline: row["scores"][baseline]} for row in val_rows],
                      "ComposedNasalCorrection", baseline, metric, 20250 + i)
                      for i, metric in enumerate(metrics)} for baseline in val_names[:-1]},
                  "rows": val_rows},
              "paired": {baseline: {metric: paired_delta(
                  [{"ComposedNasalCorrection": row["scores"]["ComposedNasalCorrection"], baseline: row["scores"][baseline]} for row in rows],
                  "ComposedNasalCorrection", baseline, metric, 20100 + i)
                  for i, metric in enumerate(metrics)} for baseline in names[:-1]},
              "limitations": ["AST is a controlled rendered domain and was used earlier in project research.",
                              "The component selection and RealDenseFace validation cohort have prior project use.",
                              "The two independently selected model stages may interact; only this frozen composition was evaluated.",
                              "A fresh natural-photo/registered-scan test cohort is still needed for a final generalization claim."],
              "rows": rows}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "subjects": len(rows),
                      "summary": {name: result["summary"][name] for name in names},
                      "pairedVsUV": result["paired"]["UVFaceFusion"],
                      "pairedVsLocal": result["paired"]["LocalNasalDenseCorrector"]}, indent=2))


if __name__ == "__main__":
    main()
