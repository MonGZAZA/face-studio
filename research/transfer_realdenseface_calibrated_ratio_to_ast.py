"""Transfer the frozen RealDenseFace-calibrated ratio hybrid to AST-Face.

AST-Face's five views are controlled renders from registered meshes, not real
phone photographs. No AST scan labels are used to choose this candidate.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
sys.path.insert(0, str(ROOT / "research"))

from calibrate_3dwf_ratio_transfer_on_realdenseface_train import (  # noqa: E402
    ARCHIVE, FACE_TOPOLOGY, MESH_FILE, apply_calibrator, fit_calibrator,
    fit_fold_models, predict_ratio,
)
from dense_ply_io import TriangleMesh, read_ply, write_ply  # noqa: E402
from evaluate_3dwf_input_mesh_only_shape_conditioned_correction import prepare_photo_only  # noqa: E402
from experiment_native_uvfacefusion_ratio_warp_3dmdlab import local_width_warp  # noqa: E402
from experiment_surface_mesh_uv_ratio_hybrid import mesh_quality  # noqa: E402
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks  # noqa: E402
from score_dense_benchmark import measure, reference_anchors, vgg_reference  # noqa: E402
from score_realdenseface_dense_surface_shape_cues import canonical_fs  # noqa: E402
from score_realdenseface_dense_uv_correction import measurements as mesh_measurements  # noqa: E402
from score_3dmdlab_surface import transform_mesh  # noqa: E402

SOURCE_SELECTION = DATA / "3dwf-input-mesh-only-shape-conditioned-correction.json"
CALIBRATED = DATA / "3dwf-ratio-realdenseface-train-calibrated-validation.json"
AST_MESHES = DATA / "five-view-mesh-predictions.json"
AST_GT = DATA / "ast-face" / "registered.f32"
UV_ROOT = DATA / "dense-benchmark" / "uvfacefusion" / "all" / "subjects"
VGGT_ROOT = DATA / "dense-benchmark" / "vggtface" / "all" / "subjects"
TRAIN_UV_ROOT = DATA / "dense-benchmark" / "uvfacefusion" / "realdenseface-av256-train-all" / "subjects"
TRAIN_VGGT_ROOT = DATA / "dense-benchmark" / "vggtface" / "realdenseface-av256-train-all" / "subjects"
OUT = DATA / "dense-benchmark" / "3dwf-realdenseface-ratio-hybrid-ast-transfer.json"
MESH_OUT = DATA / "dense-benchmark" / "3dwf-realdenseface-ratio-hybrid-ast-meshes"
STABLE = np.asarray([33, 133, 362, 263, 61, 291, 152], dtype=np.int64)
NOSE = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327], dtype=np.int64)


def rigid_align_non_nasal(prediction: np.ndarray, truth: np.ndarray) -> np.ndarray:
    source, target = prediction[STABLE], truth[STABLE]
    a, b = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - a).T @ (target - b))
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    return (prediction - a) @ rotation + b


def subject_bootstrap_delta(a: np.ndarray, b: np.ndarray, seed: int) -> dict:
    delta = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    draws = rng.choice(delta, (50_000, len(delta)), replace=True).mean(axis=1)
    return {"candidateMinusBaselineMean": float(delta.mean()),
            "bootstrap95": [float(x) for x in np.quantile(draws, [.025, .975])],
            "subjectsCandidateLower": int((delta < 0).sum()), "subjects": int(len(delta))}


def select_train_calibrator(prediction: np.ndarray, truth: np.ndarray, subjects: np.ndarray) -> tuple[dict, dict]:
    methods = ("identity", "scale", "log_affine")
    oof = {method: np.full(len(subjects), np.nan) for method in methods}
    for fold in range(5):
        fit = subjects % 5 != fold
        held = subjects % 5 == fold
        for method in methods:
            config = fit_calibrator(method, prediction[fit], truth[fit])
            oof[method][held] = apply_calibrator(config, prediction[held])
    score = {method: float(np.mean(np.abs(oof[method] / truth - 1) * 100)) for method in methods}
    selected = min(methods, key=lambda method: (score[method], methods.index(method)))
    return fit_calibrator(selected, prediction, truth), {"method": selected, "oofMapePercent": score}


def main() -> None:
    full = json.loads(MESH_FILE.read_text(encoding="utf-8"))
    fs_train = {int(row["subject"]): np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3)
                for row in full["rows"]}
    clouds, marks = {}, {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for sid in fs_train:
            clouds[sid], marks[sid] = parse_cloud(archive, sid), parse_landmarks(archive, sid)
    examples = prepare_photo_only({sid: {"vertices": vertices} for sid, vertices in fs_train.items()}, clouds, marks)
    selection = json.loads(SOURCE_SELECTION.read_text(encoding="utf-8"))
    models = fit_fold_models(examples, [row["selected"] for row in selection["outerFolds"]], sorted(fs_train))

    calibration_data = json.loads(CALIBRATED.read_text(encoding="utf-8"))
    final_calibrator = calibration_data["selectedCalibrator"]
    blend_alpha = float(calibration_data["selectedBlendAlpha"])
    warp_sigma = float(json.loads((DATA / "3dmdlab-native-uvfacefusion-ratio-warp.json").read_text(encoding="utf-8"))["sigmaEyeWidth"])
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uv_tex = np.load(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    uv_anchors = reference_anchors(uv_template, uv_faces, uv_tex)
    _, _, vgg_anchors = vgg_reference(DATA, uv_anchors)
    train_rows = calibration_data["trainingRows"]
    train_targets = json.loads((DATA / "realdenseface-shape-correction-targets.json").read_text(encoding="utf-8"))["datasets"]["train"]["rows"]
    train_target_by_subject = {int(row["subject"]): row for row in train_targets}
    train_ids = np.asarray([int(row["subject"]) for row in train_rows], dtype=np.int64)
    train_truth = np.asarray([float(row["referenceRatio"]) for row in train_rows])
    train_uv_ratio = np.asarray([float(row["uvRatio"]) for row in train_rows])
    train_fs_ratio_values = []
    for row in train_rows:
        points = np.asarray(train_target_by_subject[int(row["subject"])]["positionsCm"], dtype=np.float64).reshape(468, 3)
        train_fs_ratio_values.append(float(np.linalg.norm(points[129] - points[358]) /
                                           np.linalg.norm(points[133] - points[362])))
    train_fs_ratio = np.asarray(train_fs_ratio_values)
    vgg_train_subjects = {int(path.parent.name) for path in TRAIN_VGGT_ROOT.glob("*/result.ply")}
    train_vgg_complete = all(int(row["subject"]) in vgg_train_subjects for row in train_rows)
    if train_vgg_complete:
        train_vgg_ratio = np.asarray([measure(read_ply(TRAIN_VGGT_ROOT / str(int(row["subject"])) / "result.ply")[0], vgg_anchors)[0]
                                      for row in train_rows], dtype=np.float64)
    uv_calibrator, uv_calibration_selection = select_train_calibrator(train_uv_ratio, train_truth, train_ids)
    fs_calibrator, fs_calibration_selection = select_train_calibrator(train_fs_ratio, train_truth, train_ids)
    if train_vgg_complete:
        vgg_calibrator, vgg_calibration_selection = select_train_calibrator(train_vgg_ratio, train_truth, train_ids)
    else:
        vgg_calibrator, vgg_calibration_selection = None, {"status": "omitted; incomplete VGGTFace training coverage",
                                                            "completedTrainingMeshes": len(vgg_train_subjects),
                                                            "requiredTrainingMeshes": len(train_rows)}
    fs_rows = json.loads(AST_MESHES.read_text(encoding="utf-8"))["rows"]
    truth_all = np.fromfile(AST_GT, "<f4").reshape(-1, 468, 3).astype(np.float64)
    fs_template, _ = canonical_fs()
    from benchmark_uv_surface_projection import project_template
    face_ids, bary, mapping_distance = project_template(fs_template, uv_template, uv_faces)
    fs_faces = np.asarray(json.loads(FACE_TOPOLOGY.read_text(encoding="utf-8"))["rows"][0]["triangles"], dtype=np.int64).reshape(-1, 3)
    MESH_OUT.mkdir(exist_ok=True)
    results = []
    for item in fs_rows:
        sid = int(item["subject"])
        if sid < 0 or sid >= len(truth_all):
            raise ValueError(f"AST subject {sid} has no registered scan mesh")
        face_studio = np.asarray(item["currentFiveViewFusion"], dtype=np.float64).reshape(468, 3)
        truth = truth_all[sid]
        uv, faces = read_ply(UV_ROOT / str(sid) / "result.ply")
        vgg, _ = read_ply(VGGT_ROOT / str(sid) / "result.ply")
        vgg_ratio = float(measure(vgg, vgg_anchors)[0])
        raw_ratio, _ = predict_ratio(face_studio, fs_faces, models)
        calibrated_ratio = float(apply_calibrator(final_calibrator, np.asarray([raw_ratio]))[0])
        uv_ratio = float(measure(uv, uv_anchors)[0])
        calibrated_uv_ratio = float(apply_calibrator(uv_calibrator, np.asarray([uv_ratio]))[0])
        calibrated_fs_ratio = float(apply_calibrator(fs_calibrator,
            np.asarray([np.linalg.norm(face_studio[129] - face_studio[358]) /
                        np.linalg.norm(face_studio[133] - face_studio[362])]))[0])
        calibrated_vgg_ratio = (float(apply_calibrator(vgg_calibrator, np.asarray([vgg_ratio]))[0])
                                if vgg_calibrator is not None else None)
        target_ratio = float(np.exp((1 - blend_alpha) * np.log(uv_ratio) + blend_alpha * np.log(calibrated_ratio)))
        candidate, warp_alpha = local_width_warp(uv, faces, uv_anchors, target_ratio, warp_sigma)
        calibrated_uv_mesh, calibrated_uv_warp_alpha = local_width_warp(uv, faces, uv_anchors, calibrated_uv_ratio, warp_sigma)
        candidate_ratio = float(measure(candidate, uv_anchors)[0])
        # Fixed mapping from the canonical dense surface to Face Studio's 468
        # vertices; its canonical correspondence is shared by both UV methods.
        uv_468 = np.einsum("ij,ijk->ik", bary, uv[faces[face_ids]])
        candidate_468 = np.einsum("ij,ijk->ik", bary, candidate[faces[face_ids]])
        calibrated_uv_468 = np.einsum("ij,ijk->ik", bary, calibrated_uv_mesh[faces[face_ids]])
        uv_468 = transform_mesh(uv_468, uv_468[STABLE], face_studio[STABLE])
        candidate_468 = transform_mesh(candidate_468, candidate_468[STABLE], face_studio[STABLE])
        calibrated_uv_468 = transform_mesh(calibrated_uv_468, calibrated_uv_468[STABLE], face_studio[STABLE])
        scored = {"faceStudio": face_studio, "uvFaceFusion": uv_468,
                  "uvFaceFusionCalibrated": calibrated_uv_468, "candidate": candidate_468}
        truth_ratio = float(np.linalg.norm(truth[129] - truth[358]) /
                            max(np.linalg.norm(truth[133] - truth[362]), 1e-10))
        errors = {}
        measure_rows = {}
        for method, mesh in scored.items():
            aligned = rigid_align_non_nasal(mesh, truth)
            point_error = np.linalg.norm(aligned - truth, axis=1) * 10
            predicted_dimensions = mesh_measurements(mesh)
            reference_dimensions = mesh_measurements(truth)
            if method == "faceStudio":
                ratio = float(np.linalg.norm(mesh[129] - mesh[358]) /
                              max(np.linalg.norm(mesh[133] - mesh[362]), 1e-10))
            elif method == "uvFaceFusion":
                ratio = uv_ratio
            elif method == "uvFaceFusionCalibrated":
                ratio = calibrated_uv_ratio
            else:
                ratio = candidate_ratio
            errors[method] = {"wholeVertexMaeMm": float(point_error.mean()),
                              "nose12VertexMaeMm": float(point_error[NOSE].mean()),
                              "widthIwdRatio": ratio,
                              "widthIwdRatioApePercent": abs(ratio / truth_ratio - 1) * 100}
            measure_rows[method] = {name: abs(float(predicted_dimensions[name]) - float(reference_dimensions[name])) * 10
                                    for name in ("alarWidthCm", "noseLengthCm", "nasalHeightCm", "noseDepthCm")}
        errors["vggTFace"] = {"widthIwdRatio": vgg_ratio,
                              "widthIwdRatioApePercent": abs(vgg_ratio / truth_ratio - 1) * 100}
        if calibrated_vgg_ratio is not None:
            errors["vggTFaceCalibrated"] = {"widthIwdRatio": calibrated_vgg_ratio,
                                            "widthIwdRatioApePercent": abs(calibrated_vgg_ratio / truth_ratio - 1) * 100}
        measure_rows["uvFaceFusionCalibrated"] = {
            name: abs(float(mesh_measurements(calibrated_uv_468)[name]) -
                      float(mesh_measurements(truth)[name])) * 10
            for name in ("alarWidthCm", "noseLengthCm", "nasalHeightCm", "noseDepthCm")}
        mesh_path = MESH_OUT / f"subject-{sid:03d}.ply"
        calibrated_uv_path = MESH_OUT / f"subject-{sid:03d}-uv-calibrated.ply"
        write_ply(mesh_path, TriangleMesh(candidate, faces))
        write_ply(calibrated_uv_path, TriangleMesh(calibrated_uv_mesh, faces))
        results.append({"subject": sid, "referenceRatio": truth_ratio, "errors": errors, "uncalibrated3dwfRatio": raw_ratio,
                        "calibrated3dwfRatio": calibrated_ratio, "uvRatio": uv_ratio,
                        "calibratedUvRatio": calibrated_uv_ratio, "calibratedFaceStudioRatio": calibrated_fs_ratio,
                        "rawVggtFaceRatio": vgg_ratio, "calibratedVggtFaceRatio": calibrated_vgg_ratio,
                        "blendedTargetRatio": target_ratio, "candidateMeshRatio": candidate_ratio,
                        "ratioWarpAlpha": warp_alpha, "calibratedUvWarpAlpha": calibrated_uv_warp_alpha,
                        "meshQuality": mesh_quality(uv, candidate, faces),
                        "calibratedUvMeshQuality": mesh_quality(uv, calibrated_uv_mesh, faces),
                        "dimensionMaeMm": measure_rows,
                        "candidateMesh": str(mesh_path.relative_to(DATA)),
                        "calibratedUvMesh": str(calibrated_uv_path.relative_to(DATA))})

    method_summary = {method: {key: float(np.mean([row["errors"][method][key] for row in results]))
                               for key in results[0]["errors"][method]}
                      for method in results[0]["errors"]}
    comparisons = {}
    for metric in ("wholeVertexMaeMm", "nose12VertexMaeMm", "widthIwdRatioApePercent"):
        comparisons[metric] = {
            "candidateMinusUv": subject_bootstrap_delta(
                np.asarray([row["errors"]["candidate"][metric] for row in results]),
                np.asarray([row["errors"]["uvFaceFusion"][metric] for row in results]), 20261231),
            "candidateMinusFaceStudio": subject_bootstrap_delta(
                np.asarray([row["errors"]["candidate"][metric] for row in results]),
                np.asarray([row["errors"]["faceStudio"][metric] for row in results]), 20261232)}
        if metric in ("wholeVertexMaeMm", "nose12VertexMaeMm", "widthIwdRatioApePercent"):
            comparisons[metric]["candidateMinusUVCalibrated"] = subject_bootstrap_delta(
                np.asarray([row["errors"]["candidate"][metric] for row in results]),
                np.asarray([row["errors"]["uvFaceFusionCalibrated"][metric] for row in results]), 20261236)
    comparisons["widthIwdRatioApePercent"]["candidateMinusVGGTFace"] = subject_bootstrap_delta(
        np.asarray([row["errors"]["candidate"]["widthIwdRatioApePercent"] for row in results]),
        np.asarray([row["errors"]["vggTFace"]["widthIwdRatioApePercent"] for row in results]), 20261233)
    if vgg_calibrator is not None:
        comparisons["widthIwdRatioApePercent"]["candidateMinusVGGTFaceCalibrated"] = subject_bootstrap_delta(
            np.asarray([row["errors"]["candidate"]["widthIwdRatioApePercent"] for row in results]),
            np.asarray([row["errors"]["vggTFaceCalibrated"]["widthIwdRatioApePercent"] for row in results]), 20261237)
    dimension_summary = {method: {name: float(np.mean([row["dimensionMaeMm"][method][name] for row in results]))
                                  for name in results[0]["dimensionMaeMm"][method]}
                         for method in ("faceStudio", "uvFaceFusion", "uvFaceFusionCalibrated", "candidate")}
    dimension_comparisons = {name: {
        "candidateMinusUv": subject_bootstrap_delta(
            np.asarray([row["dimensionMaeMm"]["candidate"][name] for row in results]),
            np.asarray([row["dimensionMaeMm"]["uvFaceFusion"][name] for row in results]), 20261234),
        "candidateMinusFaceStudio": subject_bootstrap_delta(
            np.asarray([row["dimensionMaeMm"]["candidate"][name] for row in results]),
            np.asarray([row["dimensionMaeMm"]["faceStudio"][name] for row in results]), 20261235)}
        for name in dimension_summary["candidate"]}
    output = {"dataset": "AST-Face controlled five-view reconstruction; rendered views from registered meshes",
              "trainingDatasets": ["3DWF Kinect sensor meshes for the frozen 3DWF predictor",
                                   "RealDenseFace-Ava256 232-person training split for ratio calibration/blend/warp radius"],
              "validationSubjects": len(results), "ratioBlendAlpha": blend_alpha,
              "ratioWarpSigmaEyeWidth": warp_sigma,
              "trainOnlyBaselineCalibration": {"uvFaceFusion": uv_calibration_selection,
                                                "faceStudio": fs_calibration_selection,
                                                "vggTFace": vgg_calibration_selection},
              "fixedUVTo468MeanProjectionDistanceCanonicalUnits": float(np.mean(mapping_distance)),
              "protocol": "The 3DWF predictor, RealDenseFace calibration, blend weight, and warp radius are frozen before AST scoring. Five-view AST renders are evaluated against their registered mesh. Geometry maps UV meshes to the fixed Face Studio 468 topology and rigidly aligns each method using seven non-nasal points; scale is not optimized in this AST geometry score. Ratio is read from the native mesh and has no scan-based alignment.",
              "meanErrors": method_summary, "dimensionMaeMm": dimension_summary,
              "pairedCandidateComparisons": comparisons, "pairedDimensionComparisons": dimension_comparisons,
              "rows": results,
              "limitations": ["AST inputs are controlled rendered views from registered meshes, not photographs of a new physical scan capture.",
                              "AST has been used for prior project research; this is a frozen cross-dataset transfer result, but not a pristine project-wide test cohort.",
                              "The scan-derived ratio is read from the registered AST mesh using the same four fixed topology indices.",
                              "The 3DWF predictor is trained on three-view Face Studio meshes, while AST uses five-view fusion; view-count transfer remains part of this test."]}
    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT.relative_to(ROOT)), "validationSubjects": len(results),
                      "meanErrors": method_summary, "dimensionMaeMm": dimension_summary,
                      "pairedCandidateComparisons": comparisons, "pairedDimensionComparisons": dimension_comparisons}, indent=2))


if __name__ == "__main__":
    main()
