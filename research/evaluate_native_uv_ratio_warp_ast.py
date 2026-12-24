"""Frozen two-view ratio-shrinkage transfer to the registered AST-Face cohort."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import TriangleMesh, read_ply, write_ply
from evaluate_realdenseface_corrector_on_ast import paired_delta, rigid_align_seven, score, summarize
from experiment_native_uvfacefusion_ratio_warp_3dmdlab import local_width_warp
from experiment_surface_mesh_uv_ratio_hybrid import mesh_quality
from experiment_two_view_uvbase_component_ratio_hybrid import feat, fit, pred
from score_dense_benchmark import measure, reference_anchors
from score_realdenseface_dense_surface_shape_cues import canonical_fs, dense_shape
from score_3dmdlab_surface import transform_mesh
from score_realdenseface_dense_uv_correction import measurements

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TARGETS = DATA / "realdenseface-two-view-shape-targets.json"
MODEL_REPORT = DATA / "two-view-uvbase-component-ratio-hybrid.json"
OUT = DATA / "dense-benchmark" / "native-uv-ratio-warp-ast-transfer.json"
MESH_DIR = DATA / "dense-benchmark" / "native-uv-ratio-warp-ast-meshes"
TRAIN_UV = DATA / "dense-benchmark" / "uvfacefusion" / "realdenseface-two-view-train-all" / "subjects"
AST_UV = DATA / "dense-benchmark" / "uvfacefusion" / "all" / "subjects"
STABLE = np.asarray([33, 133, 263, 362, 61, 291, 152], dtype=np.int64)


def add_component_errors(metrics: dict, prediction: np.ndarray, truth: np.ndarray) -> None:
    aligned = rigid_align_seven(prediction, truth)
    pred_measure = measurements(aligned)
    target_measure = measurements(truth)
    metrics["alarWidthMaeMm"] = abs(pred_measure["alarWidthCm"] - target_measure["alarWidthCm"]) * 10.0
    metrics["innerCanthalDistanceMaeMm"] = abs(
        pred_measure["innerCanthalDistanceCm"] - target_measure["innerCanthalDistanceCm"]) * 10.0


def main() -> None:
    target_data = json.loads(TARGETS.read_text(encoding="utf-8"))
    training = target_data["datasets"]["train"]["rows"]
    model_report = json.loads(MODEL_REPORT.read_text(encoding="utf-8"))
    alpha = 0.20  # selected from train-only OOF in experiment_native_uvfacefusion_ratio_warp_3dmdlab.py
    sigma = float(model_report["selected"]["sigmaEyeWidth"])
    ridge = float(model_report["selected"]["ridge"])

    fs_template, fs_faces = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uvs = np.load(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    uv_anchors = reference_anchors(uv_template, uv_faces, uvs)
    face_ids, bary, mapping_distance = project_template(fs_template, uv_template, uv_faces)

    train_features, train_log_ratio, train_native_ratio = [], [], []
    for row in training:
        subject = int(row["subject"])
        raw = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3)
        projected = dense_shape(subject, TRAIN_UV, face_ids, bary, raw, uv_faces)
        blended = raw + 0.5 * (projected - raw)
        native, _ = read_ply(TRAIN_UV / str(subject) / "result.ply")
        train_features.append(feat(blended))
        train_log_ratio.append(np.log(float(row["referenceRatio"])))
        train_native_ratio.append(float(measure(native, uv_anchors)[0]))
    model = fit(np.asarray(train_features), np.asarray(train_log_ratio), ridge)
    train_native_ratio = np.asarray(train_native_ratio)

    replay = json.loads((DATA / "ast-face-five-photo-ratio-replay.json").read_text(encoding="utf-8"))
    uv_inputs = json.loads((DATA / "dense-benchmark" / "uvfacefusion" / "all" / "inputs.json").read_text(encoding="utf-8"))
    expected_hashes = {(int(subject), int(view)): digest
                       for subject, view, digest in uv_inputs["input_images"]}
    fs_data = json.loads((DATA / "five-view-mesh-predictions.json").read_text(encoding="utf-8"))
    fs_by_subject = {int(r["subject"]): r for r in fs_data["rows"]}
    truth = np.fromfile(DATA / "ast-face" / "registered.f32", dtype="<f4").reshape(-1, 468, 3)
    rows = []
    MESH_DIR.mkdir(parents=True, exist_ok=True)

    for replay_row in replay["rows"]:
        subject = int(replay_row["subject"])
        if subject not in fs_by_subject or len(replay_row.get("sha256", [])) != 5:
            continue
        if any(expected_hashes.get((subject, view)) != digest
               for view, digest in enumerate(replay_row["sha256"])):
            raise ValueError(f"AST {subject}: UVFaceFusion input image hashes do not match the replay")
        fs_mesh = np.asarray(fs_by_subject[subject]["currentFiveViewFusion"], dtype=np.float64).reshape(468, 3)
        if subject < 0 or subject >= len(truth):
            continue
        target = np.asarray(truth[subject], dtype=np.float64)
        native_uv, actual_faces = read_ply(AST_UV / str(subject) / "result.ply")
        if not np.array_equal(actual_faces, uv_faces):
            raise ValueError(f"AST {subject}: unexpected UVFaceFusion topology")
        projected_uv = np.einsum("ij,ijk->ik", bary, native_uv[uv_faces[face_ids]])
        projected_uv = transform_mesh(projected_uv, projected_uv[STABLE], fs_mesh[STABLE])
        blend = fs_mesh + 0.5 * (projected_uv - fs_mesh)
        predicted_ratio = float(pred(model, feat(blend)[None])[0])
        raw_uv_ratio = float(measure(native_uv, uv_anchors)[0])
        target_ratio = float(np.exp(np.log(raw_uv_ratio) + alpha *
                                    (np.log(predicted_ratio) - np.log(raw_uv_ratio))))
        corrected, warp_scale = local_width_warp(native_uv, uv_faces, uv_anchors, target_ratio, sigma)
        candidate_projected = np.einsum("ij,ijk->ik", bary, corrected[uv_faces[face_ids]])
        candidate_projected = transform_mesh(candidate_projected, candidate_projected[STABLE], fs_mesh[STABLE])
        native_ratio_realized = float(measure(corrected, uv_anchors)[0])
        mesh_path = MESH_DIR / f"subject-{subject:03d}.ply"
        write_ply(mesh_path, TriangleMesh(corrected, uv_faces))
        fs_score = score(fs_mesh, target)
        uv_score = score(projected_uv, target)
        candidate_score = score(candidate_projected, target)
        add_component_errors(fs_score, fs_mesh, target)
        add_component_errors(uv_score, projected_uv, target)
        add_component_errors(candidate_score, candidate_projected, target)
        reference_ratio = float(score(target, target)["widthIwdRatio"])
        uv_native_ratio = float(measure(native_uv, uv_anchors)[0])
        native_ratio_realized = float(measure(corrected, uv_anchors)[0])
        uv_score["nativeTopologyRatioApePercent"] = float(abs(uv_native_ratio / reference_ratio - 1.0) * 100.0)
        candidate_score["nativeTopologyRatioApePercent"] = float(
            abs(native_ratio_realized / reference_ratio - 1.0) * 100.0)
        candidate_score["nativeRatio"] = native_ratio_realized
        uv_score["nativeRatio"] = uv_native_ratio
        row = {"subject": subject, "inputSha256": replay_row["sha256"],
               "FaceStudio": fs_score, "UVFaceFusion": uv_score,
               "candidate": candidate_score,
               "nativeUvRatio": raw_uv_ratio, "frozenModelRatio": predicted_ratio,
               "shrunkNativeRatio": native_ratio_realized, "referenceRatio": float(score(target, target)["widthIwdRatio"]),
               "nativeMeshVertices": int(len(corrected)), "nativeMeshFaces": int(len(uv_faces)),
               "meshQuality": mesh_quality(native_uv, corrected, uv_faces),
               "warpScale": warp_scale, "meshPly": str(mesh_path.relative_to(DATA))}
        rows.append(row)

    if len(rows) < 90:
        raise ValueError(f"Expected a large registered AST-Face cohort; found {len(rows)}")
    metric_names = ("whole468MeanErrorMm", "nose12MeanErrorMm", "widthIwdRatioApePercent",
                    "nativeTopologyRatioApePercent",
                    "alarWidthMaeMm", "innerCanthalDistanceMaeMm", "noseLengthMaeMm", "noseHeightMaeMm")
    result = {
        "dataset": "AST-Face registered neutral meshes",
        "subjects": len(rows),
        "trainingDataset": "RealDenseFace-Ava256 two-view train only",
        "inferenceViews": 5,
        "selection": "All model and alpha choices frozen from RealDenseFace training only; AST scan references used only for scoring.",
        "alpha": alpha,
        "sigmaEyeWidth": sigma,
        "ridge": ridge,
        "mappingP95CanonicalUnits": float(np.quantile(mapping_distance, .95)),
        "limitations": ["This is a controlled render cohort, not casual phone photography.",
                        "The frozen ratio model was trained on two-view captures and evaluated on five-view renders.",
                        "Geometry is scored after seven-point rigid correspondence alignment; this is not a dense independent scanner benchmark."],
        "summary": {name: summarize(rows, name) for name in ("FaceStudio", "UVFaceFusion", "candidate")},
        "paired": {baseline: {metric: paired_delta(rows, "candidate", baseline, metric, 711 + index)
                              for index, metric in enumerate(
                                  metric_names if baseline == "UVFaceFusion" else
                                  tuple(m for m in metric_names if m != "nativeTopologyRatioApePercent"))}
                   for baseline in ("FaceStudio", "UVFaceFusion")},
        "rows": rows,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "subjects": len(rows), "alpha": alpha,
                      "summary": result["summary"], "paired": result["paired"]}, indent=2))


if __name__ == "__main__":
    main()
