"""Frozen 3DWF ratio correction evaluated on Pan Shot phone references.

The 3DWF predictor receives UVFaceFusion meshes mapped to the Face Studio
468-point template. Calibration and blend selection use RealDenseFace train
subjects only. Pan Shot references are held out and used only for scoring.
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = DATA / "3dwf-uv-input-ratio-panshot-transfer.json"
MESH_DIR = DATA / "3dwf-uv-input-ratio-panshot-meshes"
TRAIN_UV_ROOT = DATA / "dense-benchmark" / "uvfacefusion" / "realdenseface-av256-train-all" / "subjects"
PAN_UV_ROOTS = {
    "pan-shot-final": DATA / "dense-benchmark" / "uvfacefusion" / "pan-shot-final-all" / "subjects",
    "pan-shot-fresh": DATA / "dense-benchmark" / "uvfacefusion" / "pan-shot-fresh-all" / "subjects",
}
sys.path.insert(0, str(ROOT / "research"))

from benchmark_uv_surface_projection import project_template  # noqa: E402
from calibrate_3dwf_ratio_transfer_on_realdenseface_train import (  # noqa: E402
    ARCHIVE, FACE_TOPOLOGY, MESH_FILE, apply_calibrator, fit_calibrator,
    fit_fold_models, predict_ratio,
)
from dense_ply_io import read_ply, write_ply, TriangleMesh  # noqa: E402
from evaluate_3dwf_input_mesh_only_shape_conditioned_correction import prepare_photo_only  # noqa: E402
from experiment_native_uvfacefusion_ratio_warp_3dmdlab import local_width_warp  # noqa: E402
from experiment_surface_mesh_uv_ratio_hybrid import mesh_quality  # noqa: E402
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks  # noqa: E402
from score_dense_benchmark import measure, reference_anchors  # noqa: E402
from score_realdenseface_dense_surface_shape_cues import canonical_fs  # noqa: E402


def map_uv_to_fs468(uv: np.ndarray, faces: np.ndarray, map_faces: np.ndarray,
                    barycentric: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ijk->ik", barycentric, uv[faces[map_faces]])


def mape(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(np.abs(prediction / truth - 1.0) * 100.0))


def paired_summary(candidate: np.ndarray, baseline: np.ndarray, truth: np.ndarray, seed: int) -> dict:
    delta = np.abs(candidate / truth - 1.0) * 100 - np.abs(baseline / truth - 1.0) * 100
    rng = np.random.default_rng(seed)
    draw = rng.choice(delta, (100_000, len(delta)), replace=True).mean(axis=1)
    signs = np.asarray([[1 if mask & (1 << i) else -1 for i in range(len(delta))]
                        for mask in range(1 << len(delta))], dtype=np.float64)
    p = float(np.mean(np.abs((signs * delta).mean(axis=1)) >= abs(delta.mean()) - 1e-12))
    return {
        "candidateMinusBaselineMidpointMapePp": float(delta.mean()),
        "subjectBootstrapCi95Pp": [float(x) for x in np.quantile(draw, [.025, .975])],
        "exactTwoSidedSignFlipP": p,
        "subjectsCandidateLower": int((delta < 0).sum()),
        "subjects": int(len(delta)),
        "perSubjectDeltaPp": delta.tolist(),
    }


def interval_summary(candidate: np.ndarray, baseline: np.ndarray,
                     intervals: np.ndarray, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    samples = rng.uniform(intervals[:, 0], intervals[:, 1], size=(100_000, len(candidate)))
    candidate_err = np.abs(candidate[None, :] / samples - 1.0) * 100
    baseline_err = np.abs(baseline[None, :] / samples - 1.0) * 100
    delta = (candidate_err - baseline_err).mean(axis=1)
    robust_wins = robust_losses = ambiguous = 0
    for pred, base, (lo, hi) in zip(candidate, baseline, intervals, strict=True):
        points = [lo, hi]
        points.extend(x for x in (pred, base) if lo <= x <= hi)
        diffs = [abs(pred / x - 1) - abs(base / x - 1) for x in points]
        if max(diffs) < -1e-12:
            robust_wins += 1
        elif min(diffs) > 1e-12:
            robust_losses += 1
        else:
            ambiguous += 1
    return {
        "meanUniformIntervalSampledCandidateMinusBaselinePp": float(delta.mean()),
        "uniformIntervalSampledCi95Pp": [float(x) for x in np.quantile(delta, [.025, .975])],
        "winsForEveryAllowedReference": robust_wins,
        "lossesForEveryAllowedReference": robust_losses,
        "intervalDependentOrTied": ambiguous,
        "subjects": int(len(candidate)),
    }


def main() -> None:
    full = json.loads(MESH_FILE.read_text(encoding="utf-8"))
    fs_train = {int(row["subject"]): np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3)
                for row in full["rows"]}
    with zipfile.ZipFile(ARCHIVE) as archive:
        clouds = {sid: parse_cloud(archive, sid) for sid in fs_train}
        marks = {sid: parse_landmarks(archive, sid) for sid in fs_train}
    examples = prepare_photo_only({sid: {"vertices": v} for sid, v in fs_train.items()}, clouds, marks)
    selection = json.loads((DATA / "3dwf-input-mesh-only-shape-conditioned-correction.json").read_text(encoding="utf-8"))
    models = fit_fold_models(examples, [row["selected"] for row in selection["outerFolds"]], sorted(fs_train))

    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uv_tex = np.load(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    uv_anchors = reference_anchors(uv_template, uv_faces, uv_tex)
    fs_template, _ = canonical_fs()
    map_faces, barycentric, mapping_distance = project_template(fs_template, uv_template, uv_faces)
    fs_faces = np.asarray(json.loads(FACE_TOPOLOGY.read_text(encoding="utf-8"))["rows"][0]["triangles"], dtype=np.int64).reshape(-1, 3)

    train_target = json.loads((DATA / "realdenseface-shape-correction-targets.json").read_text(encoding="utf-8"))
    train_rows = train_target["datasets"]["train"]["rows"]
    train_rows = [row for row in train_rows if (TRAIN_UV_ROOT / str(row["subject"]) / "result.ply").is_file()]
    train_ids = np.asarray([int(row["subject"]) for row in train_rows], dtype=np.int64)
    train_truth = np.asarray([float(row["referenceRatio"]) for row in train_rows], dtype=np.float64)
    train_uv = np.empty(len(train_rows), dtype=np.float64)
    train_3dwf = np.empty(len(train_rows), dtype=np.float64)
    for index, row in enumerate(train_rows):
        uv, faces = read_ply(TRAIN_UV_ROOT / str(row["subject"]) / "result.ply")
        train_uv[index] = float(measure(uv, uv_anchors)[0])
        mesh468 = map_uv_to_fs468(uv, faces, map_faces, barycentric)
        train_3dwf[index] = predict_ratio(mesh468, fs_faces, models)[0]

    methods = ("identity", "scale", "log_affine")
    oof = {method: np.full(len(train_rows), np.nan, dtype=np.float64) for method in methods}
    folds = train_ids % 5
    for fold in range(5):
        fit = folds != fold
        held = folds == fold
        for method in methods:
            config = fit_calibrator(method, train_3dwf[fit], train_truth[fit])
            oof[method][held] = apply_calibrator(config, train_3dwf[held])
    calibrator_scores = {method: mape(oof[method], train_truth) for method in methods}
    chosen_method = min(methods, key=lambda method: (calibrator_scores[method], methods.index(method)))
    final_calibrator = fit_calibrator(chosen_method, train_3dwf, train_truth)
    alpha_grid = np.linspace(0.0, 1.0, 21)
    blend_scores = {}
    for alpha in alpha_grid:
        blended = np.exp((1 - alpha) * np.log(train_uv) + alpha * np.log(oof[chosen_method]))
        blend_scores[f"{alpha:.2f}"] = mape(blended, train_truth)
    blend_alpha = float(min(alpha_grid, key=lambda alpha: (blend_scores[f"{alpha:.2f}"], alpha)))
    sigma = float(json.loads((DATA / "3dmdlab-native-uvfacefusion-ratio-warp.json").read_text(encoding="utf-8"))["sigmaEyeWidth"])

    MESH_DIR.mkdir(exist_ok=True)
    all_rows = []
    cohort_metrics = {}
    for dataset, uv_root in PAN_UV_ROOTS.items():
        capture_root = DATA / dataset
        refs = json.loads((capture_root / "reference-results.json").read_text(encoding="utf-8"))["subjects"]
        replay = {int(row["subject"]): row for row in json.loads((capture_root / "face-studio-replay.json").read_text(encoding="utf-8"))["rows"]}
        rows = []
        for subject_key, ref in refs.items():
            if ref.get("ratio") is None or ref.get("ratio_interval") is None:
                continue
            sid = int(subject_key)
            mesh_path = uv_root / str(sid) / "result.ply"
            if not mesh_path.is_file() or sid not in replay:
                continue
            uv, faces = read_ply(mesh_path)
            uv_ratio = float(measure(uv, uv_anchors)[0])
            mesh468 = map_uv_to_fs468(uv, faces, map_faces, barycentric)
            raw_ratio = float(predict_ratio(mesh468, fs_faces, models)[0])
            calibrated_ratio = float(apply_calibrator(final_calibrator, np.asarray([raw_ratio]))[0])
            target_ratio = float(np.exp((1 - blend_alpha) * np.log(uv_ratio) + blend_alpha * np.log(calibrated_ratio)))
            warped, alpha = local_width_warp(uv, faces, uv_anchors, target_ratio, sigma)
            measured_ratio = float(measure(warped, uv_anchors)[0])
            _, uv_measure_points = measure(uv, uv_anchors)
            iwd = float(np.linalg.norm(uv_measure_points[2] - uv_measure_points[3]))
            quality = mesh_quality(uv, warped, faces)
            write_ply(MESH_DIR / f"{dataset}-{sid:03d}.ply", TriangleMesh(warped, faces))
            rows.append({
                "dataset": dataset,
                "subject": sid,
                "referenceMidpoint": float(ref["ratio"]),
                "referenceInterval": [float(x) for x in ref["ratio_interval"]],
                "faceStudioRatio": float(replay[sid]["ratio"]),
                "uvFaceFusionRatio": uv_ratio,
                "raw3dwfOnUvMappedInput": raw_ratio,
                "calibrated3dwfOnUvMappedInput": calibrated_ratio,
                "targetRatio": target_ratio,
                "candidateRatioFromWarpedMesh": measured_ratio,
                "warpAlpha": float(alpha),
                "meshQuality": quality,
                "rmsVertexDisplacementIwd": float(np.sqrt(np.mean(np.sum((warped - uv) ** 2, axis=1))) / iwd),
                "candidateMesh": str((MESH_DIR / f"{dataset}-{sid:03d}.ply").relative_to(DATA)),
                "uvMappingMeanDistanceCanonical": float(np.mean(mapping_distance)),
            })
        all_rows.extend(rows)
        truth = np.asarray([row["referenceMidpoint"] for row in rows])
        intervals = np.asarray([row["referenceInterval"] for row in rows])
        candidate = np.asarray([row["candidateRatioFromWarpedMesh"] for row in rows])
        uv = np.asarray([row["uvFaceFusionRatio"] for row in rows])
        face_studio = np.asarray([row["faceStudioRatio"] for row in rows])
        raw_3dwf = np.asarray([row["raw3dwfOnUvMappedInput"] for row in rows])
        cohort_metrics[dataset] = {
            "subjects": len(rows),
            "mapeAtReferenceMidpoints": {
                "candidate": mape(candidate, truth),
                "uvFaceFusion": mape(uv, truth),
                "faceStudio": mape(face_studio, truth),
                "raw3dwfOnUvMappedInput": mape(raw_3dwf, truth),
            },
            "candidateMinusUvFaceFusion": {
                "midpoint": paired_summary(candidate, uv, truth, 20261241),
                "interval": interval_summary(candidate, uv, intervals, 20261242),
            },
            "candidateMinusFaceStudio": {
                "midpoint": paired_summary(candidate, face_studio, truth, 20261243),
                "interval": interval_summary(candidate, face_studio, intervals, 20261244),
            },
            "meanRmsVertexDisplacementFromUvIwd": float(np.mean([row["rmsVertexDisplacementIwd"] for row in rows])),
            "topologyAllPassed": all(row["meshQuality"].get("degenerate", 0) == 0 and
                                      row["meshQuality"].get("orientationFlips", 0) == 0 and
                                      row["meshQuality"].get("areaRatioBelow0_1", 0) == 0 and
                                      row["meshQuality"].get("areaRatioAbove10", 0) == 0 for row in rows),
        }

    output = {
        "datasets": list(PAN_UV_ROOTS),
        "method": "Map native UVFaceFusion mesh to the Face Studio 468 template, apply the frozen 3DWF input-mesh-only ratio predictor, calibrate/blend it using RealDenseFace training labels, and realize the target on native UVFaceFusion topology.",
        "trainingProtocol": {
            "predictorTrainingDomain": "3DWF only",
            "calibrationSubjects": len(train_rows),
            "calibrationSubjectSplit": "Five-fold subject-disjoint OOF calibration and blend-weight selection; no Pan Shot labels used.",
            "calibratorOofMape": calibrator_scores,
            "selectedCalibrator": final_calibrator,
            "selectedBlendAlpha": blend_alpha,
            "blendOofMape": blend_scores[f"{blend_alpha:.2f}"],
            "blendGrid": blend_scores,
            "warpSupportSigmaEyeWidth": sigma,
            "mapUvMeshToFaceStudio468MeanCanonicalDistance": float(np.mean(mapping_distance)),
        },
        "cohortMetrics": cohort_metrics,
        "limitations": [
            "Pan Shot ratio references are interval-valued triangulated/annotated references, not independent metric scan geometry.",
            "The 3DWF predictor was trained on Face Studio meshes; here it receives UVFaceFusion meshes mapped to the Face Studio topology, which is a deliberate input-domain adaptation.",
            "This tests a ratio-specific mesh warp and cannot establish general surface accuracy.",
            "The Pan Shot cohorts are small and have appeared in prior research; no model fitting or selection used their labels in this experiment.",
        ],
        "perSubject": all_rows,
    }
    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT.relative_to(ROOT)), "trainingProtocol": output["trainingProtocol"],
                      "cohortMetrics": cohort_metrics}, indent=2))


if __name__ == "__main__":
    main()
