"""Transfer the training-only calibrated 3DWF ratio hybrid to 3dMDLab."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
COHORT = DATA / "3dmdlab-real"
OUT = DATA / "3dwf-realdense-calibrated-native-uv-3dmdlab.json"
MESH_DIR = DATA / "3dwf-realdense-calibrated-native-uv-3dmdlab-meshes"
TRANSFER = DATA / "3dwf-input-mesh-only-3dmdlab-transfer.json"
CALIBRATION = DATA / "3dwf-ratio-realdenseface-train-calibrated-validation.json"
COMPETITOR_FILE = DATA / "dense-benchmark" / "3dmdlab-face-studio-surface-comparison.json"
UV_ROOT = DATA / "dense-benchmark" / "uvfacefusion" / "3dmdlab-real-all" / "subjects"
FS_TEMPLATE_FILE = DATA / "3dmdlab-face-studio-meshes.json"
STABLE_FS_IDS = (33, 133, 362, 263, 61, 291, 152)
STABLE_SCAN_IDS = (36, 39, 42, 45, 48, 54, 8)
RATIO_SCAN_IDS = (31, 35, 39, 42)
sys.path.insert(0, str(ROOT / "research"))

from experiment_native_uvfacefusion_ratio_warp_3dmdlab import local_width_warp  # noqa: E402
from experiment_surface_mesh_uv_ratio_hybrid import mesh_quality  # noqa: E402
from dense_ply_io import read_ply, write_ply, TriangleMesh  # noqa: E402
from score_dense_benchmark import measure, reference_anchors  # noqa: E402
from score_3dmdlab_face_studio_surface import (  # noqa: E402
    anchors, apply_landmarks, face_region_surface_error, surface_error,
    template_point_correspondences, uniform_surface,
)
from transfer_3dwf_ratio_to_native_uvfacefusion_3dmdlab import compare_subject  # noqa: E402
from score_3dmdlab_surface import read_obj, transform_mesh  # noqa: E402


def calibrate_ratio(value: float, calibrator: dict) -> float:
    method = calibrator["method"]
    if method == "identity":
        return value
    if method == "scale":
        return value * float(calibrator["scale"])
    if method == "log_affine":
        return float(np.exp(float(calibrator["intercept"]) + float(calibrator["slope"]) * np.log(value)))
    raise ValueError(f"Unknown ratio calibrator: {method}")


def main() -> None:
    transfer = json.loads(TRANSFER.read_text(encoding="utf-8"))
    calibration = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    calibrator = calibration["selectedCalibrator"]
    blend_alpha = float(calibration["selectedBlendAlpha"])
    warp_reference = json.loads((DATA / "3dmdlab-native-uvfacefusion-ratio-warp.json").read_text(encoding="utf-8"))
    sigma = float(warp_reference["sigmaEyeWidth"])
    comparator = json.loads(COMPETITOR_FILE.read_text(encoding="utf-8"))
    comparator_by_key = {(int(row["subject"]), row["captureKey"]): row for row in comparator["rows"]}
    raw_ratio_warp_name = "UVFaceFusion native surface + frozen local scan-trained ratio warp"
    fs_template = np.asarray(json.loads(FS_TEMPLATE_FILE.read_text(encoding="utf-8"))["canonicalTemplatePositionsCm"], dtype=np.float64).reshape(-1, 3)
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uv_tex = np.load(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    uv_anchors = reference_anchors(uv_template, uv_faces, uv_tex)
    _, uv_anchor_points = measure(uv_template, uv_anchors)
    fs_ratio_anchors = fs_template[np.asarray((129, 358, 133, 362))]
    stable_faces, stable_weights, _ = template_point_correspondences(
        fs_template, uv_template, uv_faces, fs_ratio_anchors, uv_anchor_points, STABLE_FS_IDS)
    manifest = json.loads((COHORT / "input-manifest.json").read_text(encoding="utf-8"))
    with (ROOT / "research" / "external" / "itwmm" / "evaluation" / "lsfm_lms_indexes.pkl").open("rb") as stream:
        lsfm = np.asarray(pickle.load(stream), dtype=np.int64)
    MESH_DIR.mkdir(exist_ok=True)
    prediction_by_subject = {}
    for row in transfer["perScan"]:
        sid = int(row["subject"])
        pred = float(row["candidate"]["ratio"])
        if sid in prediction_by_subject and abs(prediction_by_subject[sid] - pred) > 1e-10:
            raise ValueError(f"Input-only model changed ratio across scans for subject {sid}")
        prediction_by_subject[sid] = pred

    rows = []
    mesh_quality_by_subject = {}
    for subject_row in manifest["rows"]:
        sid = int(subject_row["subject"])
        source_path = UV_ROOT / str(sid) / "result.ply"
        native, faces = read_ply(source_path)
        raw_uv_ratio = float(measure(native, uv_anchors)[0])
        calibrated_3dwf = calibrate_ratio(prediction_by_subject[sid], calibrator)
        target_ratio = float(np.exp((1.0 - blend_alpha) * np.log(raw_uv_ratio) + blend_alpha * np.log(calibrated_3dwf)))
        corrected, warp_alpha = local_width_warp(native, faces, uv_anchors, target_ratio, sigma)
        mesh_quality_by_subject[str(sid)] = mesh_quality(native, corrected, faces)
        measured_ratio, _ = measure(corrected, uv_anchors)
        if abs(measured_ratio - target_ratio) > 1e-7:
            raise ValueError(f"Local native warp failed for subject {sid}")
        write_ply(MESH_DIR / f"subject-{sid:02d}.ply", TriangleMesh(corrected, faces))
        stable_candidate = apply_landmarks(corrected, uv_faces, stable_faces, stable_weights)
        stable_base = apply_landmarks(native, uv_faces, stable_faces, stable_weights)

        for scan_row in subject_row["reference_scans"]:
            scan_path = COHORT / scan_row["scan"]
            scan = read_obj(scan_path)
            scan_mesh = trimesh.load(scan_path, force="mesh", process=False)
            lm = scan[lsfm]
            scan_stable = anchors(lm, STABLE_SCAN_IDS)
            ratio_anchors = anchors(lm, RATIO_SCAN_IDS)
            iwd = float(np.linalg.norm(ratio_anchors[2] - ratio_anchors[3]))
            actual_ratio = float(np.linalg.norm(ratio_anchors[0] - ratio_anchors[1]) / iwd)
            nose = ratio_anchors[:2].mean(axis=0)
            scan_sample = uniform_surface(np.asarray(scan_mesh.vertices), np.asarray(scan_mesh.faces), seed=7182 + sid)
            aligned = transform_mesh(corrected, stable_candidate, scan_stable)
            base_aligned = transform_mesh(native, stable_base, scan_stable)
            sample = uniform_surface(aligned, faces, seed=20261222 + sid)
            base_sample = uniform_surface(base_aligned, faces, seed=20261222 + sid)
            base_row = comparator_by_key[(sid, scan_row["capture_key"])]
            rows.append({
                "subject": sid,
                "captureKey": scan_row["capture_key"],
                "ratioGroundTruth": actual_ratio,
                "rawUV": {
                    "ratioErrorPercent": abs(raw_uv_ratio - actual_ratio) / actual_ratio * 100,
                    "noseSurface": surface_error(base_sample, scan_sample, nose, iwd),
                    "faceSurface": face_region_surface_error(base_sample, scan_sample, lm, iwd),
                },
                "faceStudio": {
                    "ratioErrorPercent": float(base_row["ratioErrorsPercent"]["Face Studio"]),
                    "noseSurface": base_row["surface"]["Face Studio"],
                    "faceSurface": base_row["faceSurface"]["Face Studio"],
                },
                "priorUncalibrated3DWF": {
                    "ratioErrorPercent": float(base_row["ratioErrorsPercent"][raw_ratio_warp_name]),
                    "noseSurface": base_row["surface"][raw_ratio_warp_name],
                    "faceSurface": base_row["faceSurface"][raw_ratio_warp_name],
                },
                "candidate": {
                    "raw3dwfRatio": prediction_by_subject[sid],
                    "calibrated3dwfRatio": calibrated_3dwf,
                    "targetRatio": target_ratio,
                    "ratioErrorPercent": abs(measured_ratio - actual_ratio) / actual_ratio * 100,
                    "noseSurface": surface_error(sample, scan_sample, nose, iwd),
                    "faceSurface": face_region_surface_error(sample, scan_sample, lm, iwd),
                },
            })

    metrics = {
        "ratioErrorPercent": ("ratioErrorPercent",),
        "noseSurface": ("noseSurface", "symmetricChamferMeanPercentIwd"),
        "faceSurface": ("faceSurface", "symmetricChamferMeanPercentIwd"),
    }

    def mean_metric(row: dict, metric: str) -> float:
        value = row[metric] if metric == "ratioErrorPercent" else row[metric]["symmetricChamferMeanPercentIwd"]
        return float(value)

    output = {
        "dataset": "iBUG 3dMDLab real, registered LSFM scans",
        "independentSubjects": len(prediction_by_subject),
        "scanRows": len(rows),
        "method": "Calibrate the frozen 3DWF input-mesh ratio predictor on RealDenseFace training scans, blend with native UVFaceFusion using the RealDenseFace OOF-selected alpha, then apply the target with the frozen native local width warp.",
        "calibrator": calibrator,
        "blendAlpha": blend_alpha,
        "warpSupportSigmaEyeWidth": sigma,
        "protocol": "The 3DWF predictor, log-affine calibrator, UV blend alpha, and local warp support were all frozen using 3DWF and RealDenseFace training data. No 3dMDLab scan labels were used for fitting or selection. 3dMDLab scans are used only for ratio and surface scoring.",
        "limitations": [
            "Only four independent subjects and eight expression scans.",
            "Ratio ground truth is transferred from registered LSFM scan landmarks, not manual clinical annotation.",
            "Surface scores use the project custom sampled Chamfer diagnostic, not the official ITWMM score.",
            "The correction modifies only local alar width; preserved surface values do not establish broad shape improvement.",
        ],
        "meanMetrics": {metric: {
            "candidate": float(np.mean([mean_metric(row["candidate"], metric) for row in rows])),
            "rawUVFaceFusion": float(np.mean([mean_metric(row["rawUV"], metric) for row in rows])),
            "faceStudio": float(np.mean([mean_metric(row["faceStudio"], metric) for row in rows])),
            "priorUncalibrated3DWF": float(np.mean([mean_metric(row["priorUncalibrated3DWF"], metric) for row in rows])),
        } for metric in metrics},
        "candidateMinusRawUVFaceFusion": {
            metric: compare_subject(rows, "candidate", "rawUV", path, 20261281 + i)
            for i, (metric, path) in enumerate(metrics.items())
        },
        "candidateMinusFaceStudio": {
            metric: compare_subject(rows, "candidate", "faceStudio", path, 20261301 + i)
            for i, (metric, path) in enumerate(metrics.items())
        },
        "candidateMinusPriorUncalibrated3DWF": {
            metric: compare_subject(rows, "candidate", "priorUncalibrated3DWF", path, 20261291 + i)
            for i, (metric, path) in enumerate(metrics.items())
        },
        "meshQuality": mesh_quality_by_subject,
        "perScan": rows,
    }
    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(OUT.relative_to(ROOT)),
        "meanMetrics": output["meanMetrics"],
        "candidateMinusRawUVFaceFusion": output["candidateMinusRawUVFaceFusion"],
        "candidateMinusFaceStudio": output["candidateMinusFaceStudio"],
        "candidateMinusPriorUncalibrated3DWF": output["candidateMinusPriorUncalibrated3DWF"],
    }, indent=2))


if __name__ == "__main__":
    main()
