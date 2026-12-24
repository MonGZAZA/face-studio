"""Use a frozen 3DWF ratio estimate to locally adjust native UVFaceFusion meshes."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
COHORT = DATA / "3dmdlab-real"
OUT = DATA / "3dwf-ratio-native-uvfacefusion-3dmdlab-transfer.json"
MESH_DIR = DATA / "3dwf-ratio-native-uvfacefusion-3dmdlab-meshes"
TRANSFER = DATA / "3dwf-input-mesh-only-3dmdlab-transfer.json"
WARP_REFERENCE = DATA / "3dmdlab-native-uvfacefusion-ratio-warp.json"
COMPETITOR_FILE = DATA / "dense-benchmark" / "3dmdlab-face-studio-surface-comparison.json"
UV_ROOT = DATA / "dense-benchmark" / "uvfacefusion" / "3dmdlab-real-all" / "subjects"
sys.path.insert(0, str(ROOT / "research"))

from experiment_native_uvfacefusion_ratio_warp_3dmdlab import local_width_warp  # noqa: E402
from experiment_surface_mesh_uv_ratio_hybrid import mesh_quality  # noqa: E402
from dense_ply_io import read_ply, write_ply, TriangleMesh  # noqa: E402
from score_dense_benchmark import measure, reference_anchors  # noqa: E402
from score_3dmdlab_face_studio_surface import (  # noqa: E402
    anchors, apply_landmarks, face_region_surface_error, surface_error,
    template_point_correspondences, uniform_surface,
)
from score_3dmdlab_surface import read_obj, transform_mesh  # noqa: E402

FS_TEMPLATE_FILE = DATA / "3dmdlab-face-studio-meshes.json"
STABLE_FS_IDS = (33, 133, 362, 263, 61, 291, 152)
STABLE_SCAN_IDS = (36, 39, 42, 45, 48, 54, 8)
RATIO_SCAN_IDS = (31, 35, 39, 42)


def compare_subject(rows: list[dict], method_key: str, baseline_key: str, metric: tuple[str, ...], seed: int) -> dict:
    by_scan = {}
    for row in rows:
        a, b = row[method_key], row[baseline_key]
        for key in metric[:-1]:
            a, b = a[key], b[key]
        by_scan[(row["subject"], row["captureKey"])] = float(a[metric[-1]]) - float(b[metric[-1]])
    subjects = sorted({sid for sid, _ in by_scan})
    deltas = np.asarray([np.mean([v for (sid, _), v in by_scan.items() if sid == subject])
                         for subject in subjects])
    rng = np.random.default_rng(seed)
    draws = rng.choice(deltas, (50_000, len(deltas)), replace=True).mean(axis=1)
    signs = np.asarray([[1 if mask & (1 << index) else -1 for index in range(len(deltas))]
                        for mask in range(1 << len(deltas))])
    return {"meanCandidateMinusBaseline": float(deltas.mean()),
            "ci95BySubject": [float(x) for x in np.quantile(draws, [.025, .975])],
            "independentSubjects": len(subjects), "subjectsCandidateLower": int(np.sum(deltas < 0)),
            "exactTwoSidedSignFlipP": float(np.mean(np.abs((signs * deltas).mean(axis=1)) >= abs(deltas.mean()) - 1e-12)),
            "perSubjectDeltas": {str(sid): float(delta) for sid, delta in zip(subjects, deltas)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer", type=Path, default=TRANSFER,
                        help="frozen 3DWF-to-3dMDLab transfer predictions")
    parser.add_argument("--output", type=Path, default=OUT,
                        help="JSON score output path")
    parser.add_argument("--mesh-dir", type=Path, default=MESH_DIR,
                        help="directory for native UVFaceFusion candidate PLYs")
    args = parser.parse_args()
    transfer = json.loads(args.transfer.read_text(encoding="utf-8"))
    ratio_by_subject = {}
    for row in transfer["perScan"]:
        sid = int(row["subject"])
        value = float(row["candidate"]["ratio"])
        if sid in ratio_by_subject and abs(ratio_by_subject[sid] - value) > 1e-10:
            raise ValueError(f"3DWF predictor changed ratio across scan rows for {sid}")
        ratio_by_subject[sid] = value
    warp_reference = json.loads(WARP_REFERENCE.read_text(encoding="utf-8"))
    sigma = float(warp_reference["sigmaEyeWidth"])
    comparator = json.loads(COMPETITOR_FILE.read_text(encoding="utf-8"))
    comparator_by_key = {(int(row["subject"]), row["captureKey"]): row for row in comparator["rows"]}
    old_warp_name = "UVFaceFusion native surface + frozen local scan-trained ratio warp"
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
    args.mesh_dir.mkdir(parents=True, exist_ok=True)
    result_rows = []
    mesh_quality_by_subject = {}
    for subject_row in manifest["rows"]:
        sid = int(subject_row["subject"])
        source_path = UV_ROOT / str(sid) / "result.ply"
        native, faces = read_ply(source_path)
        target_ratio = ratio_by_subject[sid]
        current_ratio = float(measure(native, uv_anchors)[0])
        corrected, warp_alpha = local_width_warp(native, faces, uv_anchors, target_ratio, sigma)
        mesh_quality_by_subject[str(sid)] = mesh_quality(native, corrected, faces)
        measured_ratio, ratio_points = measure(corrected, uv_anchors)
        if abs(measured_ratio - target_ratio) > 1e-7:
            raise ValueError(f"Local native warp failed for subject {sid}")
        mesh_path = MESH_DIR / f"subject-{sid:02d}.ply"
        write_ply(args.mesh_dir / mesh_path.name, TriangleMesh(corrected, faces))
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
            # Existing seven-point scorer uses scan points [36,39,42,45,48,54,8]
            aligned = transform_mesh(corrected, stable_candidate, scan_stable)
            base_aligned = transform_mesh(native, stable_base, scan_stable)
            sample = uniform_surface(aligned, faces, seed=20261222 + sid)
            base_sample = uniform_surface(base_aligned, faces, seed=20261222 + sid)
            result_rows.append({"subject": sid, "captureKey": scan_row["capture_key"],
                "ratioGroundTruth": actual_ratio,
                "rawUV": {"ratioErrorPercent": abs(current_ratio - actual_ratio) / actual_ratio * 100,
                          "noseSurface": surface_error(base_sample, scan_sample, nose, iwd),
                          "faceSurface": face_region_surface_error(base_sample, scan_sample, lm, iwd)},
                "priorNativeRatioWarp": {
                    "ratioErrorPercent": float(comparator_by_key[(sid, scan_row["capture_key"])]["ratioErrorsPercent"][old_warp_name]),
                    "noseSurface": {"symmetricChamferMeanPercentIwd": float(comparator_by_key[(sid, scan_row["capture_key"])]["surface"][old_warp_name]["symmetricChamferMeanPercentIwd"])},
                    "faceSurface": {"symmetricChamferMeanPercentIwd": float(comparator_by_key[(sid, scan_row["capture_key"])]["faceSurface"][old_warp_name]["symmetricChamferMeanPercentIwd"])}},
                "candidate": {"targetRatio": target_ratio,
                    "ratioErrorPercent": abs(measured_ratio - actual_ratio) / actual_ratio * 100,
                    "noseSurface": surface_error(sample, scan_sample, nose, iwd),
                    "faceSurface": face_region_surface_error(sample, scan_sample, lm, iwd)}})

    metric_paths = {
        "ratioErrorPercent": ("ratioErrorPercent",),
        "noseSurface": ("noseSurface", "symmetricChamferMeanPercentIwd"),
        "faceSurface": ("faceSurface", "symmetricChamferMeanPercentIwd"),
    }
    output = {"dataset": "iBUG 3dMDLab real, registered LSFM scans",
        "independentSubjects": len(ratio_by_subject), "scanRows": len(result_rows),
        "method": "Predict the alar-width/IOD ratio from a frozen 3DWF input-mesh-only model, then apply that ratio with the UVFaceFusion native-topology local alar warp.",
        "ratioSource": "3DWF-only frozen model; no 3dMDLab scans, landmarks, or ratios used for prediction or selection.",
        "warpSupportSigmaEyeWidth": sigma,
        "protocol": "The local warp support sigma is the value selected on RealDenseFace training only by the existing frozen native UVFaceFusion ratio-warp protocol. The 3dMDLab scans are used only for seven-point non-nasal surface alignment and scoring. Candidate and native UVFaceFusion use the same UV mesh as base.",
        "limitations": ["Only four independent subjects and eight expression scans.",
            "The ratio predictor was trained on 3DWF low-resolution Kinect sensor references, not registered face scans.",
            "Local alar warp can improve ratio while changing local nose shape; full face and nose surface are both reported.",
            "Surface results are custom sampled Chamfer diagnostics, not official ITWMM metrics."],
        "meanMetrics": {name: {"candidate": float(np.mean([r["candidate"][name] if name == "ratioErrorPercent" else r["candidate"][name]["symmetricChamferMeanPercentIwd"] for r in result_rows])),
                             "rawUVFaceFusion": float(np.mean([r["rawUV"][name] if name == "ratioErrorPercent" else r["rawUV"][name]["symmetricChamferMeanPercentIwd"] for r in result_rows]))}
                        for name in metric_paths},
        "candidateMinusRawUVFaceFusion": {name: compare_subject(result_rows, "candidate", "rawUV", path, 20261261 + i)
                                           for i, (name, path) in enumerate(metric_paths.items())},
        "candidateMinusPriorNativeRatioWarp": {name: compare_subject(result_rows, "candidate", "priorNativeRatioWarp", path, 20261271 + i)
                                                for i, (name, path) in enumerate(metric_paths.items())},
        "perScan": result_rows,
        "perSubjectWarp": {str(sid): {"targetRatio": ratio_by_subject[sid],
                                        "nativeRatio": float(measure(read_ply(UV_ROOT / str(sid) / "result.ply")[0], uv_anchors)[0]),
                                        "meshQuality": mesh_quality_by_subject[str(sid)],
                                        "warpAlpha": float(local_width_warp(read_ply(UV_ROOT / str(sid) / "result.ply")[0], read_ply(UV_ROOT / str(sid) / "result.ply")[1], uv_anchors, ratio_by_subject[sid], sigma)[1]),
                            "candidatePly": str(args.mesh_dir / f"subject-{sid:02d}.ply")}
                            for sid in sorted(ratio_by_subject)}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "ratioSource": str(args.transfer),
                      "meanMetrics": output["meanMetrics"],
                      "candidateMinusRawUVFaceFusion": output["candidateMinusRawUVFaceFusion"]}, indent=2))


if __name__ == "__main__":
    main()
