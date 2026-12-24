"""Score the train-frozen generic-DINO mesh calibration on 3dMDLab.

All parameters come from the existing RealDenseFace training-only selection.
The 3dMDLab scans are used only for anchor alignment and final metrics.
"""
from __future__ import annotations

import json
import pickle
import argparse
from pathlib import Path

import numpy as np
import trimesh

from experiment_normal_guided_image_crop_blend import eye_locked_local_shift
from score_3dmdlab_face_studio_surface import face_region_surface_error, surface_error, uniform_surface
from score_3dmdlab_surface import read_obj, transform_mesh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
BASE = DATA / "skullptor-normal-estimator" / "3dmdlab-generic-dinov2-normal-transfer.json"
CAL = DATA / "skullptor-normal-estimator" / "generic-dinov2-ratio-recalibration.json"
BLEND = DATA / "skullptor-normal-estimator" / "generic-dinov2-face-studio-mesh-blend.json"
UV = DATA / "dense-benchmark" / "3dmdlab-face-studio-surface-comparison.json"
MANIFEST = DATA / "3dmdlab-real" / "input-manifest.json"
STABLE_FS = np.asarray((33, 133, 362, 263, 61, 291, 152), dtype=np.int64)
STABLE_SCAN = np.asarray((36, 39, 42, 45, 48, 54, 8), dtype=np.int64)
RATIO_IDS = np.asarray((31, 35, 39, 42), dtype=np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--transfer", type=Path, default=BASE)
    args = ap.parse_args()
    base_path = args.transfer if args.transfer.is_absolute() else ROOT / args.transfer
    base = json.loads(base_path.read_text(encoding="utf-8"))
    cal = json.loads(CAL.read_text(encoding="utf-8"))
    blend = json.loads(BLEND.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    uv = json.loads(UV.read_text(encoding="utf-8"))
    uv_ratio = {(int(r["subject"]), r["captureKey"]): float(r["predictedRatios"]["UVFaceFusion"])
                for r in uv["rows"]}
    slope, intercept = map(float, cal["selection"]["calibrationSlopeIntercept"])
    sigma = float(cal["selection"]["selected"]["sigmaIOD"])
    fraction = float(cal["selection"]["selected"]["correctionFraction"])
    ratio_blend = float(cal["selection"]["selected"]["normalRatioBlend"])
    mesh_blend = float(blend["selection"]["selectedBlendWeight"])
    with (ROOT / "research" / "external" / "itwmm" / "evaluation" / "lsfm_lms_indexes.pkl").open("rb") as f:
        lsfm = np.asarray(pickle.load(f), dtype=np.int64)
    rows = []
    for subject_row in manifest["rows"]:
        sid = int(subject_row["subject"])
        mesh_record = base["predictedMeshes"][str(sid)]
        normal_mesh = np.asarray(mesh_record["refinedCm"], dtype=np.float64)
        fs_mesh = np.asarray(mesh_record["baselineCm"], dtype=np.float64)
        faces = np.asarray(mesh_record["faces"], dtype=np.int64)
        raw_ratio = float(np.linalg.norm(normal_mesh[129]-normal_mesh[358]) /
                          np.linalg.norm(normal_mesh[133]-normal_mesh[362]))
        calibrated = slope * raw_ratio + intercept
        for scan_row in subject_row["reference_scans"]:
            uv_value = uv_ratio[(sid, scan_row["capture_key"])]
            target_ratio = raw_ratio + fraction * (ratio_blend * calibrated + (1-ratio_blend)*uv_value - raw_ratio)
            corrected = eye_locked_local_shift(normal_mesh * 10., target_ratio, sigma) / 10.
            candidate = (1-mesh_blend) * fs_mesh + mesh_blend * corrected
            scan_path = DATA / "3dmdlab-real" / scan_row["scan"]
            scan_vertices = read_obj(scan_path)
            scan_mesh = trimesh.load(scan_path, force="mesh", process=False)
            scan_marks = scan_vertices[lsfm]
            target_anchors = scan_marks[STABLE_SCAN]
            ratios = scan_marks[RATIO_IDS]
            iwd = float(np.linalg.norm(ratios[2]-ratios[3]))
            nose = ratios[:2].mean(axis=0)
            baseline_aligned = transform_mesh(fs_mesh, fs_mesh[STABLE_FS], target_anchors)
            candidate_aligned = transform_mesh(candidate, candidate[STABLE_FS], target_anchors)
            target = uniform_surface(np.asarray(scan_mesh.vertices), np.asarray(scan_mesh.faces), 7182+sid)
            baseline_sample = uniform_surface(baseline_aligned, faces, 20261222+sid)
            candidate_sample = uniform_surface(candidate_aligned, faces, 20261222+sid)
            reference_ratio = float(scan_row["ratio"])
            cand_ratio = float(np.linalg.norm(candidate[129]-candidate[358]) /
                               np.linalg.norm(candidate[133]-candidate[362]))
            v0 = fs_mesh * 10.
            v1 = candidate * 10.
            tri0, tri1 = v0[faces], v1[faces]
            cross0 = np.cross(tri0[:, 1]-tri0[:, 0], tri0[:, 2]-tri0[:, 0])
            cross1 = np.cross(tri1[:, 1]-tri1[:, 0], tri1[:, 2]-tri1[:, 0])
            area_ratio = (cross1 * cross0).sum(1) / np.maximum((cross0 * cross0).sum(1), 1e-14)
            mesh_quality = {"nonfiniteVertices": int((~np.isfinite(v1)).any(1).sum()),
                "degenerateTriangles": int((np.linalg.norm(cross1, axis=1) < 1e-12).sum()),
                "orientationFlips": int((area_ratio <= 0).sum()),
                "areaRatioOutsideRange": int(((area_ratio < .1) | (area_ratio > 10.)).sum()),
                "minimumAreaRatio": float(area_ratio.min()), "maximumAreaRatio": float(area_ratio.max())}
            rows.append({"subject": sid, "captureKey": scan_row["capture_key"],
                "rawNormalRatio": raw_ratio, "uvFaceFusionRatio": uv_value,
                "frozenCalibratedTargetRatio": target_ratio, "candidateMeshRatio": cand_ratio,
                "referenceRatio": reference_ratio,
                "ratioApeFaceStudioPercent": abs(float(np.linalg.norm(fs_mesh[129]-fs_mesh[358]) /
                    np.linalg.norm(fs_mesh[133]-fs_mesh[362]))/reference_ratio-1)*100,
                "ratioApeCandidatePercent": abs(cand_ratio/reference_ratio-1)*100,
                "candidateMeshQuality": mesh_quality,
                "faceStudio": {"surface": surface_error(baseline_sample, target, nose, iwd),
                               "faceSurface": face_region_surface_error(baseline_sample, target, scan_marks, iwd)},
                "candidate": {"surface": surface_error(candidate_sample, target, nose, iwd),
                              "faceSurface": face_region_surface_error(candidate_sample, target, scan_marks, iwd)}})
    summaries = {}
    for key in ("surface", "faceSurface"):
        per = {}
        for sid in sorted({r["subject"] for r in rows}):
            rr = [r for r in rows if r["subject"] == sid]
            per[sid] = {m: float(np.mean([r[m][key]["symmetricChamferMeanPercentIwd"] for r in rr]))
                        for m in ("faceStudio", "candidate")}
        delta = np.asarray([per[s]["candidate"]-per[s]["faceStudio"] for s in per])
        draws = np.random.default_rng(20281222).choice(delta, (50000, len(delta)), replace=True).mean(1)
        summaries[key] = {"perSubject": per, "candidateMinusFaceStudioMean": float(delta.mean()),
                          "subjectDeltas": delta.tolist(), "bootstrap95": [float(x) for x in np.quantile(draws,[.025,.975])],
                          "subjectsImproved": int((delta<0).sum())}
    ratio_delta = np.asarray([r["ratioApeCandidatePercent"]-r["ratioApeFaceStudioPercent"] for r in rows])
    per_ratio = [np.mean([r["ratioApeCandidatePercent"] for r in rows if r["subject"]==sid])-
                 np.mean([r["ratioApeFaceStudioPercent"] for r in rows if r["subject"]==sid])
                 for sid in sorted({r["subject"] for r in rows})]
    brng = np.random.default_rng(20281223).choice(np.asarray(per_ratio), (50000, len(per_ratio)), replace=True).mean(1)
    summaries["ratio"] = {"faceStudioMeanApePercent": float(np.mean([r["ratioApeFaceStudioPercent"] for r in rows])),
                          "candidateMeanApePercent": float(np.mean([r["ratioApeCandidatePercent"] for r in rows])),
                          "candidateMinusFaceStudioMeanPp": float(np.mean(per_ratio)),
                          "subjectDeltas": [float(x) for x in per_ratio],
                          "bootstrap95": [float(x) for x in np.quantile(brng,[.025,.975])],
                          "subjectsImproved": int((np.asarray(per_ratio)<0).sum())}
    output = {"method": "RealDenseFace-train-frozen affine ratio calibration plus UVFaceFusion ratio blend, eye-locked RBF correction and train-selected 0.85 mesh blend",
              "trainingOnlyParameters": {"ratioSlope": slope, "ratioIntercept": intercept, "sigmaIOD": sigma,
                 "correctionFraction": fraction, "normalRatioBlend": ratio_blend, "meshBlendWeight": mesh_blend},
              "scanUse": "3dMDLab scans used only for the established seven-anchor alignment and final metrics; no parameter selected here",
              "independentSubjects": 4, "rows": rows, "summary": summaries,
              "meshQuality": {key: sum(r["candidateMeshQuality"][key] for r in rows)
                              for key in ("nonfiniteVertices", "degenerateTriangles", "orientationFlips", "areaRatioOutsideRange")}}
    suffix = "-face-scale" if "face-scale" in base_path.stem else ""
    out = DATA / "skullptor-normal-estimator" / f"3dmdlab-generic-dinov2-calibrated-transfer-score{suffix}.json"
    out.write_text(json.dumps(output, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "summary": summaries}, indent=2))


if __name__ == "__main__":
    main()
