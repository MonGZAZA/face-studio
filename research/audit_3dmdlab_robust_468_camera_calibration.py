"""Test robust outlier trimming for scan-independent 3dMDLab camera fitting."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
MESHES = DATA / "3dmdlab-face-studio-meshes.json"
LANDMARKS = DATA / "3dmdlab-face-studio-landmarks.json"
CURRENT = DATA / "3dmdlab-camera-pose-from-facestudio.json"
OUTPUT = DATA / "3dmdlab-camera-robust-468-calibration-audit.json"


def fit(obs, initial_k):
    width, height = obs[0][2:4]
    object_points = [np.ascontiguousarray(x.reshape(-1, 1, 3), dtype=np.float32) for x, _, _, _, _ in obs]
    image_points = [np.ascontiguousarray(y.reshape(-1, 1, 2), dtype=np.float32) for _, y, _, _, _ in obs]
    camera = np.asarray(initial_k, dtype=np.float64).copy()
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT |
             cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 |
             cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_K4 | cv2.CALIB_FIX_K5 |
             cv2.CALIB_FIX_K6 | cv2.CALIB_FIX_ASPECT_RATIO)
    return cv2.calibrateCamera(object_points, image_points, (width, height), camera, None,
                               flags=flags, criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 250, 1e-9))


def main() -> None:
    mesh = json.loads(MESHES.read_text(encoding="utf-8"))
    detections = json.loads(LANDMARKS.read_text(encoding="utf-8"))
    current = json.loads(CURRENT.read_text(encoding="utf-8"))
    dmap = {(int(r["subject"]), int(r["view"])): r for r in detections["rows"]}
    obs = []
    for row in mesh["rows"]:
        sid = int(row["subject"])
        points3d = np.asarray(row["geometry"]["positionsCm"], dtype=np.float32).reshape(468, 3)
        for view in range(2):
            d = dmap[(sid, view)]
            points2d = np.asarray(d["landmarks"], dtype=np.float32)[:468, :2] * [d["width"], d["height"]]
            obs.append((points3d, points2d.astype(np.float32), int(d["width"]), int(d["height"]), (sid, view)))
    thresholds = (5., 8., 12., 16., 20., 30.)
    results = []
    for threshold in thresholds:
        masks = [np.ones(468, dtype=bool) for _ in obs]
        initial_k = current["cameraModel"]["K"]
        for iteration in range(5):
            filtered = [(o[0][m], o[1][m], o[2], o[3], o[4]) for o, m in zip(obs, masks, strict=True)]
            rms, camera, distortion, rvecs, tvecs = fit(filtered, initial_k)
            new_masks = []
            all_errors, inlier_errors, rows = [], [], []
            for i, o in enumerate(obs):
                projected, _ = cv2.projectPoints(o[0], rvecs[i], tvecs[i], camera, distortion)
                errors = np.linalg.norm(projected.reshape(-1, 2) - o[1], axis=1)
                new_mask = errors <= threshold
                # Keep a minimum number of spatially distributed points.
                if int(new_mask.sum()) < 100:
                    new_mask[np.argsort(errors)[:100]] = True
                all_errors.extend(errors.tolist()); inlier_errors.extend(errors[new_mask].tolist())
                rows.append({"subject": o[4][0], "view": o[4][1], "inliers": int(new_mask.sum()),
                             "meanAllPx": float(errors.mean()), "medianAllPx": float(np.median(errors)),
                             "p90AllPx": float(np.percentile(errors, 90))})
                new_masks.append(new_mask)
            if all(np.array_equal(a, b) for a, b in zip(new_masks, masks, strict=True)):
                break
            masks = new_masks
            initial_k = camera
        results.append({"trimThresholdPx": threshold, "iterations": iteration + 1,
                        "retainedCorrespondences": int(sum(m.sum() for m in masks)),
                        "calibrationRmsOnRetained": float(rms),
                        "allPointMeanReprojectionPx": float(np.mean(all_errors)),
                        "allPointMedianReprojectionPx": float(np.median(all_errors)),
                        "allPointP90ReprojectionPx": float(np.percentile(all_errors, 90)),
                        "retainedPointMeanReprojectionPx": float(np.mean(inlier_errors)),
                        "K": camera.tolist(), "perView": rows})
    report = {"method": "iterative residual trimming of Face Studio 468 image landmarks; fixed shared intrinsics across eight views; no scan data loaded",
              "currentAll468MeanReprojectionPx": float(np.mean([v["meanReprojectionPx"] for v in current["views"]])),
              "thresholdSweep": results,
              "warning": "These are in-sample camera-calibration fits to the same eight images and Face Studio meshes. Lower residual does not prove correct camera pose or better scan reconstruction."}
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "currentMeanPx": report["currentAll468MeanReprojectionPx"],
                      "results": [{k: r[k] for k in ("trimThresholdPx", "retainedCorrespondences", "allPointMeanReprojectionPx", "allPointMedianReprojectionPx", "allPointP90ReprojectionPx", "K")} for r in results]}, indent=2))


if __name__ == "__main__":
    main()
