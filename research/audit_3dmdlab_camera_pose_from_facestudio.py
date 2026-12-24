"""Estimate 3dMDLab camera poses from FaceStudio meshes and 2D landmarks only.

No registered scan geometry is loaded. A single camera model is self-calibrated
across the eight staged images because they come from the same 3dMD camera rig.
The report is a feasibility audit for transferring camera-conditioned normal
refinement, not a 3dMDLab reconstruction result.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
MESHES = DATA / "3dmdlab-face-studio-meshes.json"
LANDMARKS = DATA / "3dmdlab-face-studio-landmarks.json"
MANIFEST = DATA / "3dmdlab-real" / "input-manifest.json"
OUTPUT = DATA / "3dmdlab-camera-pose-from-facestudio.json"


def main() -> None:
    mesh_report = json.loads(MESHES.read_text(encoding="utf-8"))
    detector_report = json.loads(LANDMARKS.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    detector = {(int(row["subject"]), int(row["view"])): row for row in detector_report["rows"]}
    photos = {(int(row["subject"]), int(photo["view"])): photo
              for row in manifest["rows"] for photo in row["photos"]}

    object_points, image_points, ids = [], [], []
    for row in mesh_report["rows"]:
        subject = int(row["subject"])
        points3d = np.asarray(row["geometry"]["positionsCm"], dtype=np.float32).reshape(468, 3)
        for view in range(2):
            entry = detector[(subject, view)]
            digest = hashlib.sha256((DATA / "3dmdlab-real" / photos[(subject, view)]["image"]).read_bytes()).hexdigest()
            if digest != entry["imageSha256"]:
                raise ValueError(f"Input image hash mismatch for subject {subject} view {view}")
            pixels = np.asarray(entry["landmarks"], dtype=np.float32)[:468, :2]
            pixels *= np.asarray([entry["width"], entry["height"]], dtype=np.float32)
            object_points.append(np.ascontiguousarray(points3d.reshape(-1, 1, 3), dtype=np.float32))
            image_points.append(np.ascontiguousarray(pixels.reshape(-1, 1, 2), dtype=np.float32))
            ids.append((subject, view))

    width, height = int(detector[(1, 0)]["width"]), int(detector[(1, 0)]["height"])
    initial_focal = 2.5 * width
    camera = np.asarray([[initial_focal, 0, width / 2], [0, initial_focal, height / 2], [0, 0, 1]], dtype=np.float64)
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT |
             cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 |
             cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_K4 | cv2.CALIB_FIX_K5 |
             cv2.CALIB_FIX_K6 | cv2.CALIB_FIX_ASPECT_RATIO)
    rms, camera, distortion, rotations, translations = cv2.calibrateCamera(
        object_points, image_points, (width, height), camera, None, flags=flags,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 200, 1e-9))

    results = []
    all_errors = []
    for index, (points3d, pixels) in enumerate(zip(object_points, image_points)):
        projected, _ = cv2.projectPoints(points3d, rotations[index], translations[index], camera, distortion)
        error = np.linalg.norm(projected.reshape(-1, 2) - pixels.reshape(-1, 2), axis=1)
        all_errors.extend(error.tolist())
        rotation, _ = cv2.Rodrigues(rotations[index])
        results.append({"subject": ids[index][0], "view": ids[index][1],
                        "R": rotation.tolist(), "tCm": np.asarray(translations[index]).reshape(3).tolist(),
                        "meanReprojectionPx": float(error.mean()),
                        "medianReprojectionPx": float(np.median(error)),
                        "p90ReprojectionPx": float(np.percentile(error, 90)),
                        "landmarkCount": len(error)})
    report = {
        "method": "shared-intrinsics OpenCV calibration from FaceStudio 468-point meshes and FaceStudio 2D landmarks only",
        "scanUsage": "No scan files, scan landmarks, or scan geometry read by this script.",
        "subjects": len(mesh_report["rows"]), "views": len(results),
        "cameraModel": {"K": camera.tolist(), "distortion": distortion.reshape(-1).tolist(),
                         "fixedPrincipalPoint": True, "fixedZeroDistortion": True},
        "rmsReprojectionPx": float(rms),
        "allLandmarks": {"meanPx": float(np.mean(all_errors)), "medianPx": float(np.median(all_errors)),
                         "p90Px": float(np.percentile(all_errors, 90))},
        "views": results,
        "warning": "Dataset-level camera self-calibration uses all eight external images and their FaceStudio reconstructions. It is an external-capture feasibility check, not a single-user calibrated-camera protocol.",
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "subjects": report["subjects"], "views": report["views"],
                      "K": camera.tolist(), "rmsReprojectionPx": float(rms),
                      "allLandmarks": report["allLandmarks"]}, indent=2))


if __name__ == "__main__":
    main()
