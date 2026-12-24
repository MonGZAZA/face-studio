"""Audit 3dMDLab camera calibration using its 68 image marks.

Each official 2D mark is assigned one-to-one to the closest Face Studio
468-point image landmark. Scans are not loaded. The resulting pose report is
compatible with the frozen projected-corrector transfer runner.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
MESHES = DATA / "3dmdlab-face-studio-meshes.json"
DETECTIONS = DATA / "3dmdlab-face-studio-landmarks.json"
MANIFEST = DATA / "3dmdlab-real" / "input-manifest.json"
CURRENT = DATA / "3dmdlab-camera-pose-from-facestudio.json"
OUTPUT = DATA / "3dmdlab-camera-pose-from-68-correspondence.json"
MAP_68_TO_468 = np.asarray([
    162,234,93,58,172,136,149,148,152,377,378,365,397,288,323,454,389,
    71,63,105,66,107,336,296,334,293,301,168,197,5,4,75,97,2,326,305,
    33,160,158,133,153,144,362,385,387,263,373,380,61,39,37,0,267,269,
    291,405,314,17,84,181,78,82,13,312,308,317,14,87], dtype=np.int64)


def read_pts(path: Path) -> np.ndarray:
    body = path.read_text(encoding="utf-8").split("{", 1)[1].split("}", 1)[0]
    points = np.asarray([[float(v) for v in line.split()] for line in body.splitlines() if line.strip()], dtype=np.float64)
    if points.shape != (68, 2) or not np.isfinite(points).all():
        raise ValueError(f"Expected 68 finite points: {path}")
    return points


def main() -> None:
    mesh_report = json.loads(MESHES.read_text(encoding="utf-8"))
    detector_report = json.loads(DETECTIONS.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    current = json.loads(CURRENT.read_text(encoding="utf-8"))
    detector = {(int(r["subject"]), int(r["view"])): r for r in detector_report["rows"]}
    photos = {(int(r["subject"]), int(p["view"])): p for r in manifest["rows"] for p in r["photos"]}
    meshes = {int(r["subject"]): np.asarray(r["geometry"]["positionsCm"], dtype=np.float32).reshape(468, 3)
              for r in mesh_report["rows"]}
    object_points, image_points, ids, assignment_stats = [], [], [], []
    for subject in sorted(meshes):
        for view in range(2):
            photo = photos[(subject, view)]
            source = DATA / "3dmdlab-real" / photo["source_landmarks"]
            annotation = read_pts(source)
            det = detector[(subject, view)]
            detected = np.asarray(det["landmarks"], dtype=np.float64)[:468, :2]
            detected *= [det["width"], det["height"]]
            vertex_ids = MAP_68_TO_468
            distances = np.linalg.norm(annotation - detected[vertex_ids], axis=1)
            object_points.append(np.ascontiguousarray(meshes[subject][vertex_ids].reshape(-1, 1, 3), dtype=np.float32))
            image_points.append(np.ascontiguousarray(annotation.reshape(-1, 1, 2), dtype=np.float32))
            ids.append((subject, view))
            assignment_stats.append({"subject": subject, "view": view,
                                     "medianMappedFaceStudioLandmarkPx": float(np.median(distances)),
                                     "p90MappedFaceStudioLandmarkPx": float(np.percentile(distances, 90)),
                                     "maxMappedFaceStudioLandmarkPx": float(distances.max()),
                                     "uniqueMappedVertices": int(len(np.unique(vertex_ids)))})
    width = int(detector[(1, 0)]["width"]); height = int(detector[(1, 0)]["height"])
    old_k = np.asarray(current["cameraModel"]["K"], dtype=np.float64)
    camera = old_k.copy()
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT |
             cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 |
             cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_K4 | cv2.CALIB_FIX_K5 |
             cv2.CALIB_FIX_K6 | cv2.CALIB_FIX_ASPECT_RATIO)
    rms, camera, distortion, rotations, translations = cv2.calibrateCamera(
        object_points, image_points, (width, height), camera, None, flags=flags,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 300, 1e-10))
    results, all_errors = [], []
    for i, (xyz, xy) in enumerate(zip(object_points, image_points, strict=True)):
        projected, _ = cv2.projectPoints(xyz, rotations[i], translations[i], camera, distortion)
        error = np.linalg.norm(projected.reshape(-1, 2) - xy.reshape(-1, 2), axis=1)
        all_errors.extend(error.tolist())
        rotation, _ = cv2.Rodrigues(rotations[i])
        results.append({"subject": ids[i][0], "view": ids[i][1], "R": rotation.tolist(),
                        "tCm": np.asarray(translations[i]).reshape(3).tolist(),
                        "meanReprojectionPx": float(error.mean()),
                        "medianReprojectionPx": float(np.median(error)),
                        "p90ReprojectionPx": float(np.percentile(error, 90)),
                        "landmarkCount": len(error)})
    old_errors = [v["meanReprojectionPx"] for v in current["views"]]
    report = {"method": "shared-intrinsics calibration from official iBUG 68 image annotations and approximate community 68-to-468 correspondence; no scan data loaded",
              "scanUsage": "No scan files, scan landmarks, or scan geometry read by this script.",
              "subjects": len(meshes), "views": len(results),
              "cameraModel": {"K": camera.tolist(), "distortion": distortion.reshape(-1).tolist(),
                              "fixedPrincipalPoint": True, "fixedZeroDistortion": True},
              "rmsReprojectionPx": float(rms),
              "allLandmarks": {"meanPx": float(np.mean(all_errors)), "medianPx": float(np.median(all_errors)),
                               "p90Px": float(np.percentile(all_errors, 90))},
              "comparisonTo468SelfCalibration": {"meanReprojectionPx": float(np.mean(old_errors)),
                                                  "medianReprojectionPx": float(np.median(old_errors))},
              "assignmentDiagnostics": assignment_stats, "views": results,
              "warning": "The 68-to-468 mapping is an approximate community mapping, not validated on 3dMDLab as a calibrated correspondence. This is a calibration diagnostic only; the annotations are not ordinary inference inputs."}
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "rmsReprojectionPx": float(rms),
                      "allLandmarks": report["allLandmarks"],
                      "current468MeanReprojectionPx": float(np.mean(old_errors)),
                      "mappedMedianPx": float(np.median([r["medianMappedFaceStudioLandmarkPx"] for r in assignment_stats])),
                      "K": camera.tolist()}, indent=2))


if __name__ == "__main__":
    main()
