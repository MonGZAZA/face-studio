"""Score Face Studio's 2D face landmarks on clean 3DWF Camera1 RGB frames.

The 2D labels are five landmarks stored in a 40x40 face-crop coordinate frame,
following four bounding-box values. This mapping was checked against the
published annotation overlay for subject 1. Results are a 2D detector audit,
not a 3D reconstruction or target-ratio accuracy score.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "research-data" / "3dwf-raw" / "marker1" / "camera1"
ARCHIVE = ROOT / "research-data" / "3dwf-2k.zip"
MODEL = ROOT / "public" / "models" / "face_landmarker.task"
OUTPUT = ROOT / "research-data" / "3dwf-2d-landmark-results.json"
PREFIX = "3DWFMarkersDataset-2K/Marker1/"


def summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean_px": None, "median_px": None, "p90_px": None}
    a = np.asarray(values)
    return {"mean_px": float(a.mean()), "median_px": float(np.median(a)), "p90_px": float(np.quantile(a, .9))}


def main() -> None:
    raw_paths = sorted(RAW.glob("*.jpg"), key=lambda p: int(p.stem))
    with zipfile.ZipFile(ARCHIVE) as zf:
        labels: dict[int, np.ndarray] = {}
        for path in raw_paths:
            sid = int(path.stem)
            values = np.asarray([float(x) for x in zf.read(f"{PREFIX}{sid}.txt").decode("ascii").replace(",", " ").split()])
            if values.size != 14:
                raise ValueError(f"Expected bbox plus five 2D landmarks for subject {sid}; got {values.size} values")
            x0, y0, x1, y1 = values[:4]
            points = values[4:].reshape(5, 2)
            labels[sid] = np.column_stack([x0 + points[:, 0] * ((x1 - x0) / 40), y0 + points[:, 1] * ((y1 - y0) / 40)])

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1,
    )
    rows: list[dict[str, object]] = []
    by_landmark: dict[str, list[float]] = {name: [] for name in ("left_eye_center", "right_eye_center", "nose_tip", "left_mouth", "right_mouth")}
    all_errors: list[float] = []
    eye_width_errors: list[float] = []
    names = list(by_landmark)
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
        for path in raw_paths:
            sid = int(path.stem)
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                rows.append({"subject": sid, "detected": False, "error": "cannot read image"})
                continue
            height, width = image.shape[:2]
            result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
            if not result.face_landmarks:
                rows.append({"subject": sid, "detected": False})
                continue
            mesh = result.face_landmarks[0]
            predicted = np.asarray([
                [(mesh[33].x + mesh[133].x) * width / 2, (mesh[33].y + mesh[133].y) * height / 2],
                [(mesh[362].x + mesh[263].x) * width / 2, (mesh[362].y + mesh[263].y) * height / 2],
                [mesh[1].x * width, mesh[1].y * height],
                [mesh[61].x * width, mesh[61].y * height],
                [mesh[291].x * width, mesh[291].y * height],
            ])
            # Match bilateral landmarks by image x so subject-left/right naming conventions cannot swap pairs.
            eye_order_gt = np.argsort(labels[sid][:2, 0])
            eye_order_pred = np.argsort(predicted[:2, 0])
            mouth_order_gt = np.argsort(labels[sid][3:, 0]) + 3
            mouth_order_pred = np.argsort(predicted[3:, 0]) + 3
            ordered_gt = np.vstack([labels[sid][eye_order_gt[0]], labels[sid][eye_order_gt[1]], labels[sid][2], labels[sid][mouth_order_gt[0]], labels[sid][mouth_order_gt[1]]])
            ordered_pred = np.vstack([predicted[eye_order_pred[0]], predicted[eye_order_pred[1]], predicted[2], predicted[mouth_order_pred[0]], predicted[mouth_order_pred[1]]])
            distances = np.linalg.norm(ordered_pred - ordered_gt, axis=1)
            for name, distance in zip(names, distances, strict=True):
                by_landmark[name].append(float(distance))
            all_errors.extend(distances.tolist())
            gt_eye_width = float(np.linalg.norm(ordered_gt[0] - ordered_gt[1]))
            pred_eye_width = float(np.linalg.norm(ordered_pred[0] - ordered_pred[1]))
            eye_width_errors.append(100 * abs(pred_eye_width / gt_eye_width - 1))
            rows.append({
                "subject": sid,
                "detected": True,
                "width": width,
                "height": height,
                "landmark_error_px": dict(zip(names, distances.tolist(), strict=True)),
                "eye_width_relative_error_percent": eye_width_errors[-1],
            })
    output = {
        "dataset": "3DWF Marker1 Camera1 raw RGB",
        "protocol": "MediaPipe FaceLandmarker versus five 2D dataset landmarks; detector geometry only, no 3D or alar-width/inner-eye ratio score",
        "label_mapping": "bbox x0,y0,x1,y1 then five (x,y) coordinates in a 40x40 crop; mapped back to full-image pixels",
        "subjects_requested": len(raw_paths),
        "subjects_detected": sum(bool(row["detected"]) for row in rows),
        "all_landmark_error": summary(all_errors),
        "landmark_error_by_type": {name: summary(values) for name, values in by_landmark.items()},
        "eye_width_relative_error_percent": {
            "mean": float(np.mean(eye_width_errors)) if eye_width_errors else None,
            "median": float(np.median(eye_width_errors)) if eye_width_errors else None,
            "p90": float(np.quantile(eye_width_errors, .9)) if eye_width_errors else None,
        },
        "rows": rows,
    }
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: output[key] for key in ("subjects_requested", "subjects_detected", "all_landmark_error", "landmark_error_by_type", "eye_width_relative_error_percent")}, indent=2))
    print(f"saved {OUTPUT}")


if __name__ == "__main__":
    main()
