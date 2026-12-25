"""Run the pinned Face Studio MediaPipe landmark detector on 24-view inputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
RUN = DATA / "realdenseface-av256-validation-24"
MODEL = ROOT / "public/models/face_landmarker.task"
OUTPUT = DATA / "realdenseface-validation-24-face-studio-landmarks.json"


def main() -> None:
    manifest_path = RUN / "input-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = []
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=1,
    )
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        for subject in manifest["rows"]:
            sid = int(subject["subject"])
            for photo in subject["photos"]:
                view = int(photo["view"])
                path = RUN / "captures" / str(sid) / f"{view}.png"
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != photo["stagedSha256"]:
                    raise ValueError(f"image hash mismatch {sid}/{view}")
                image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"cannot decode {path}")
                h, w = image.shape[:2]
                result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                  data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
                detected = bool(result.face_landmarks and len(result.face_landmarks[0]) >= 468)
                detection_mode = "full_frame"
                # Highly oblique cameras can place the face below MediaPipe's
                # full-frame detector threshold. Retry using the dataset's
                # calibrated face box, then map landmarks back to full-image
                # coordinates so fusion sees the same coordinate convention.
                if not detected:
                    x0, y0, x1, y1 = map(float, photo["bbox_xyxy"])
                    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                    side = max(x1 - x0, y1 - y0) * 1.4
                    sx = max(0, int(round(cx - side / 2)))
                    sy = max(0, int(round(cy - side / 2)))
                    ex = min(w, int(round(cx + side / 2)))
                    ey = min(h, int(round(cy + side / 2)))
                    crop = image[sy:ey, sx:ex]
                    if crop.size:
                        crop_result = detector.detect(mp.Image(
                            image_format=mp.ImageFormat.SRGB,
                            data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
                        if crop_result.face_landmarks and len(crop_result.face_landmarks[0]) >= 468:
                            crop_h, crop_w = crop.shape[:2]
                            mapped = []
                            for point in crop_result.face_landmarks[0]:
                                mapped.append([(sx + point.x * crop_w) / w,
                                               (sy + point.y * crop_h) / h,
                                               point.z * crop_w / w])
                            result = None
                            landmarks = mapped
                            detected = True
                            detection_mode = "bbox_crop_1.4x"
                if detected and detection_mode == "full_frame":
                    landmarks = [[float(p.x), float(p.y), float(p.z)] for p in result.face_landmarks[0]]
                rows.append({"subject": sid, "view": view, "sha256": hashlib.sha256(data).hexdigest(),
                             "width": w, "height": h, "detected": detected,
                             "detectionMode": detection_mode,
                             "landmarks": landmarks if detected else []})
    output = {"dataset": "RealDenseFace-Ava256 validation", "viewsPerSubject": 24,
              "inputManifestSha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              "detectorModel": "Face Studio public/models/face_landmarker.task", "rows": rows}
    OUTPUT.write_text(json.dumps(output, separators=(",", ":")) + "\n", encoding="utf-8")
    groups = {}
    for row in rows:
        groups.setdefault(row["subject"], []).append(row)
    complete = [sid for sid, items in groups.items() if len(items) == 24 and all(item["detected"] for item in items)]
    print(json.dumps({"rows": len(rows), "subjects": len(groups), "complete24ViewSubjects": len(complete),
                      "failed": {sid: [item["view"] for item in items if not item["detected"]]
                                 for sid, items in groups.items() if not all(item["detected"] for item in items)},
                      "output": str(OUTPUT)}, indent=2))


if __name__ == "__main__":
    main()
