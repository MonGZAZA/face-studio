"""Run the pinned detector on the 5 baseline + 6 alternative train views."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
RUN = DATA / "realdenseface-av256-train-alt"
MODEL = ROOT / "public/models/face_landmarker.task"
OUTPUT = DATA / "realdenseface-train-alt-face-studio-landmarks.json"


def detect(detector, image, bbox):
    h, w = image.shape[:2]
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                      data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
    if result.face_landmarks and len(result.face_landmarks[0]) >= 468:
        return [[float(p.x), float(p.y), float(p.z)] for p in result.face_landmarks[0]], "full_frame"
    x0, y0, x1, y1 = map(float, bbox)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0) * 1.4
    sx, sy = max(0, int(round(cx - side / 2))), max(0, int(round(cy - side / 2)))
    ex, ey = min(w, int(round(cx + side / 2))), min(h, int(round(cy + side / 2)))
    crop = image[sy:ey, sx:ex]
    if crop.size:
        retry = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                         data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
        if retry.face_landmarks and len(retry.face_landmarks[0]) >= 468:
            ch, cw = crop.shape[:2]
            return [[(sx + p.x * cw) / w, (sy + p.y * ch) / h, p.z * cw / w]
                    for p in retry.face_landmarks[0]], "bbox_crop_1.4x"
    return [], "failed"


def main() -> None:
    manifest_path = RUN / "input-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = []
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=1)
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        for subject in manifest["rows"]:
            sid = int(subject["subject"])
            for photo in subject["photos"]:
                view = int(photo["view"])
                path = RUN / "captures" / str(sid) / f"{view}.png"
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != photo["stagedSha256"]:
                    raise ValueError(f"hash mismatch {sid}/{view}")
                image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None: raise ValueError(path)
                landmarks, mode = detect(detector, image, photo["bbox_xyxy"])
                rows.append({"subject": sid, "view": view, "sha256": hashlib.sha256(data).hexdigest(),
                             "width": image.shape[1], "height": image.shape[0], "detected": bool(landmarks),
                             "detectionMode": mode, "landmarks": landmarks})
            if sid % 25 == 0 or sid == manifest["rows"][-1]["subject"]:
                print(f"detected through subject {sid}", flush=True)
    output = {"dataset": "RealDenseFace-Ava256 official train split", "viewsPerSubject": 11,
              "inputManifestSha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              "detectorModel": "Face Studio public/models/face_landmarker.task", "rows": rows}
    OUTPUT.write_text(json.dumps(output, separators=(",", ":")) + "\n", encoding="utf-8")
    groups = {}
    for row in rows: groups.setdefault(row["subject"], []).append(row)
    complete = [sid for sid, items in groups.items() if len(items) == 11 and all(x["detected"] for x in items)]
    print(json.dumps({"rows": len(rows), "subjects": len(groups), "complete11ViewSubjects": len(complete),
                      "failedSubjects": {sid: [x["view"] for x in items if not x["detected"]]
                                         for sid, items in groups.items() if not all(x["detected"] for x in items)},
                      "output": str(OUTPUT)}, indent=2))


if __name__ == "__main__": main()
