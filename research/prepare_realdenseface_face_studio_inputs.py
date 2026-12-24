"""Detect Face Studio landmarks on the exact 65 RealDenseFace validation inputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
RUN = DATA / "dense-benchmark" / "uvfacefusion" / "realdenseface-av256-validation-all"
MODEL = ROOT / "public" / "models" / "face_landmarker.task"
OUTPUT = DATA / "realdenseface-face-studio-landmarks.json"


def main() -> None:
    frozen = json.loads((RUN / "inputs.json").read_text(encoding="utf-8"))
    coverage = json.loads((RUN / "coverage.json").read_text(encoding="utf-8"))
    if frozen["view_count"] != 5 or coverage["completed"] != list(range(1, 14)) or coverage["missing"]:
        raise ValueError("The 13-subject five-view baseline is incomplete")
    rows = []
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=1,
    )
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        for subject, view, expected_sha in frozen["input_images"]:
            path = RUN / "input" / f"{int(subject):03d}_{int(view)}.png"
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if digest != expected_sha:
                raise ValueError(f"Input hash mismatch for {subject}/{view}")
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Cannot decode {path}")
            h, w = image.shape[:2]
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
            detected = bool(result.face_landmarks and len(result.face_landmarks[0]) >= 468)
            rows.append({"subject": int(subject), "view": int(view), "sha256": digest, "width": w, "height": h,
                         "detected": detected,
                         "landmarks": [[float(p.x), float(p.y), float(p.z)] for p in result.face_landmarks[0]] if detected else []})
    OUTPUT.write_text(json.dumps({"dataset": "RealDenseFace-Ava256 validation", "viewsPerSubject": 5,
                                  "inputManifestSha256": hashlib.sha256((RUN / "inputs.json").read_bytes()).hexdigest(),
                                  "detectorModel": "Face Studio public/models/face_landmarker.task",
                                  "rows": rows}, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(rows), "subjects": len({r["subject"] for r in rows}), "output": str(OUTPUT)}, indent=2))


if __name__ == "__main__":
    main()
