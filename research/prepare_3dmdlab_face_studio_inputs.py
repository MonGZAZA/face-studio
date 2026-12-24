"""Run Face Studio's pinned MediaPipe detector on the exact 3dMDLab inputs.

This creates detector landmarks only; 3-D scan vertices are not used as model
inputs. Image paths and hashes are taken from the frozen UVFaceFusion run.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import mediapipe as mp


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
RUN = DATA / "dense-benchmark" / "uvfacefusion" / "3dmdlab-real-all"
MODEL = ROOT / "public" / "models" / "face_landmarker.task"
OUTPUT = DATA / "3dmdlab-face-studio-landmarks.json"


def main() -> None:
    inputs = json.loads((RUN / "inputs.json").read_text(encoding="utf-8"))
    manifest = json.loads((DATA / "3dmdlab-real" / "input-manifest.json").read_text(encoding="utf-8"))
    if inputs["model"] != "uvfacefusion" or inputs["view_count"] != 2 or inputs["subjects"] != [1, 2, 3, 4]:
        raise ValueError("Unexpected frozen two-view 3dMDLab baseline run")
    captures = {(int(r["subject"]), int(p["view"])): DATA / "3dmdlab-real" / p["image"]
                for r in manifest["rows"] for p in r["photos"]}
    rows = []
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=1,
    )
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        for subject, view, digest in inputs["input_images"]:
            path = captures[(int(subject), int(view))]
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Image does not match the frozen baseline input: {path}")
            image = cv2.imdecode(__import__("numpy").frombuffer(data, dtype="uint8"), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Could not decode baseline input: {path}")
            height, width = image.shape[:2]
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
            if not result.face_landmarks or len(result.face_landmarks[0]) < 468:
                raise ValueError(f"MediaPipe did not return 468 points for subject {subject}, view {view}")
            landmarks = [[float(point.x), float(point.y), float(point.z)] for point in result.face_landmarks[0][:478]]
            rows.append({"subject": int(subject), "view": int(view), "imageSha256": digest,
                         "width": width, "height": height, "landmarks": landmarks})
    output = {"dataset": "iBUG 3dMDLab real", "detector": "Face Studio public/models/face_landmarker.task",
              "inputsSha256": hashlib.sha256((RUN / "inputs.json").read_bytes()).hexdigest(),
              "scanUsage": "scan geometry is not used during landmark detection", "rows": rows}
    OUTPUT.write_text(json.dumps(output, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(rows), "subjects": len({r['subject'] for r in rows}), "output": str(OUTPUT)}, indent=2))


if __name__ == "__main__":
    main()
