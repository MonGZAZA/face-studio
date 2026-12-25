"""Assemble Face Studio landmarks for Multiface's five base + three held-out views."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data" / (sys.argv[1] if len(sys.argv) > 1 else "multiface-expansion")
OUTPUT = DATA / "eight-view-landmarks.json"


def main() -> None:
    replay = {str(row["subject"]): row for row in json.loads((DATA / "face-studio-replay.json").read_text())["rows"]}
    manifest = {str(row["subject"]): row for row in json.loads((DATA / "input-manifest.json").read_text())["rows"]}
    rows = []
    options = mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(
        model_asset_path=str(ROOT / "public/models/face_landmarker.task")),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=1)
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        for sid in sorted(manifest, key=int):
            old = replay[sid]
            if "landmarks" not in old or len(old["landmarks"]) != 5:
                print(f"skip subject {sid}: base five-view landmarks unavailable")
                continue
            for view, flat in enumerate(old["landmarks"]):
                image_path = DATA / "captures" / sid / f"{view}.png"
                base_image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                rows.append({"subject": int(sid), "view": view, "detected": True,
                             "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                             "width": int(base_image.shape[1]), "height": int(base_image.shape[0]),
                             "landmarks": np.asarray(flat, dtype=float).reshape(-1, 3).tolist()})
            for extra, photo in enumerate(next(item for item in manifest.values() if str(item["subject"]) == sid)["annotation_photos"]):
                # The annotation photos are the three input-exclusive held-out
                # cameras; their staged image has the same order as this list.
                image_path = DATA / "heldout-cameras" / sid / f"{extra}.png"
                data = image_path.read_bytes()
                image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                  data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
                points = result.face_landmarks[0] if result.face_landmarks else []
                rows.append({"subject": int(sid), "view": 5 + extra, "detected": len(points) >= 468,
                             "sha256": hashlib.sha256(data).hexdigest(), "width": image.shape[1],
                             "height": image.shape[0],
                             "landmarks": [[float(p.x), float(p.y), float(p.z)] for p in points] if len(points) >= 468 else []})
    OUTPUT.write_text(json.dumps({"dataset": "Multiface expansion", "viewsPerSubject": 8,
                                  "rows": rows}, separators=(",", ":")) + "\n")
    print(json.dumps({"subjects": len(manifest), "rows": len(rows),
                      "detected": sum(row["detected"] for row in rows), "output": str(OUTPUT)}, indent=2))


if __name__ == "__main__": main()
