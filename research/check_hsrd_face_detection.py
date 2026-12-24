"""Check whether a sparse HSRD camera subset is usable by Face Studio's detector."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("research-data/hsrd100-subset-v3"))
    parser.add_argument("--model", type=Path, default=Path("public/models/face_landmarker.task"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
    )
    rows = []
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        for path in sorted(args.input.glob("*.jpg")):
            image = cv2.imread(str(path))
            if image is None:
                rows.append({"file": str(path), "detected": False, "error": "cannot read image"})
                continue
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            points = result.face_landmarks[0] if result.face_landmarks else []
            rows.append({
                "file": str(path),
                "width": int(image.shape[1]),
                "height": int(image.shape[0]),
                "detected": bool(points),
                "landmark_count": len(points),
                "bbox_norm": [
                    min((p.x for p in points), default=0),
                    min((p.y for p in points), default=0),
                    max((p.x for p in points), default=0),
                    max((p.y for p in points), default=0),
                ],
                "endpoint_norm": {
                    str(index): [points[index].x, points[index].y]
                    for index in (129, 358, 133, 362)
                    if len(points) > index
                },
            })
    payload = {"rows": rows, "detected": sum(row["detected"] for row in rows)}
    text = json.dumps(payload, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
