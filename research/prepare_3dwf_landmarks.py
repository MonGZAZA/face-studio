"""Run the app's MediaPipe FaceLandmarker on raw 3DWF Marker1 RGB views."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import cv2
import mediapipe as mp


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "research-data" / "3dwf-raw" / "marker1"
MODEL = ROOT / "public" / "models" / "face_landmarker.task"
OUTPUT = ROOT / "research-data" / "3dwf-mark1-mediapipe-landmarks.json"


def main() -> None:
    paths_by_camera = {
        camera: sorted((RAW / f"camera{camera}").glob("*.jpg"), key=lambda p: int(p.stem))
        for camera in (1, 2, 3)
    }
    ids = sorted(set(int(p.stem) for paths in paths_by_camera.values() for p in paths))
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1,
    )
    rows: list[dict[str, object]] = []
    with zipfile.ZipFile(ROOT / "research-data" / "3dwf-2k.zip") as zf:
        gt_by_subject = {}
        for sid in ids:
            values = [float(x) for x in zf.read(f"3DWFMarkersDataset-2K/Marker1/{sid}-3DLandmarks.txt").decode("ascii").replace(",", " ").split()]
            if len(values) != 15:
                raise ValueError(f"Expected five 3D landmarks for subject {sid}")
            gt_by_subject[sid] = [values[i:i + 3] for i in range(0, 15, 3)]
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
        for sid in ids:
            views = []
            for camera in (1, 2, 3):
                path = RAW / f"camera{camera}" / f"{sid}.jpg"
                if not path.is_file():
                    views.append({"camera": camera, "detected": False, "reason": "missing_image"})
                    continue
                image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if image is None:
                    views.append({"camera": camera, "detected": False, "reason": "unreadable_image"})
                    continue
                h, w = image.shape[:2]
                result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
                points = result.face_landmarks[0] if result.face_landmarks else []
                views.append({
                    "camera": camera,
                    "detected": bool(points),
                    "width": int(w),
                    "height": int(h),
                    "landmarks": [[float(p.x), float(p.y), float(p.z)] for p in points],
                    "landmark_count": len(points),
                })
            rows.append({"subject": sid, "ground_truth_landmarks_3d": gt_by_subject[sid], "views": views})
    output = {
        "dataset": "3DWF Marker1 raw RGB, cameras 1-3",
        "model": str(MODEL.relative_to(ROOT)),
        "rows": rows,
        "summary": {
            "subjects": len(rows),
            "detections_by_camera": {
                str(camera): sum(bool(view["detected"]) for row in rows for view in row["views"] if view["camera"] == camera)
                for camera in (1, 2, 3)
            },
            "complete_three_view_subjects": sum(all(view["detected"] for view in row["views"]) for row in rows),
        },
    }
    OUTPUT.write_text(json.dumps(output, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps(output["summary"], indent=2))
    print(f"saved {OUTPUT}")


if __name__ == "__main__":
    main()
