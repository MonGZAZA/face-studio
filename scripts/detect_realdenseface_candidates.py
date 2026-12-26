"""Run the staged Face Studio MediaPipe model on every calibrated validation image."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mediapipe as mp

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "research-data" / "realdenseface-av256-validation-24" / "input-manifest.json"
MODEL = ROOT / "public" / "models" / "face_landmarker.task"
DEFAULT_OUT = ROOT / "artifacts" / "paper_studies" / "realdenseface_candidate_landmarks.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-faces", type=int, default=3)
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=args.max_faces,
        output_facial_transformation_matrixes=True,
    )
    rows = []
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
        for row in manifest["rows"]:
            detected = []
            for photo in row["photos"]:
                image_path = MANIFEST.parent / "captures" / str(row["subject"]) / f"{photo['view']}.png"
                raw = image_path.read_bytes()
                image = mp.Image.create_from_file(str(image_path))
                result = landmarker.detect(image)
                faces = []
                for index, points in enumerate(result.face_landmarks):
                    flat = [coordinate for point in points for coordinate in (point.x, point.y, point.z)]
                    matrix = result.facial_transformation_matrixes[index].tolist() if index < len(result.facial_transformation_matrixes) else None
                    faces.append({"landmarks": flat, "transform": matrix})
                detected.append({"view": photo["view"], "cameraId": photo["camera_id"],
                                 "sha256": hashlib.sha256(raw).hexdigest(), "faces": faces})
            rows.append({"subject": row["subject"], "sourceSubject": row["sourceSubject"], "sourceFrame": row["sourceFrame"], "views": detected})
            count = sum(bool(view["faces"]) for view in detected)
            print(f"subject {row['subject']}: detected face in {count}/{len(detected)} views", flush=True)
    output = {"dataset": manifest["dataset"], "split": manifest["subject_split"],
              "model": str(MODEL.relative_to(ROOT)), "modelSha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
              "manifestSha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
              "viewsPerSubject": manifest["view_count"], "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, separators=(",", ":"))+"\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
