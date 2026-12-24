"""Validate an explicit NeRSemble single-view benchmark manifest.

The public benchmark page describes the evaluation protocol but archives may be
distributed through the benchmark toolkit rather than one fixed directory
layout.  This script therefore accepts an explicit CSV and never guesses
subject/image/ground-truth pairings.

CSV columns:
subject,image,pointcloud,track[,landmarks]

``track`` must be ``posed`` or ``neutral``.  ``pointcloud`` is the benchmark's
multi-view-stereo ground-truth point cloud.  Optional landmarks are preserved
as a reference for alignment, but are not required by the mesh-distance track.
The generated JSON is an input manifest only.
"""

import argparse
import csv
import json
from pathlib import Path


REQUIRED = ("subject", "image", "pointcloud", "track")
TRACKS = {"posed", "neutral"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
POINTCLOUD_SUFFIXES = {".ply", ".obj", ".xyz", ".pcd"}


def resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def prepare(root: Path, csv_path: Path, output: Path) -> dict:
    if not csv_path.exists():
        raise FileNotFoundError(f"NeRSemble manifest not found: {csv_path}")

    rows = []
    seen_pairs = set()
    subjects = set()
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing_columns = [column for column in REQUIRED if column not in (reader.fieldnames or [])]
        if missing_columns:
            raise ValueError(f"NeRSemble manifest missing columns: {', '.join(missing_columns)}")

        for line, raw in enumerate(reader, start=2):
            subject = str(raw["subject"]).strip()
            image_value = str(raw["image"]).strip()
            pointcloud_value = str(raw["pointcloud"]).strip()
            track = str(raw["track"]).strip().lower()
            if not subject or not image_value or not pointcloud_value:
                raise ValueError(f"NeRSemble manifest line {line}: subject, image and pointcloud are required")
            if track not in TRACKS:
                raise ValueError(f"NeRSemble manifest line {line}: track must be posed or neutral")

            image = resolve(root, image_value)
            pointcloud = resolve(root, pointcloud_value)
            if not image.is_file():
                raise FileNotFoundError(f"NeRSemble manifest line {line}: missing image: {image}")
            if image.suffix.lower() not in IMAGE_SUFFIXES:
                raise ValueError(f"NeRSemble manifest line {line}: unsupported image extension: {image}")
            if not pointcloud.is_file():
                raise FileNotFoundError(f"NeRSemble manifest line {line}: missing point cloud: {pointcloud}")
            if pointcloud.suffix.lower() not in POINTCLOUD_SUFFIXES:
                raise ValueError(f"NeRSemble manifest line {line}: unsupported point-cloud extension: {pointcloud}")

            pair = (subject, str(image.resolve()))
            if pair in seen_pairs:
                raise ValueError(f"NeRSemble manifest line {line}: duplicate subject/image pair")
            seen_pairs.add(pair)
            subjects.add(subject)

            row = {
                "subject": subject,
                "image": str(image.resolve()),
                "pointcloud": str(pointcloud.resolve()),
                "track": track,
            }
            landmarks_value = str(raw.get("landmarks", "")).strip()
            if landmarks_value:
                landmarks = resolve(root, landmarks_value)
                if not landmarks.is_file():
                    raise FileNotFoundError(f"NeRSemble manifest line {line}: missing landmarks: {landmarks}")
                row["landmarks"] = str(landmarks.resolve())
            rows.append(row)

    if not rows:
        raise ValueError("NeRSemble manifest contains no rows")

    result = {
        "dataset": "NeRSemble Benchmark v2 single-view 3D face reconstruction",
        "source": "NeRSemble benchmark multi-view-stereo point-cloud archive",
        "tracks": sorted({row["track"] for row in rows}),
        "subjects": sorted(subjects),
        "subject_split_required": True,
        "pointcloud_is_reference_only": True,
        "rows": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.root, args.manifest, args.output)
    print(json.dumps({"subjects": len(result["subjects"]), "rows": len(result["rows"]), "output": str(args.output)}))


if __name__ == "__main__":
    main()
