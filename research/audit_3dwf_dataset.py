"""Audit the public 3DWF marker archive before using it as a geometry cohort.

The audit checks RGB/2D-label/PCD/3D-label pairing and measures how close the
published 3D landmarks lie to the paired sparse point cloud. It does not run a
reconstruction model or estimate the app's alar/inner-eye ratio.
"""
from __future__ import annotations

import json
import re
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "research-data" / "3dwf-2k.zip"
OUTPUT = ROOT / "research-data" / "3dwf-2k-audit.json"
PREFIX = "3DWFMarkersDataset-2K/"
IMAGE_SUFFIX = "-2DLandmakrs.jpg"


def floats(payload: bytes) -> np.ndarray:
    values = np.asarray([float(x) for x in re.findall(rb"[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?", payload)], dtype=float)
    return values


def cloud(payload: bytes) -> np.ndarray:
    text = payload.decode("ascii", errors="strict")
    body = text.split("DATA ascii", 1)[1]
    rows = [line.split() for line in body.splitlines() if line.strip()]
    return np.asarray([[float(v) for v in row[:3]] for row in rows], dtype=float)


def q(values: list[float], p: float) -> float | None:
    return float(np.quantile(values, p)) if values else None


def main() -> None:
    if not ARCHIVE.is_file():
        raise FileNotFoundError(f"Download the official 3DWF 2K archive first: {ARCHIVE}")
    by_marker: dict[str, dict[str, dict[str, str]]] = defaultdict(lambda: defaultdict(dict))
    with zipfile.ZipFile(ARCHIVE) as zf:
        for name in zf.namelist():
            if not name.startswith(PREFIX) or name.endswith("/"):
                continue
            parts = name[len(PREFIX):].split("/")
            if len(parts) != 2 or not parts[0].startswith("Marker"):
                continue
            marker, filename = parts
            if filename.endswith(IMAGE_SUFFIX):
                subject, kind = filename[:-len(IMAGE_SUFFIX)], "image_with_2d_landmarks"
            elif filename.endswith("-3DLandmarks.txt"):
                subject, kind = filename[:-len("-3DLandmarks.txt")], "landmarks_3d"
            elif filename.endswith(".pcd"):
                subject, kind = filename[:-4], "point_cloud"
            elif filename.endswith(".txt"):
                subject, kind = filename[:-4], "landmarks_2d"
            else:
                continue
            by_marker[marker][subject][kind] = name

        rows: list[dict[str, object]] = []
        all_nearest: list[float] = []
        all_3d_counts: list[int] = []
        for marker in sorted(by_marker, key=lambda x: int(x.removeprefix("Marker"))):
            subjects = by_marker[marker]
            complete = 0
            near: list[float] = []
            cloud_counts: list[int] = []
            landmark_counts: list[int] = []
            label_separations: list[dict[str, float]] = []
            invalid: list[str] = []
            for sid, entries in sorted(subjects.items(), key=lambda kv: int(kv[0])):
                required = {"image_with_2d_landmarks", "landmarks_2d", "point_cloud", "landmarks_3d"}
                if not required.issubset(entries):
                    invalid.append(f"{sid}: missing {sorted(required - set(entries))}")
                    continue
                p2 = floats(zf.read(entries["landmarks_2d"]))
                p3 = floats(zf.read(entries["landmarks_3d"]))
                xyz = p3.reshape(-1, 3) if p3.size % 3 == 0 else np.empty((0, 3))
                pts = cloud(zf.read(entries["point_cloud"]))
                if p2.size != 14 or xyz.shape != (5, 3) or pts.ndim != 2 or pts.shape[1] != 3:
                    invalid.append(f"{sid}: bad shapes 2d={p2.size}, 3d={p3.size}, cloud={pts.shape}")
                    continue
                complete += 1
                cloud_counts.append(len(pts))
                landmark_counts.append(len(xyz))
                d = np.linalg.norm(xyz[:, None, :] - pts[None, :, :], axis=2).min(axis=1)
                near.extend(d.tolist())
                all_nearest.extend(d.tolist())
                all_3d_counts.append(len(xyz))
                label_separations.append({
                    "eye_to_eye": float(np.linalg.norm(xyz[0] - xyz[1])),
                    "eye_mid_to_nose": float(np.linalg.norm((xyz[0] + xyz[1]) / 2 - xyz[2])),
                    "mouth_width": float(np.linalg.norm(xyz[3] - xyz[4])),
                })
            rows.append({
                "marker": marker,
                "subject_records": len(subjects),
                "complete_records": complete,
                "incomplete_or_invalid": invalid,
                "point_count_median": float(statistics.median(cloud_counts)) if cloud_counts else None,
                "landmark_to_cloud_nearest_distance_median": q(near, .5),
                "landmark_to_cloud_nearest_distance_p95": q(near, .95),
                "landmark_pair_distances_median": {
                    key: float(statistics.median(row[key] for row in label_separations))
                    for key in ("eye_to_eye", "eye_mid_to_nose", "mouth_width")
                } if label_separations else {},
            })
    output = {
        "dataset": "3D Wide Faces (3DWF), public MarkerDataset-2K archive",
        "archive": str(ARCHIVE.relative_to(ROOT)),
        "license": "CC-BY-NC-SA-4.0",
        "protocol": "pairing and label-to-sparse-cloud integrity audit only; no reconstruction accuracy or alar/inner-eye ratio claim",
        "markers": rows,
        "summary": {
            "complete_records_total": sum(int(row["complete_records"]) for row in rows),
            "markers_total": len(rows),
            "published_3d_landmarks_per_record": int(statistics.mode(all_3d_counts)) if all_3d_counts else None,
            "published_2d_landmarks_per_record": 5,
            "published_2d_bbox_coordinates_per_record": 4,
            "all_landmark_to_cloud_nearest_distance_median": q(all_nearest, .5),
            "all_landmark_to_cloud_nearest_distance_p95": q(all_nearest, .95),
        },
    }
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output["summary"], indent=2))
    for row in rows:
        print(row["marker"], row["complete_records"], "records; cloud points median", row["point_count_median"], "nearest median", row["landmark_to_cloud_nearest_distance_median"])
    print(f"saved {OUTPUT}")


if __name__ == "__main__":
    main()
