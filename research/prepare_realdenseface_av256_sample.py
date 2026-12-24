"""Stage one reproducible five-view RealDenseFace-Ava256 benchmark case.

The dataset supplies 24 calibrated cameras per frame and a registered FLAME
mesh.  This runner deliberately stages one frame and five camera views first;
it is an access/integrity pilot, not a population result.  Ratio endpoints are
transferred through the shared FLAME UV atlas used by the dense benchmark.
"""
from __future__ import annotations

import argparse
import json
import math
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from dense_ply_io import read_ply
from score_dense_benchmark import barycentric, reference_anchors


def angle_delta(a: float, b: float) -> float:
    return (a - b + 180.0) % 360.0 - 180.0


def choose_views(frame: pd.DataFrame, cameras: dict, vertices: np.ndarray,
                 target_offsets: tuple[float, ...] = (-60.0, -30.0, 0.0, 30.0, 60.0)) -> list[str]:
    center = vertices.mean(axis=0)
    entries = []
    for row in frame.itertuples(index=False):
        camera = cameras[str(row.camera_id)]
        rotation = np.asarray(camera["R"], dtype=float)
        translation = np.asarray(camera["t"], dtype=float)
        camera_center = -rotation.T @ translation
        direction = camera_center - center
        azimuth = math.degrees(math.atan2(direction[0], direction[2]))
        entries.append((str(row.camera_id), azimuth, float(np.linalg.norm(direction))))
    # The capture's frontal camera is the one nearest the negative-z direction.
    front = min(entries, key=lambda item: abs(angle_delta(item[1], 180.0)))[1]
    selected = []
    for target_offset in target_offsets:
        target = front + target_offset
        selected.append(min(entries, key=lambda item: (abs(angle_delta(item[1], target)), item[2]))[0])
    if len(set(selected)) != 5:
        raise ValueError(f"Could not select five unique views: {selected}")
    return selected


def transfer_anchors(vertices: np.ndarray, data_root: Path) -> tuple[np.ndarray, list[dict]]:
    dense_assets = np.load(data_root / "dense-weights" / "realdenseface-flame-assets.npz")
    uv_vertices = dense_assets["vertex_uvs"]
    faces = dense_assets["faces"]
    template_root = data_root / "UVFaceFusion" / "assets"
    template, template_faces = read_ply(template_root / "canonical_mesh_flame.ply")
    template_uv = np.load(template_root / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    source = reference_anchors(template, template_faces, template_uv)
    points = []
    chosen = []
    for anchor in source:
        target_uv = np.asarray(anchor["uv"], dtype=float)
        # UVFaceFusion stores v from the image top, while RealDenseFace's
        # FLAME atlas uses the opposite vertical origin. Keep u and flip v
        # when moving an anchor between these two assets.
        target_uv[1] = 1.0 - target_uv[1]
        candidate_faces, weights = barycentric(target_uv, uv_vertices[faces])
        if not len(candidate_faces):
            raise ValueError(f"UV anchor missed RealDenseFace atlas: {anchor['name']}")
        # The atlas has a seam duplicate.  The front surface is the candidate
        # with the smallest depth (z) for this capture's frontal orientation.
        candidate_points = np.einsum("ij,ijk->ik", weights, vertices[faces[candidate_faces]])
        pick = int(np.argmin(candidate_points[:, 2]))
        points.append(candidate_points[pick])
        chosen.append({"name": anchor["name"], "uv": target_uv.tolist(),
                       "face": faces[candidate_faces[pick]].tolist(),
                       "weights": weights[pick].tolist(),
                       "seam_candidates": int(len(candidate_faces))})
    return np.asarray(points), chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("research-data"))
    parser.add_argument("--subject", default="20230703--0826--ZWG600")
    parser.add_argument("--frame", default="037328")
    parser.add_argument("--yaw-offsets", nargs=5, type=float, default=(-60.0, -30.0, 0.0, 30.0, 60.0))
    parser.add_argument("--output", type=Path, default=Path("research-data/realdenseface-av256-sample"))
    args = parser.parse_args()

    root = args.data / "RealDenseFace-Ava256"
    subject_meta = pd.read_parquet(root / "metadata" / "subjects" / f"{args.subject}.parquet")
    frame = subject_meta[subject_meta.frame_id == args.frame]
    if len(frame) != 24:
        raise ValueError(f"Expected 24 camera views for frame {args.frame}, found {len(frame)}")
    cameras = json.loads((root / "metadata" / "cameras.json").read_text(encoding="utf-8"))[args.subject]
    registration = np.load(root / "registrations" / f"{args.subject}.npz", allow_pickle=False)
    row = int(frame.registration_row.iloc[0])
    vertices = np.asarray(registration["vertices_world"][row], dtype=np.float64)
    view_ids = choose_views(frame, cameras, vertices, tuple(args.yaw_offsets))
    output_captures = args.output / "captures" / "1"
    output_captures.mkdir(parents=True, exist_ok=True)
    archive = root / "Images" / f"{args.subject}.tar"
    if not archive.exists():
        raise FileNotFoundError(archive)
    selected_rows = []
    with tarfile.open(archive) as stream:
        for index, camera_id in enumerate(view_ids):
            row_data = frame[frame.camera_id.astype(str) == camera_id].iloc[0]
            member = str(row_data.image_member)
            target = output_captures / f"{index}.png"
            extracted = stream.extractfile(member)
            if extracted is None:
                raise ValueError(f"Missing archive member {member}")
            import cv2
            image = cv2.imdecode(np.frombuffer(extracted.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Could not decode {member}")
            if not cv2.imwrite(str(target), image):
                raise IOError(target)
            selected_rows.append({"view": index, "camera_id": camera_id, "image_member": member,
                                  "bbox_xyxy": np.asarray(row_data.bbox_xyxy).tolist()})

    points, anchors = transfer_anchors(vertices, args.data)
    nose = float(np.linalg.norm(points[0] - points[1]))
    eyes = float(np.linalg.norm(points[2] - points[3]))
    ratio = nose / eyes
    (args.output / "input-manifest.json").write_text(json.dumps({
        "dataset": "RealDenseFace-Ava256", "subject_split": "validation",
        "view_count": 5, "rows": [{"subject": 1, "photos": [f"{i}.png" for i in range(5)]}],
        "source_subject": args.subject, "source_frame": args.frame,
    }, indent=2) + "\n", encoding="utf-8")
    (args.output / "reference-ratios.json").write_text(json.dumps({
        "dataset": "RealDenseFace-Ava256", "subject": 1, "source_subject": args.subject,
        "source_frame": args.frame, "camera_views": selected_rows,
        "anchors": anchors, "reference_points_world": points.tolist(),
        "nasal_width": nose, "inner_eye_distance": eyes, "ratio": ratio,
        "protocol_note": "UV-atlas transfer with vertical-origin conversion from UVFaceFusion to RealDenseFace; seam duplicate selected by front-surface depth. Pilot only.",
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "views": view_ids,
                      "nasal_width": nose, "inner_eye_distance": eyes, "ratio": ratio}, indent=2))


if __name__ == "__main__":
    main()
