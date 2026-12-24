"""Stage one fixed five-view, scan-referenced case for every Ava-256 train identity."""
from __future__ import annotations

import argparse
import io
import hashlib
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import requests

from prepare_realdenseface_av256_sample import choose_views, transfer_anchors


def validate_endpoint_order(points: np.ndarray, photo_records: list[dict], subject: str) -> None:
    """Reject an atlas transfer that reverses inner-eye and alar projection order."""
    points = np.asarray(points, dtype=float)
    if points.shape != (4, 3) or not np.isfinite(points).all():
        raise ValueError(f"{subject}: invalid transferred endpoint coordinates")
    for photo in photo_records:
        extrinsics = np.asarray(photo["extrinsics"], dtype=float)
        intrinsics = np.asarray(photo["intrinsics"], dtype=float)
        camera_points = points @ extrinsics[:, :3].T + extrinsics[:, 3]
        if np.any(camera_points[:, 2] <= 0) or not np.isfinite(camera_points).all():
            raise ValueError(f"{subject}/{photo['camera_id']}: endpoint is behind camera")
        image_y = intrinsics[1, 1] * camera_points[:, 1] / camera_points[:, 2] + intrinsics[1, 2]
        margin = float(image_y[:2].mean() - image_y[2:].mean())
        if margin <= 0:
            raise ValueError(f"{subject}/{photo['camera_id']}: inner-eye midpoint is not above alar midpoint")


def ranged_tar_members(subject: str, revision: str, requested: set[str]) -> tuple[dict[str, bytes], int]:
    """Read requested first-frame JPEGs from an uncompressed tar via byte ranges."""
    url = ("https://huggingface.co/datasets/LinzhouLi/RealDenseFace-Ava256/resolve/"
           f"{revision}/Images/{subject}.tar")
    found: dict[str, bytes] = {}
    transferred = 0
    for size in (2, 4, 8, 16, 32, 64, 128):
        response = requests.get(url, headers={"Range": f"bytes=0-{size * 1024 * 1024 - 1}"}, timeout=(30, 180))
        if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith("bytes 0-"):
            raise RuntimeError(f"Server did not honor range request for {subject}: {response.status_code}")
        transferred = len(response.content)
        found = {}
        try:
            with tarfile.open(fileobj=io.BytesIO(response.content), mode="r:") as archive:
                for member in archive:
                    if member.name in requested:
                        extracted = archive.extractfile(member)
                        if extracted is None:
                            raise ValueError(f"Could not extract tar member {subject}/{member.name}")
                        found[member.name] = extracted.read()
                        if found.keys() >= requested:
                            return found, transferred
        except (tarfile.ReadError, EOFError):
            pass
    raise ValueError(f"Could not find all selected camera images for {subject}: {sorted(requested - found.keys())}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("research-data"))
    parser.add_argument("--output", type=Path, default=Path("research-data/realdenseface-av256-train"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    root = args.data / "RealDenseFace-Ava256"
    download = json.loads((root / "training-download-manifest.json").read_text(encoding="utf-8"))
    if download.get("split") != "train" or len(download.get("downloaded_subjects", [])) != 243:
        raise ValueError("Expected all 243 official training subjects; validation subjects are not training data")
    train_subjects = (root / "splits/train_subjects.txt").read_text(encoding="utf-8").splitlines()
    validation_subjects = set((root / "splits/validation_subjects.txt").read_text(encoding="utf-8").splitlines())
    if set(train_subjects) & validation_subjects or set(train_subjects) != set(download["downloaded_subjects"]):
        raise ValueError("Downloaded subjects do not match the official disjoint training split")
    cameras = json.loads((root / "metadata/cameras.json").read_text(encoding="utf-8"))
    output_captures = args.output / "captures"
    output_captures.mkdir(parents=True, exist_ok=True)
    def stage_subject(pair):
        numeric_id, subject = pair
        meta_path = root / "metadata/subjects" / f"{subject}.parquet"
        registration_path = root / "registrations" / f"{subject}.npz"
        if not all(path.is_file() for path in (meta_path, registration_path)):
            raise FileNotFoundError(f"Missing downloaded training asset for {subject}")
        metadata = pd.read_parquet(meta_path)
        frame_id = str(metadata.frame_id.iloc[0])
        frame = metadata[metadata.frame_id.astype(str) == frame_id]
        if len(frame) != 24:
            raise ValueError(f"{subject}/{frame_id}: expected 24 registered camera views, got {len(frame)}")
        registration = np.load(registration_path, allow_pickle=False)
        registration_row = int(frame.registration_row.iloc[0])
        vertices = np.asarray(registration["vertices_world"][registration_row], dtype=np.float64)
        view_ids = choose_views(frame, cameras[subject], vertices, (-40.0, -20.0, 0.0, 30.0, 50.0))
        capture_dir = output_captures / str(numeric_id)
        capture_dir.mkdir(parents=True, exist_ok=True)
        photo_records = []
        image_hashes = []
        selected_records = [frame[frame.camera_id.astype(str) == str(camera_id)].iloc[0] for camera_id in view_ids]
        requested = {str(record.image_member) for record in selected_records}
        member_bytes, ranged_bytes = ranged_tar_members(subject, download["revision"], requested)
        for view, (camera_id, record) in enumerate(zip(view_ids, selected_records, strict=True)):
            member = str(record.image_member)
            raw = member_bytes[member]
            expected = str(record.image_sha256)
            digest = hashlib.sha256(raw).hexdigest()
            if digest != expected:
                raise ValueError(f"Image hash mismatch for {subject}/{member}: {digest} != {expected}")
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            target = capture_dir / f"{view}.png"
            if image is None or not cv2.imwrite(str(target), image):
                raise IOError(f"Could not stage {subject}/{member}")
            image_hashes.append(hashlib.sha256(target.read_bytes()).hexdigest())
            camera = cameras[subject][str(camera_id)]
            extrinsics = np.column_stack((np.asarray(camera["R"], dtype=float), np.asarray(camera["t"], dtype=float))).tolist()
            photo_records.append({"view": view, "camera_id": str(camera_id), "image_member": member,
                                  "intrinsics": camera["K"], "extrinsics": extrinsics,
                                  "image_size": [int(camera["width"]), int(camera["height"])],
                                  "bbox_xyxy": np.asarray(record.bbox_xyxy).tolist(),
                                  "source_image_sha256": digest})
        points, anchors = transfer_anchors(vertices, args.data)
        validate_endpoint_order(points, photo_records, subject)
        nose = float(np.linalg.norm(points[0] - points[1]))
        eyes = float(np.linalg.norm(points[2] - points[3]))
        ratio = nose / eyes
        reference = {"source_subject": subject, "source_frame": frame_id, "reference_points_world": points.tolist(),
                     "nasal_width": nose, "inner_eye_distance": eyes, "ratio": ratio}
        reference_row = {**reference, "anchors": anchors, "camera_ids": view_ids}
        manifest_row = {"subject": numeric_id, "source_subject": subject, "source_frame": frame_id,
                        "photos": photo_records, "reference": {**reference, "measurements": [nose, eyes, ratio]},
                        "photo_sha256": image_hashes, "ranged_archive_bytes": ranged_bytes}
        return numeric_id, subject, frame_id, manifest_row, reference_row

    rows = []
    references = {}
    pairs = list(enumerate(sorted(train_subjects), start=1))
    completed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(stage_subject, pair) for pair in pairs]
        for future in as_completed(futures):
            numeric_id, subject, frame_id, manifest_row, reference_row = future.result()
            rows.append(manifest_row)
            references[str(numeric_id)] = reference_row
            completed += 1
            if completed % 10 == 0 or completed == len(pairs):
                print(f"staged {completed}/{len(pairs)} completed; last={subject} frame={frame_id}", flush=True)
    rows.sort(key=lambda row: row["subject"])
    if len(rows) != 243 or len(references) != 243:
        raise ValueError(f"Expected 243 staged identities, got {len(rows)}")
    manifest = {"dataset": "RealDenseFace-Ava256", "subject_split": "official train", "view_count": 5,
                "yaw_offsets_degrees": [-40, -20, 0, 30, 50], "download_revision": download["revision"],
                "rows": rows}
    (args.output / "input-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (args.output / "reference-ratios.json").write_text(json.dumps({
        "dataset": "RealDenseFace-Ava256", "subject_split": "official train", "subjects": references,
        "protocol_note": "FLAME registered scan; four UV-transferred endpoints; official validation split excluded from training.",
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} with {len(rows)} training identities", flush=True)


if __name__ == "__main__":
    main()
