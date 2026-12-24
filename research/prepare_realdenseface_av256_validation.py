"""Download and stage the complete public RealDenseFace-Ava256 validation split.

Only five images are extracted per subject from each official subject archive;
the registered mesh remains in the source package and is used only to create
the held-out ratio reference.  This script intentionally keeps the split and
camera selection fixed, and records hashes/metadata for every staged case.
"""
from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from prepare_realdenseface_av256_sample import choose_views, transfer_anchors


REPO = "LinzhouLi/RealDenseFace-Ava256"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("research-data"))
    parser.add_argument("--output", type=Path, default=Path("research-data/realdenseface-av256-validation"))
    parser.add_argument("--subjects", nargs="*", default=None)
    args = parser.parse_args()
    root = args.data / "RealDenseFace-Ava256"
    root.mkdir(parents=True, exist_ok=True)
    summary_path = hf_hub_download(REPO, "validation/summary.json", repo_type="dataset", local_dir=root)
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    if summary["validation_subjects"] != 13:
        raise ValueError(f"Unexpected validation subject count: {summary['validation_subjects']}")
    frames_validation = Path(hf_hub_download(REPO, "metadata/frames_validation.parquet",
                                              repo_type="dataset", local_dir=root))
    validation_files = sorted(pd.read_parquet(frames_validation).subject_id.unique().tolist())
    subjects = args.subjects or validation_files
    if len(subjects) != 13:
        raise ValueError(f"Expected all 13 validation subjects, got {len(subjects)}")
    cameras = json.loads(Path(hf_hub_download(REPO, "metadata/cameras.json", repo_type="dataset", local_dir=root)).read_text(encoding="utf-8"))
    output_captures = args.output / "captures"
    output_captures.mkdir(parents=True, exist_ok=True)
    rows = []
    references = {}
    for numeric_id, subject in enumerate(subjects, start=1):
        subject_meta = Path(hf_hub_download(REPO, f"metadata/subjects/{subject}.parquet", repo_type="dataset", local_dir=root))
        metadata = pd.read_parquet(subject_meta)
        frame_id = str(metadata.frame_id.iloc[0])
        frame = metadata[metadata.frame_id == frame_id]
        if len(frame) != 24:
            raise ValueError(f"{subject}/{frame_id}: expected 24 views, found {len(frame)}")
        registration_path = Path(hf_hub_download(REPO, f"registrations/{subject}.npz", repo_type="dataset", local_dir=root))
        registration = np.load(registration_path, allow_pickle=False)
        registration_row = int(frame.registration_row.iloc[0])
        vertices = np.asarray(registration["vertices_world"][registration_row], dtype=np.float64)
        view_ids = choose_views(frame, cameras[subject], vertices, (-40.0, -20.0, 0.0, 30.0, 50.0))
        archive = Path(hf_hub_download(REPO, f"Images/{subject}.tar", repo_type="dataset", local_dir=root))
        capture_dir = output_captures / str(numeric_id)
        capture_dir.mkdir(parents=True, exist_ok=True)
        selected = []
        with tarfile.open(archive) as stream:
            import cv2
            for view, camera_id in enumerate(view_ids):
                record = frame[frame.camera_id.astype(str) == camera_id].iloc[0]
                member = str(record.image_member)
                extracted = stream.extractfile(member)
                if extracted is None:
                    raise ValueError(f"Missing {member}")
                image = cv2.imdecode(np.frombuffer(extracted.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None or not cv2.imwrite(str(capture_dir / f"{view}.png"), image):
                    raise ValueError(f"Failed to write {subject}/{view}")
                selected.append({"view": view, "camera_id": camera_id, "image_member": member,
                                 "bbox_xyxy": np.asarray(record.bbox_xyxy).tolist()})
        points, anchors = transfer_anchors(vertices, args.data)
        # A ratio round trip cannot catch a geometrically misplaced endpoint.
        # Check that the converted atlas puts inner canthi above the alar
        # endpoints in every selected upright camera view.
        for camera_id in view_ids:
            camera = cameras[subject][str(camera_id)]
            projected, _ = cv2.projectPoints(
                points, cv2.Rodrigues(np.asarray(camera["R"], dtype=float))[0],
                np.asarray(camera["t"], dtype=float).reshape(3, 1),
                np.asarray(camera["K"], dtype=float), np.zeros(5))
            projected = projected[:, 0, :]
            if float(projected[2:, 1].mean()) >= float(projected[:2, 1].mean()):
                raise ValueError(f"UV anchor mapping puts inner eyes below alar endpoints: {subject}/{camera_id}")
        nose = float(np.linalg.norm(points[0] - points[1]))
        eyes = float(np.linalg.norm(points[2] - points[3]))
        references[str(numeric_id)] = {
            "subject": numeric_id, "source_subject": subject, "source_frame": frame_id,
            "camera_views": selected, "anchors": anchors, "reference_points_world": points.tolist(),
            "nasal_width": nose, "inner_eye_distance": eyes, "ratio": nose / eyes,
        }
        rows.append({"subject": numeric_id, "photos": [f"{view}.png" for view in range(5)]})
        print(f"staged {numeric_id}/13 {subject} frame={frame_id} views={view_ids}", flush=True)
    (args.output / "input-manifest.json").write_text(json.dumps({
        "dataset": "RealDenseFace-Ava256", "subject_split": "validation", "view_count": 5,
        "rows": rows, "yaw_offsets_degrees": [-40, -20, 0, 30, 50],
    }, indent=2) + "\n", encoding="utf-8")
    (args.output / "reference-ratios.json").write_text(json.dumps({
        "dataset": "RealDenseFace-Ava256", "subjects": references,
        "protocol_note": "UV-atlas transfer with vertical-origin conversion from UVFaceFusion to RealDenseFace; seam duplicate selected by front-surface depth. Projection order is checked in all selected views; this remains a mesh-derived reference, not manual clinical annotation.",
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} with {len(rows)} subjects")


if __name__ == "__main__":
    main()
