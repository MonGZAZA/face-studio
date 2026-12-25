"""Stage every calibrated camera image for the 13-subject validation split.

The existing benchmark stages five views. This companion artifact keeps the
same subjects and frame selection but extracts all 24 synchronized cameras so
alternative-five-view candidates can be evaluated without changing the data.
"""
from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
SOURCE = DATA / "RealDenseFace-Ava256"
OUTPUT = DATA / "realdenseface-av256-validation-24"


def main() -> None:
    cameras = json.loads((SOURCE / "metadata/cameras.json").read_text(encoding="utf-8"))
    references = json.loads((DATA / "realdenseface-av256-validation/reference-ratios.json").read_text(encoding="utf-8"))["subjects"]
    rows = []
    for numeric, ref in sorted(references.items(), key=lambda item: int(item[0])):
        subject = ref["source_subject"]
        metadata = pd.read_parquet(SOURCE / "metadata/subjects" / f"{subject}.parquet")
        frame_id = str(ref["source_frame"])
        frame = metadata[metadata.frame_id.astype(str) == frame_id]
        if len(frame) != 24:
            raise ValueError(f"{subject}/{frame_id}: expected 24 camera rows, got {len(frame)}")
        archive_path = SOURCE / "Images" / f"{subject}.tar"
        if not archive_path.is_file():
            raise FileNotFoundError(archive_path)
        capture_dir = OUTPUT / "captures" / str(numeric)
        capture_dir.mkdir(parents=True, exist_ok=True)
        photo_rows = []
        with tarfile.open(archive_path) as archive:
            for view, (_, record) in enumerate(frame.sort_values("camera_id").iterrows()):
                camera_id = str(record.camera_id)
                member = str(record.image_member)
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise ValueError(f"Missing {subject}/{member}")
                raw = extracted.read()
                image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                target = capture_dir / f"{view}.png"
                if image is None or not cv2.imwrite(str(target), image):
                    raise ValueError(f"Could not decode/write {subject}/{member}")
                camera = cameras[subject][camera_id]
                photo_rows.append({
                    "view": view, "camera_id": camera_id, "image_member": member,
                    "sourceImageSha256": hashlib.sha256(raw).hexdigest(),
                    "stagedSha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                    "width": int(camera["width"]), "height": int(camera["height"]),
                    "intrinsics": camera["K"],
                    "extrinsics": np.column_stack((np.asarray(camera["R"], dtype=float),
                                                     np.asarray(camera["t"], dtype=float))).tolist(),
                    "bbox_xyxy": np.asarray(record.bbox_xyxy).tolist(),
                })
        rows.append({"subject": int(numeric), "sourceSubject": subject, "sourceFrame": frame_id,
                     "referenceRatio": ref["ratio"], "photos": photo_rows})
        print(f"staged subject {numeric}: {subject} ({len(photo_rows)} views)", flush=True)
    manifest = {"dataset": "RealDenseFace-Ava256", "subject_split": "official validation",
                "view_count": 24, "rows": rows,
                "cameraOrder": "metadata/subjects frame rows sorted by numeric camera_id"}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "input-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"subjects": len(rows), "views": len(rows) * 24,
                      "output": str(OUTPUT / "input-manifest.json")}, indent=2))


if __name__ == "__main__":
    main()
