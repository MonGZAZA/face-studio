"""Stage six additional calibrated cameras per official train subject.

The original five images are reused byte-for-byte. Six extra camera members are
selected by yaw relative to the registered FLAME center and fetched with the
same range-aware archive protocol used by the existing preparation script.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import tarfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from prepare_realdenseface_av256_training import ranged_tar_members

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
SOURCE = DATA / "RealDenseFace-Ava256"
BASE = DATA / "realdenseface-av256-train"
OUTPUT = DATA / "realdenseface-av256-train-alt"
REVISION = json.loads((SOURCE / "training-download-manifest.json").read_text(encoding="utf-8"))["revision"]


def angle_delta(a: float, b: float) -> float:
    return (a - b + 180.0) % 360.0 - 180.0


def camera_azimuth(camera: dict, center: np.ndarray) -> float:
    rotation = np.asarray(camera["R"], dtype=float)
    translation = np.asarray(camera["t"], dtype=float)
    camera_center = -rotation.T @ translation
    direction = camera_center - center
    return math.degrees(math.atan2(direction[0], direction[2]))


def stage_one(item: tuple[dict, dict, dict]) -> dict:
    base_row, cameras, download = item
    sid = int(base_row["subject"])
    source_subject = str(base_row["source_subject"])
    frame_id = str(base_row["source_frame"])
    metadata = pd.read_parquet(SOURCE / "metadata/subjects" / f"{source_subject}.parquet")
    frame = metadata[metadata.frame_id.astype(str) == frame_id]
    if len(frame) != 24:
        raise ValueError(f"{source_subject}/{frame_id}: expected 24 views")
    registration = np.load(SOURCE / "registrations" / f"{source_subject}.npz", allow_pickle=False)
    vertices = registration["vertices_world"][int(frame.registration_row.iloc[0])].astype(float)
    entries = [(str(r.camera_id), camera_azimuth(cameras[str(r.camera_id)], vertices.mean(axis=0)))
               for r in frame.itertuples(index=False)]
    base_cameras = [str(photo["camera_id"]) for photo in base_row["photos"]]
    front = min(entries, key=lambda x: abs(angle_delta(x[1], 180.0)))[1]
    # Pick six distinct alternatives at angular locations not represented by
    # the original five. The angular rule is deterministic for every subject.
    desired = [-75.0, -55.0, -5.0, 15.0, 40.0, 70.0]
    alternatives = []
    remaining = [(cid, az) for cid, az in entries if cid not in base_cameras]
    for offset in desired:
        pick = min(remaining, key=lambda x: abs(angle_delta(x[1], front + offset)))
        alternatives.append(pick[0])
        remaining.remove(pick)
    selected = base_cameras + alternatives
    records = {str(r.camera_id): r for r in frame.itertuples(index=False)}
    requested = {str(records[cid].image_member) for cid in alternatives}
    local_tar = SOURCE / "Images" / f"{source_subject}.tar"
    if local_tar.is_file():
        found = {}
        with tarfile.open(local_tar) as archive:
            for member in requested:
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise ValueError(f"Missing {source_subject}/{member}")
                found[member] = extracted.read()
        transferred = 0
    else:
        found, transferred = ranged_tar_members(source_subject, REVISION, requested)
    capture_dir = OUTPUT / "captures" / str(sid)
    capture_dir.mkdir(parents=True, exist_ok=True)
    photos = []
    for view, camera_id in enumerate(selected):
        record = records[camera_id]
        member = str(record.image_member)
        if view < 5:
            source_path = BASE / "captures" / str(sid) / f"{view}.png"
            target = capture_dir / f"{view}.png"
            shutil.copyfile(source_path, target)
            raw_digest = hashlib.sha256(target.read_bytes()).hexdigest()
        else:
            raw = found[member]
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            target = capture_dir / f"{view}.png"
            if image is None or not cv2.imwrite(str(target), image):
                raise ValueError(f"Could not stage {source_subject}/{member}")
            raw_digest = hashlib.sha256(raw).hexdigest()
        camera = cameras[camera_id]
        photos.append({"view": view, "camera_id": camera_id, "image_member": member,
                       "sourceImageSha256": raw_digest, "stagedSha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                       "width": int(camera["width"]), "height": int(camera["height"]),
                       "intrinsics": camera["K"],
                       "extrinsics": np.column_stack((np.asarray(camera["R"], dtype=float),
                                                        np.asarray(camera["t"], dtype=float))).tolist(),
                       "bbox_xyxy": np.asarray(record.bbox_xyxy).tolist()})
    return {"subject": sid, "sourceSubject": source_subject, "sourceFrame": frame_id,
            "referenceRatio": base_row["reference"]["ratio"], "photos": photos,
            "rangedArchiveBytes": transferred}


def main() -> None:
    base = json.loads((BASE / "input-manifest.json").read_text(encoding="utf-8"))
    cameras_all = json.loads((SOURCE / "metadata/cameras.json").read_text(encoding="utf-8"))
    download = {"revision": REVISION}
    tasks = [(row, cameras_all[str(row["source_subject"])], download) for row in base["rows"]]
    rows = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(stage_one, task) for task in tasks]
        for i, future in enumerate(as_completed(futures), start=1):
            rows.append(future.result())
            if i % 10 == 0 or i == len(futures): print(f"staged {i}/{len(futures)}", flush=True)
    rows.sort(key=lambda row: row["subject"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "input-manifest.json").write_text(json.dumps({"dataset": "RealDenseFace-Ava256",
        "subject_split": "official train", "view_count": 11,
        "base_view_count": 5, "alternative_view_count": 6,
        "selection": "six deterministic non-baseline camera yaws per subject", "rows": rows}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"subjects": len(rows), "photos": len(rows) * 11,
                      "output": str(OUTPUT / "input-manifest.json")}, indent=2))


if __name__ == "__main__":
    main()
