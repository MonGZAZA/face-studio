"""Sparse-range stage of five CAFCA mini subjects for synthetic evaluation only.

The source is the public five-subject WebDataset mini release. Only five RGB
views from one neutral scene and its fitted mesh are fetched for each subject;
the multi-gigabyte tar shards are never stored locally. Meshes are the exact
FLAME2020 face topology embedded in a larger CAFCA mesh. FLAME landmark
embeddings provide model-derived anchors, not clinical measurements.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import tarfile
import time
from pathlib import Path

import numpy as np
import requests
import mediapipe as mp

ROOT = Path(__file__).resolve().parents[1]
REVISION = "72b9437c40dc39330fc95022f1443a8e2d565292"
BASE = f"https://huggingface.co/datasets/mcbuehler/cafca-dataset/resolve/{REVISION}/data"
VIEW_SIZES = [509122560, 509491200, 509470720, 509829120, 509992960, 509245440, 508692480, 57743360]
MESH_SIZE = 188907520
VIEW_CAMERAS = tuple(f"C{index:02d}" for index in range(30))
SCAN_PATH = ROOT / "research-data/MICA/data/FLAME2020/head_template.obj"
LANDMARK_PATH = ROOT / "research-data/MICA/data/FLAME2020/landmark_embedding.npy"
OUT = ROOT / "data/external_bench/cafca_mini"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def get_range(session: requests.Session, archive: str, start: int, length: int) -> bytes:
    size = MESH_SIZE if archive.startswith("scene_mesh/") else VIEW_SIZES[int(archive.rsplit("-", 1)[1])]
    if start >= size:
        return b""
    end = min(size - 1, start + length - 1)
    url = f"{BASE}/{archive}.tar?download=true"
    last_error = None
    for attempt in range(3):
        try:
            with requests.get(url, headers={"Range": f"bytes={start}-{end}"},
                              timeout=(10, 25)) as response:
                response.raise_for_status()
                if response.status_code != 206:
                    raise RuntimeError(f"Range request returned HTTP {response.status_code} for {archive}")
                expected = f"bytes {start}-{end}/{size}"
                if response.headers.get("Content-Range") != expected:
                    raise RuntimeError(f"Unexpected Content-Range for {archive}: {response.headers.get('Content-Range')}")
                body = response.content
                if len(body) != end - start + 1:
                    raise RuntimeError(f"Short range response for {archive} at {start}")
                return body
        except (requests.RequestException, RuntimeError) as error:
            last_error = error
            if attempt < 2:
                time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Range failed after three attempts for {archive} at {start}: {last_error}")


def parse_header(block: bytes):
    if len(block) != 512 or block == bytes(512):
        return None
    try:
        stored = int(block[148:156].strip(b"\0 ") or b"0", 8)
        actual = sum(block[:148]) + 8 * 32 + sum(block[156:])
        if stored != actual:
            return None
        name = block[:100].split(b"\0", 1)[0].decode("utf-8")
        prefix = block[345:500].split(b"\0", 1)[0].decode("utf-8")
        if prefix:
            name = prefix + "/" + name
        size = int(block[124:136].strip(b"\0 ") or b"0", 8)
        kind = block[156:157]
        if kind not in (b"0", b"\0", b"x", b"g") or not name:
            return None
        return name, size, kind
    except (ValueError, UnicodeDecodeError):
        return None


def shard_map(archive: str, position: int):
    sizes = [MESH_SIZE] if archive == "scene_mesh" else VIEW_SIZES
    base = 0
    for i, size in enumerate(sizes):
        if position < base + size:
            return ("scene_mesh/shard-000000" if archive == "scene_mesh"
                    else f"views/shard-{i:06d}"), i, position - base, base, size
        base += size
    return None


def header_after(session: requests.Session, archive: str, position: int):
    mapped = shard_map(archive, position)
    while mapped is not None:
        name, index, local, base, size = mapped
        local = ((local + 511) // 512) * 512
        for length in (1 << 20, 4 << 20):
            body = get_range(session, name, local, min(length, size - local))
            for offset in range(0, len(body) - 511, 512):
                parsed = parse_header(body[offset:offset + 512])
                if parsed and parsed[2] in (b"0", b"\0"):
                    return base + local + offset, parsed[0], parsed[1]
            local += len(body)
            if local >= size:
                break
        mapped = shard_map(archive, base + size)
    return None


def header_before(session: requests.Session, archive: str, position: int):
    mapped = shard_map(archive, position)
    if mapped is None:
        position = (MESH_SIZE if archive == "scene_mesh" else sum(VIEW_SIZES)) - 1
        mapped = shard_map(archive, position)
    name, _, local, base, _ = mapped
    if local == 0:
        return header_after(session, archive, base)
    start = max(0, ((local - (1 << 20)) // 512) * 512)
    body = get_range(session, name, start, local - start + 1)
    found = None
    limit = min(local, start + len(body) - 512)
    for offset in range(0, limit - start + 1, 512):
        parsed = parse_header(body[offset:offset + 512])
        if parsed and parsed[2] in (b"0", b"\0"):
            found = (base + start + offset, parsed[0], parsed[1])
    if found is not None:
        return found
    if base > 0:
        return header_before(session, archive, base - 1)
    return None


def lower_bound_subject(session: requests.Session, archive: str, subject: str) -> int:
    total = MESH_SIZE if archive == "scene_mesh" else sum(VIEW_SIZES)
    low, high = 0, total
    iterations = 0
    while low < high:
        iterations += 1
        if iterations > 64:
            raise RuntimeError("Tar subject search did not converge")
        mid = ((low + high) // 2 // 512) * 512
        found = header_after(session, archive, mid)
        if found is None:
            low = high
            break
        position, name, size = found
        member_subject = name.split("/", 1)[0]
        if member_subject < subject:
            low = max(low + 1, position + 512 + math.ceil(size / 512) * 512)
        else:
            high = min(high, position)
        if high - low <= 512:
            break
        if high - low <= 4 << 20:
            cursor = low
            for _ in range(128):
                next_file = header_after(session, archive, cursor)
                if next_file is None:
                    break
                next_pos, next_name, next_size = next_file
                if next_name.split("/", 1)[0] >= subject:
                    if next_name.split("/", 1)[0] != subject:
                        raise RuntimeError(f"Subject {subject} boundary was skipped at {next_name}")
                    return next_pos
                cursor = next_pos + 512 + math.ceil(next_size / 512) * 512
                if cursor >= high:
                    break
        if iterations in (1, 4, 8, 12, 16, 20, 24, 32, 48):
            print(f"range-search {archive} subject={subject} iter={iterations} bounds={low}:{high} header={position} key={name}", flush=True)
    found = header_after(session, archive, low)
    if found is None or found[1].split("/", 1)[0] != subject:
        raise RuntimeError(f"Could not locate CAFCA subject {subject} in {archive}")
    return found[0]


def members_from(session: requests.Session, archive: str, start: int):
    """Yield tar members while fetching small windows and skipping payloads."""
    position = start
    total = MESH_SIZE if archive == "scene_mesh" else sum(VIEW_SIZES)
    while position < total:
        mapped = shard_map(archive, position)
        if mapped is None:
            return
        name, _, local, base, shard_size = mapped
        local = (local // 512) * 512
        window_len = min(1 << 20, shard_size - local)
        if window_len < 512:
            position = base + shard_size
            continue
        body = get_range(session, name, local, window_len)
        cursor = 0
        while cursor + 512 <= len(body):
            parsed = parse_header(body[cursor:cursor + 512])
            if parsed is None:
                position = base + shard_size
                break
            member_name, size, kind = parsed
            member_position = base + local + cursor
            cursor += 512 + math.ceil(size / 512) * 512
            position = member_position + 512 + math.ceil(size / 512) * 512
            if kind in (b"0", b"\0"):
                yield member_position, member_name, size
            if cursor + 512 > len(body):
                break


def read_member(session: requests.Session, archive: str, position: int, size: int) -> bytes:
    mapped = shard_map(archive, position)
    if mapped is None:
        raise RuntimeError("Member outside tar shards")
    name, _, local, _, shard_size = mapped
    if local + 512 + size > shard_size:
        raise RuntimeError("Member unexpectedly crosses a tar shard boundary")
    return get_range(session, name, local + 512, size)


def parse_obj(raw: bytes):
    vertices, faces = [], []
    for line in raw.decode("utf-8", errors="strict").splitlines():
        if line.startswith("v "):
            values = line.split()
            vertices.append([float(values[1]), float(values[2]), float(values[3])])
        elif line.startswith("f "):
            faces.append([int(item.split("/")[0]) - 1 for item in line.split()[1:4]])
    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def local_flame_topology():
    if not SCAN_PATH.is_file() or not LANDMARK_PATH.is_file():
        raise FileNotFoundError("Local FLAME2020 template and landmark embedding are required")
    vertices, faces = parse_obj(SCAN_PATH.read_bytes())
    if vertices.shape != (5023, 3) or faces.shape != (9976, 3):
        raise ValueError("Unexpected local FLAME2020 template shape")
    embedding = np.load(LANDMARK_PATH, allow_pickle=True).item()
    lmk_faces = embedding["full_lmk_faces_idx"][0].astype(np.int64)
    lmk_bary = embedding["full_lmk_bary_coords"][0].astype(np.float64)
    return faces, lmk_faces, lmk_bary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", type=int, default=5, choices=range(1, 6),
                        help="pilot with fewer identities while developing; final benchmark uses all five")
    parser.add_argument("--start-subject", type=int, default=0, choices=range(5),
                        help="first zero-based mini subject to stage")
    args = parser.parse_args()
    if args.start_subject + args.subjects > 5:
        parser.error("CAFCA mini release contains subjects 00000 through 00004")
    OUT.mkdir(parents=True, exist_ok=True)
    source_dir = OUT / "source"
    image_dir = source_dir / "images"
    geometry_dir = source_dir / "geometry"
    image_dir.mkdir(parents=True, exist_ok=True)
    geometry_dir.mkdir(parents=True, exist_ok=True)
    template_faces, lmk_faces, lmk_bary = local_flame_topology()
    # FLAME's full 68-point embedding uses dlib order: point 33 is the nose apex;
    # point 30 is the lower bridge and must not be labeled as the tip.
    wanted_anchor_ids = np.asarray([31, 35, 39, 42, 33, 36, 45], dtype=np.int64)
    session = requests.Session()
    manifest_path = OUT / "test_synthetic_manifest.json"
    preflight_path = OUT / "source_preflight.json"
    rows = json.loads(manifest_path.read_text(encoding="utf-8")).get("rows", []) if manifest_path.is_file() else []
    old_preflight = json.loads(preflight_path.read_text(encoding="utf-8")) if preflight_path.is_file() else {}
    source_mesh_records = old_preflight.get("meshRecords", [])
    source_image_records = old_preflight.get("imageRecords", [])
    candidate_cameras = set(VIEW_CAMERAS)
    already = {row["identity"] for row in rows}
    for number in range(args.start_subject, args.start_subject + args.subjects):
        subject = f"{number:05d}"
        if subject in already:
            continue
        scene = f"{subject}/00000_000"
        print(f"locating mesh for subject {subject}", flush=True)
        mesh_start = 0 if number == 0 else lower_bound_subject(session, "scene_mesh", subject)
        mesh_bytes = None
        for position, name, size in members_from(session, "scene_mesh", mesh_start):
            if not name.startswith(scene):
                if name.split("/", 1)[0] != subject:
                    break
                continue
            if name == f"{scene}.mesh.obj":
                mesh_bytes = read_member(session, "scene_mesh", position, size)
                break
        if mesh_bytes is None:
            raise RuntimeError(f"Missing mesh for CAFCA scene {scene}")
        vertices, source_faces = parse_obj(mesh_bytes)
        if vertices.shape != (5143, 3) or source_faces.shape != (10144, 3):
            raise ValueError(f"Unexpected source mesh topology for {scene}: {vertices.shape}, {source_faces.shape}")
        face_set = {tuple(sorted(map(int, face))) for face in source_faces if face.max() < 5023}
        template_set = {tuple(sorted(map(int, face))) for face in template_faces}
        if face_set != template_set:
            raise ValueError(f"FLAME2020 first-5023 face topology mismatch for {scene}")
        face_vertices = vertices[template_faces]
        anchors_mm = np.einsum("ki,kij->kj", lmk_bary[wanted_anchor_ids],
                               face_vertices[lmk_faces[wanted_anchor_ids]]) * 1000.0
        scan_path = geometry_dir / f"{subject}.npz"
        with scan_path.open("wb") as stream:
            np.savez_compressed(stream, vertices_mm=(vertices[:5023] * 1000.0).astype(np.float32),
                                faces=template_faces.astype(np.int32), clinical_anchors_mm=anchors_mm.astype(np.float32))
        scan_hash = hashlib.sha256(scan_path.read_bytes()).hexdigest()
        source_mesh_records.append({"subject": subject, "scene": scene, "sha256": sha(mesh_bytes),
                                    "verticesSource": 5143, "facesSource": 10144,
                                    "retainedVertices": 5023, "retainedFaces": 9976,
                                    "topologyCheck": "exact index-aligned FLAME2020 face set on first 5023 vertices"})
        print(f"mesh staged {subject}; locating views", flush=True)
        view_start = 0 if number == 0 else lower_bound_subject(session, "views/shard", subject)
        image_entries = {}
        for position, name, size in members_from(session, "views/shard", view_start):
            parts = name.split("/")
            if len(parts) != 3 or parts[0] != subject or parts[1] != "00000_000":
                if parts and parts[0] != subject:
                    break
                if len(parts) >= 2 and parts[1] != "00000_000":
                    break
                continue
            cam, suffix = parts[2].split(".", 1)
            if cam in candidate_cameras and suffix == "rgb.png":
                image_entries[cam] = (position, size)
                if len(image_entries) == len(VIEW_CAMERAS):
                    break
        if set(image_entries) != candidate_cameras:
            raise RuntimeError(f"Could not locate five camera images for {scene}: {sorted(image_entries)}")
        all_photos, all_hashes = {}, {}
        for camera in VIEW_CAMERAS:
            raw = read_member(session, "views/shard", *image_entries[camera])
            path = image_dir / f"{subject}_{camera}.png"
            path.write_bytes(raw)
            digest = sha(raw)
            all_photos[camera] = path.relative_to(OUT).as_posix()
            all_hashes[camera] = digest
            source_image_records.append({"subject": subject, "camera": camera, "archivePath": f"{scene}/{camera}.rgb.png",
                                         "bytes": len(raw), "sha256": digest, "faceLandmarks478": None})
        detector = mp.tasks.vision.FaceLandmarker.create_from_options(mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT / "public/models/face_landmarker.task")),
            running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=1))
        valid = []
        try:
            for camera in VIEW_CAMERAS:
                result = detector.detect(mp.Image.create_from_file(str(OUT / all_photos[camera])))
                count = len(result.face_landmarks[0]) if result.face_landmarks else 0
                source_image_records[-len(VIEW_CAMERAS) + int(camera[1:])]["faceLandmarks478"] = (count == 478)
                if count == 478:
                    valid.append(camera)
        finally:
            detector.close()
        if len(valid) < 5:
            raise RuntimeError(f"Only {len(valid)} of 30 CAFCA views detect 478 landmarks for subject {subject}")
        picked = [valid[round(i * (len(valid) - 1) / 4)] for i in range(5)]
        photos = [all_photos[camera] for camera in picked]
        photo_hashes = [all_hashes[camera] for camera in picked]
        rows.append({"identity": subject, "rgb": photos, "rgbSha256": photo_hashes,
                     "selectedCameras": picked, "scanNpz": scan_path.relative_to(OUT).as_posix(),
                     "scanSha256": scan_hash})
    manifest = {"dataset": "cafca_mini", "split": "test", "evaluationOnly": True,
                "viewRegime": "synthetic_perspective", "knownTrainingIdentities": [],
                "anchorProvenance": "FLAME2020 full 68-point barycentric embedding on the CAFCA VHAP-fitted FLAME mesh; model-derived pseudo-ground-truth, not clinical measurement",
                "source": {"repository": "mcbuehler/cafca-dataset", "revision": REVISION,
                           "license": "CC BY-NC-SA 4.0", "scene": "00000_000", "candidateCameras": list(VIEW_CAMERAS),
                           "cameraCalibrationWithheldFromEvaluation": True}, "rows": rows}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    preflight_path.write_text(json.dumps({"source": manifest["source"],
        "fullArchiveStoredLocally": False, "meshRecords": source_mesh_records,
        "imageRecords": source_image_records, "standardizedShape": [5023, 3],
        "standardizedFaces": [9976, 3], "landmarksPerViewExpected": 478,
        "anchorCount": 7, "anchorLandmarkIndices": wanted_anchor_ids.tolist(),
        "anchorOrder": ["alar right", "alar left", "inner eye right", "inner eye left",
        "nose tip", "outer eye right", "outer eye left"],
        "groundTruthCaveat": manifest["anchorProvenance"]}, indent=2) + "\n", encoding="utf-8")
    print(manifest_path)


if __name__ == "__main__":
    main()
