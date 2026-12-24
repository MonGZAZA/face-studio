"""Range-fetch raw 3DWF RGB frames without downloading the 758 MB source ZIP.

The 2K archive's matching JPGs have 2D landmark overlays. This script fetches
only clean Camera1 RGB frames for the requested Marker1 subject IDs from the
official Dataverse ZIP, then writes a provenance manifest under ignored data.
"""
from __future__ import annotations

import argparse
import binascii
import concurrent.futures
import json
import re
import struct
import zlib
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "https://edatos.consorciomadrono.es/api/access/datafile/3260"
BASE = ROOT / "research-data" / "3dwf-raw" / "marker1"
DATASET = "3D Wide Faces (3DWF), doi:10.21950/UBTZOR"
LICENSE = "CC-BY-NC-SA-4.0"


def get_range(start: int, end: int) -> bytes:
    response = requests.get(URL, headers={"Range": f"bytes={start}-{end}"}, timeout=90)
    if response.status_code != 206:
        raise RuntimeError(f"Expected HTTP 206 for bytes {start}-{end}; got {response.status_code}")
    value = response.content
    if len(value) != end - start + 1:
        raise RuntimeError(f"Short range response {start}-{end}: received {len(value)} bytes")
    return value


def remote_zip_directory() -> tuple[int, dict[str, tuple[int, int, int, int, int]]]:
    response = requests.get(URL, headers={"Range": "bytes=0-0"}, timeout=30)
    if response.status_code != 206:
        raise RuntimeError(f"Expected HTTP 206 for archive-size probe; got {response.status_code}")
    content_range = response.headers.get("Content-Range", "")
    total = int(content_range.rsplit("/", 1)[1])
    start = max(0, total - 65_557)
    tail = get_range(start, total - 1)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise RuntimeError("ZIP end-of-central-directory record not found")
    record = struct.unpack_from("<4s4H2LH", tail, eocd)
    count, directory_size, directory_offset = record[4], record[5], record[6]
    central = get_range(directory_offset, directory_offset + directory_size - 1)
    entries: dict[str, tuple[int, int, int, int]] = {}
    pos = 0
    for _ in range(count):
        if central[pos:pos + 4] != b"PK\x01\x02":
            raise RuntimeError(f"Invalid central-directory signature at offset {pos}")
        values = struct.unpack_from("<4s6H3L5H2L", central, pos)
        _, _, _, _, method, _, _, crc, compressed_size, size, nlen, xlen, clen, _, _, _, local_offset = values
        name = central[pos + 46:pos + 46 + nlen].decode("utf-8")
        entries[name] = (method, compressed_size, size, local_offset, crc)
        pos += 46 + nlen + xlen + clen
    return total, entries


def fetch_member(name: str, entry: tuple[int, int, int, int, int], camera: int) -> tuple[str, int, int]:
    method, compressed_size, size, local_offset, expected_crc = entry
    header = get_range(local_offset, local_offset + 29)
    values = struct.unpack("<4s5H3L2H", header)
    signature, _, _, local_method, _, _, local_crc, local_csize, local_size, nlen, xlen = values
    if signature != b"PK\x03\x04" or local_method != method:
        raise RuntimeError(f"Invalid local ZIP header for {name}")
    if local_csize not in (0, compressed_size) or local_size not in (0, size) or local_crc not in (0, expected_crc):
        raise RuntimeError(f"ZIP local/central size or CRC mismatch for {name}")
    payload_start = local_offset + 30 + nlen + xlen
    compressed = get_range(payload_start, payload_start + compressed_size - 1)
    data = zlib.decompress(compressed, -15) if method == 8 else compressed
    if len(data) != size or (binascii.crc32(data) & 0xFFFFFFFF) != expected_crc:
        raise RuntimeError(f"Size/CRC mismatch for {name}")
    target = BASE / f"camera{camera}" / Path(name).name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return name, len(data), camera


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", default="all", help="all, or comma-separated 1-based subject IDs")
    parser.add_argument("--cameras", default="1", help="comma-separated 1-based camera IDs")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    subject_ids = list(range(1, 93)) if args.subjects == "all" else sorted({int(x) for x in args.subjects.split(",")})
    camera_ids = sorted({int(x) for x in args.cameras.split(",")})
    if not subject_ids or any(s < 1 or s > 92 for s in subject_ids) or not camera_ids or any(c not in (1, 2, 3) for c in camera_ids):
        raise ValueError("Subject IDs must be 1..92 and camera IDs must be 1..3")
    archive_size, entries = remote_zip_directory()
    members = []
    missing = []
    for camera in camera_ids:
        for subject in subject_ids:
            name = f"3DWFMarkersSource/Marker1/Camera{camera}/RGB/{subject}.jpg"
            if name not in entries:
                missing.append({"subject": subject, "camera": camera})
            else:
                members.append((name, entries[name], camera))
    if not members:
        raise RuntimeError("No requested raw RGB members were found")
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        fetched = list(pool.map(lambda item: fetch_member(*item), members))
    manifest = {
        "dataset": DATASET,
        "license": LICENSE,
        "source_archive": URL,
        "source_archive_bytes": archive_size,
        "subset": f"Marker1 / Cameras {camera_ids} / RGB; raw frames without annotation overlays",
        "subjects_requested": subject_ids,
        "cameras_requested": camera_ids,
        "subjects_fetched_by_camera": {str(camera): [int(re.search(r"/(\d+)\.jpg$", name).group(1)) for name, _, cam in fetched if cam == camera] for camera in camera_ids},
        "subjects_missing": missing,
        "bytes_fetched_uncompressed": sum(size for _, size, _ in fetched),
        "members": [{"archive_member": name, "local_file": f"{(BASE / f'camera{cam}').relative_to(ROOT)}/{Path(name).name}", "bytes": size} for name, size, cam in fetched],
        "limitations": [
            "Controlled Kinect RGB, not casual phone capture.",
            "Dataset annotations provide eye centers, nose tip, and mouth corners; no alar-width labels.",
            "Do not use annotated MarkerDataset JPGs as input because they contain landmark overlays.",
        ],
    }
    manifest_path = BASE / f"input-manifest-cameras-{'-'.join(map(str,camera_ids))}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in ("subjects_requested", "cameras_requested", "subjects_fetched_by_camera", "subjects_missing", "bytes_fetched_uncompressed")}, indent=2))
    print(f"saved {manifest_path}")


if __name__ == "__main__":
    main()
