"""Stage selected neutral AST-Face public meshes and 84-point annotations via HTTP ranges."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import zlib
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

ROOT = Path(__file__).resolve().parents[1]
NODE = "xk4f6"
FILE_ID = "69a18a0e46bb4144b8e2c38f"
GUID = "ym24q"
ARCHIVE_BYTES = 1_468_196_926
ARCHIVE_SHA256 = "b6b10aa3bd1563dca81188cb4125c67eae912112a0c2ba65200e75c7acdb6a9a"
TAIL_BYTES = 1024 * 1024
OUT = ROOT / "data/external_bench/ast_face/source/public_sample"


def ranged(start, end):
    response = requests.get(
        f"https://osf.io/download/{GUID}/",
        headers={"Range": f"bytes={start}-{end}"}, timeout=(30, 120),
    )
    response.raise_for_status()
    expected = end - start + 1
    if response.status_code != 206 or len(response.content) != expected:
        raise RuntimeError(f"Unexpected HTTP range result for {start}-{end}")
    if response.headers.get("Content-Range") != f"bytes {start}-{end}/{ARCHIVE_BYTES}":
        raise RuntimeError("OSF range metadata does not match the pinned archive")
    return response.content


def member_bytes(info, zip_tail, tail_start):
    absolute = tail_start + info.header_offset
    if absolute < 0:
        raise RuntimeError("Invalid AST-Face ZIP member offset")
    # The requested prefix covers the local header and the largest expected
    # local extra field; the compressed payload is fetched in the same request.
    end = min(absolute + 128 * 1024 + info.compress_size - 1, ARCHIVE_BYTES - 1)
    payload = ranged(absolute, end)
    if len(payload) < 30:
        raise RuntimeError("Truncated ZIP local header")
    signature, _, flags, method, _, _, _, _, _, name_len, extra_len = struct.unpack_from(
        "<IHHHHHIIIHH", payload, 0
    )
    if signature != 0x04034B50 or flags & 1 or method != info.compress_type:
        raise RuntimeError("Unsupported or mismatched ZIP local header")
    data_start = 30 + name_len + extra_len
    compressed = payload[data_start:data_start + info.compress_size]
    if len(compressed) != info.compress_size:
        # Retry with the precise expected local payload boundary if an unusual
        # archive local header exceeded the conservative prefix.
        end = absolute + data_start + info.compress_size - 1
        payload = ranged(absolute, end)
        compressed = payload[data_start:data_start + info.compress_size]
    if method == zipfile.ZIP_DEFLATED:
        content = zlib.decompress(compressed, -15)
    elif method == zipfile.ZIP_STORED:
        content = compressed
    else:
        raise RuntimeError(f"Unsupported AST-Face compression method {method}")
    if len(content) != info.file_size or zlib.crc32(content) & 0xFFFFFFFF != info.CRC:
        raise RuntimeError(f"CRC or size mismatch for {info.filename}")
    return content


def mesh_counts(content):
    vertices = faces = 0
    for line in content.splitlines():
        if line.startswith(b"v "):
            vertices += 1
        elif line.startswith(b"f "):
            faces += 1
    return vertices, faces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identities", nargs="+", help="default: all 98 public anonymized identities")
    args = parser.parse_args()
    identities = args.identities or [f"ast{i:03d}" for i in range(1, 99)]
    if len(set(identities)) != len(identities) or any(
        len(x) != 6 or not x.startswith("ast") or not x[3:].isdigit() or not 1 <= int(x[3:]) <= 98
        for x in identities
    ):
        parser.error("identities must be distinct AST-Face ids ast001 through ast098")

    api = requests.get(f"https://api.osf.io/v2/files/{FILE_ID}/", timeout=30)
    api.raise_for_status()
    attrs = api.json()["data"]["attributes"]
    if attrs["size"] != ARCHIVE_BYTES or attrs["extra"]["hashes"]["sha256"] != ARCHIVE_SHA256:
        raise RuntimeError("OSF archive metadata changed from the pinned public file")

    tail_start = ARCHIVE_BYTES - TAIL_BYTES
    tail = ranged(tail_start, ARCHIVE_BYTES - 1)
    archive_index = zipfile.ZipFile(__import__("io").BytesIO(tail))

    def stage_identity(identity):
        wanted = {
            f"ASTFace_Public/{identity}/Standardized Meshes/{identity}_au0.obj": "neutral_mesh.obj",
            f"ASTFace_Public/{identity}/landmarks/{identity}_au0.txt": "landmarks_84.txt",
        }
        directory = OUT / identity
        directory.mkdir(parents=True, exist_ok=True)
        files = {}
        for remote_name, local_name in wanted.items():
            info = archive_index.getinfo(remote_name)
            content = member_bytes(info, tail, tail_start)
            destination = directory / local_name
            destination.write_bytes(content)
            files[local_name] = {
                "sourceMember": remote_name,
                "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        vertices, triangles = mesh_counts((directory / "neutral_mesh.obj").read_bytes())
        return {"identity": identity, "vertices": vertices, "triangles": triangles, "files": files}

    staged = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(stage_identity, identity): identity for identity in identities}
        for future in as_completed(futures):
            record = future.result()
            staged.append(record)
            print(f"staged {record['identity']}: {record['vertices']} vertices, "
                  f"{record['triangles']} triangles ({len(staged)}/{len(identities)})", flush=True)
    staged.sort(key=lambda row: row["identity"])

    manifest = {
        "dataset": "AST-Face public anonymized tier",
        "osfNode": NODE,
        "osfFileId": FILE_ID,
        "sourceArchiveBytes": ARCHIVE_BYTES,
        "sourceArchiveSha256": ARCHIVE_SHA256,
        "evaluationOnly": True,
        "accessTier": "public anonymized standardized meshes and 84-point landmarks; excludes controlled RGB and textures",
        "stagedNeutralSubjects": staged,
        "identityOverlapStatus": "cross-dataset identity overlap cannot be established from anonymized AST-Face IDs",
    }
    (OUT / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(OUT / "source_manifest.json")


if __name__ == "__main__":
    main()
