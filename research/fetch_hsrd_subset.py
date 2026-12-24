"""Extract a small HSRD-100 camera subset with HTTP range requests.

HSRD-100 publishes each pose's 112-camera photographs as a large ZIP.  This
utility downloads only selected JPEG/XMP members and never downloads the full
archive.  It is a data-access/feasibility tool, not an evaluation script.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import struct
import zlib
from pathlib import Path

import requests


BASE = "https://huggingface.co/datasets/digitalrealitylab/HSRD-100/resolve/main/"


def get_range(url: str, start: int, end: int) -> bytes:
    response = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
    response.raise_for_status()
    body = response.content
    if len(body) != end - start + 1:
        raise RuntimeError(f"short range response: expected {end-start+1}, got {len(body)}")
    return body


def central_directory(url: str) -> dict[str, tuple[int, int, int, int]]:
    # The HSRD ZIPs currently have a small central directory near EOF.  Read a
    # generous tail so this remains robust if the number of camera files grows.
    head = requests.head(url, timeout=60, allow_redirects=True)
    head.raise_for_status()
    size = int(head.headers["content-length"])
    tail_size = min(size, 8_000_000)
    tail_start = size - tail_size
    tail = get_range(url, tail_start, size - 1)
    eocd = tail.rfind(bytes.fromhex("504b0506"))
    if eocd < 0:
        raise RuntimeError("ZIP end-of-central-directory record not found")
    _, _, _, count_disk, count, cd_size, cd_offset, comment = struct.unpack(
        "<4s4H2LH", tail[eocd : eocd + 22]
    )
    if count_disk != count:
        raise RuntimeError("multi-disk ZIP is not supported")
    cd = get_range(url, cd_offset, cd_offset + cd_size - 1)
    out: dict[str, tuple[int, int, int, int]] = {}
    pos = 0
    for _ in range(count):
        if cd[pos : pos + 4] != bytes.fromhex("504b0102"):
            raise RuntimeError("invalid central-directory entry")
        fields = struct.unpack("<4s6H3L5H2L", cd[pos : pos + 46])
        # Signature, versions, flags, compression method, timestamps, CRC,
        # compressed/uncompressed sizes, name/extra/comment lengths, disk,
        # attributes, and local-header offset.
        _, _, _, _, method, _, _, _, compressed, uncompressed, name_len, extra_len, comment_len, _, _, _, local_offset = fields
        name = cd[pos + 46 : pos + 46 + name_len].decode("utf-8")
        out[name] = (local_offset, compressed, uncompressed, method)
        pos += 46 + name_len + extra_len + comment_len
    return out


def extract_member(url: str, entry: tuple[int, int, int, int]) -> bytes:
    local_offset, compressed, uncompressed, method = entry
    header = get_range(url, local_offset, local_offset + 30 - 1)
    if header[:4] != bytes.fromhex("504b0304"):
        raise RuntimeError("invalid local ZIP header")
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    start = local_offset + 30 + name_len + extra_len
    payload = get_range(url, start, start + compressed - 1)
    if method == 0:
        body = payload
    elif method == 8:
        body = zlib.decompress(payload, -15)
    else:
        raise RuntimeError(f"unsupported ZIP compression method {method}")
    if len(body) != uncompressed:
        raise RuntimeError(f"size mismatch for member: {len(body)} != {uncompressed}")
    return body


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--person", default="HSR0040")
    parser.add_argument("--pose", default="HSR0040-Body-004")
    parser.add_argument("--members", nargs="+", default=["A01", "A05", "C01", "D01", "F01"])
    parser.add_argument("--include-masks", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("research-data/hsrd100-subset"))
    args = parser.parse_args()
    archive = f"data/{args.person}/{args.pose}/source/{args.pose}-Photos.zip"
    url = BASE + archive + "?download=true"
    members = central_directory(url)
    args.output.mkdir(parents=True, exist_ok=True)
    selected = []
    xmp_by_tag: dict[str, str] = {}
    for tag in args.members:
        suffixes = (f"_{tag}.jpg", f"_{tag}.xmp")
        if args.include_masks:
            suffixes += (f"_{tag}.mask.png",)
        for suffix in suffixes:
            name = f"{args.pose}_{tag}" + suffix[len(f"_{tag}") :]
            # The expression above keeps the exact archive naming convention;
            # use a suffix search as a fallback for future naming changes.
            if name not in members:
                candidates = [key for key in members if key.endswith(f"_{tag}{suffix[len(f'_{tag}'):]}")]
                if not candidates:
                    raise RuntimeError(f"member not found for {tag}: {name}")
                name = candidates[0]
            body = extract_member(url, members[name])
            target = args.output / Path(name).name
            target.write_bytes(body)
            selected.append({"member": name, "path": str(target), "bytes": len(body)})
            if name.endswith(".xmp"):
                xmp_by_tag[tag] = body.decode("utf-8", "replace")
    camera_views = []
    for tag, xmp in xmp_by_tag.items():
        def attr(key: str) -> str | None:
            match = re.search(rf'xcr:{key}="([^"]+)"', xmp)
            return match.group(1) if match else None
        def element(key: str) -> list[float] | None:
            match = re.search(rf'<xcr:{key}>([^<]+)</xcr:{key}>', xmp)
            return [float(value) for value in match.group(1).split()] if match else None
        camera_views.append({
            "tag": tag,
            "focal_length_35mm": float(attr("FocalLength35mm")) if attr("FocalLength35mm") else None,
            "principal_point": [float(attr("PrincipalPointU")), float(attr("PrincipalPointV"))]
            if attr("PrincipalPointU") and attr("PrincipalPointV") else None,
            "rotation": element("Rotation"),
            "position": element("Position"),
            "distortion": element("DistortionCoeficients"),
        })
    (args.output / "manifest.json").write_text(
        json.dumps({"archive": archive, "members": selected, "camera_views": camera_views}, indent=2), encoding="utf-8"
    )
    print(json.dumps({"archive": archive, "selected": selected, "camera_views": camera_views}, indent=2))


if __name__ == "__main__":
    main()
