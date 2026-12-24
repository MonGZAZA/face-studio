"""List a remote HSRD ZIP central directory without downloading its payload."""
from __future__ import annotations

import argparse
import struct
import zlib
from pathlib import Path

import requests


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("--extract", nargs="*", default=[])
    parser.add_argument("--output", type=Path, default=Path("research-data/hsrd100-rcproj"))
    args = parser.parse_args()
    response = requests.head(args.url, allow_redirects=True, timeout=60)
    response.raise_for_status()
    size = int(response.headers["content-length"])
    tail_size = min(size, 8_000_000)
    tail_start = size - tail_size
    tail = requests.get(args.url, headers={"Range": f"bytes={tail_start}-{size-1}"}, timeout=120).content
    eocd = tail.rfind(bytes.fromhex("504b0506"))
    if eocd < 0:
        raise RuntimeError("missing EOCD")
    _, _, _, _, count, cd_size, cd_offset, _ = struct.unpack("<4s4H2LH", tail[eocd : eocd + 22])
    cd = requests.get(args.url, headers={"Range": f"bytes={cd_offset}-{cd_offset+cd_size-1}"}, timeout=120).content
    pos = 0
    entries = {}
    for _ in range(count):
        fields = struct.unpack("<4s6H3L5H2L", cd[pos : pos + 46])
        name_len, extra_len, comment_len = fields[10:13]
        name = cd[pos + 46 : pos + 46 + name_len].decode("utf-8", "replace")
        print(f"{fields[8]:>12} {name}")
        entries[name] = (fields[16], fields[8], fields[9], fields[4])
        pos += 46 + name_len + extra_len + comment_len
    for wanted in args.extract:
        if wanted not in entries:
            raise RuntimeError(f"member not found: {wanted}")
        local, compressed, uncompressed, method = entries[wanted]
        header = requests.get(args.url, headers={"Range": f"bytes={local}-{local+29}"}, timeout=120).content
        name_size, extra_size = struct.unpack("<HH", header[26:30])
        start = local + 30 + name_size + extra_size
        payload = requests.get(args.url, headers={"Range": f"bytes={start}-{start+compressed-1}"}, timeout=120).content
        body = payload if method == 0 else zlib.decompress(payload, -15)
        if len(body) != uncompressed:
            raise RuntimeError(f"size mismatch: {wanted}")
        args.output.mkdir(parents=True, exist_ok=True)
        target = args.output / Path(wanted).name
        target.write_bytes(body)
        print(f"extracted {target} ({len(body)} bytes)")


if __name__ == "__main__":
    main()
