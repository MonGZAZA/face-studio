"""Range-extract a small FaceScape neutral subset without downloading archives.

The official Drive archives are multi-tens-of-GB ZIP files. This script reads
only their ZIP central directory and the selected neutral JPEG/params/PLY
members using HTTP Range requests. It assumes the user has obtained access
under FaceScape's non-commercial research license.
"""
from __future__ import annotations
import argparse, io, json, struct, time, zlib
from pathlib import Path
import requests

IMAGE_ARCHIVES = {
    1: "1xfJiUGDUgjBYvT0qxsCjE5_lQbNZAwYW", 21: "1-o1J-TAuLUiILh-9eZHYFqVmQ6_3Ze2M",
}
SHAPE_ARCHIVES = {
    1: "1QFlqoT4G067EPbniso-SR_BjHCKDvBRF", 21: "1cmOS8591SqtyW994iKTdq3IOeQQwRHvX",
}
BASE = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"

def get_size(fid):
    r = requests.get(BASE.format(fid), headers={"Range": "bytes=0-0"}, timeout=60)
    r.raise_for_status()
    return int(r.headers["Content-Range"].split("/")[-1])

def range_get(fid, start, end):
    expected = end - start + 1
    for attempt in range(5):
        r = requests.get(BASE.format(fid), headers={"Range": f"bytes={start}-{end}"}, timeout=180)
        if r.status_code == 206 and r.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
            if len(r.content) >= expected:
                return r.content[:expected]
        time.sleep(2 ** attempt)
    raise RuntimeError(f"short or invalid range response {fid} {start}:{end}: {r.status_code} {len(r.content)}")

def parse_zip64_extra(extra, needs):
    vals = []
    p = 0
    while p + 4 <= len(extra):
        tag, size = struct.unpack_from("<HH", extra, p); p += 4
        body = extra[p:p + size]; p += size
        if tag == 1:
            q = 0
            for need in needs:
                if need:
                    vals.append(struct.unpack_from("<Q", body, q)[0]); q += 8
                else: vals.append(None)
    return vals

def central_directory(fid):
    total = get_size(fid); n = min(16 * 1024 * 1024, total); start = total - n
    data = range_get(fid, start, total - 1)
    eocd = data.rfind(b"PK\x06\x06")
    if eocd < 0: raise RuntimeError("ZIP64 EOCD not found")
    _, _, _, _, _, _, count, _, cd_size, cd_offset = struct.unpack_from("<4sQ2H2I4Q", data, eocd)
    if cd_offset < start:
        data = range_get(fid, cd_offset, cd_offset + cd_size - 1); start = cd_offset
    else:
        data = data[cd_offset - start:cd_offset - start + cd_size]; start = cd_offset
    entries = {}
    p = 0
    for _ in range(count):
        if data[p:p + 4] != b"PK\x01\x02": break
        w = struct.unpack_from("<4s6H3I5H2I", data, p)
        fn, ex, co = w[10], w[11], w[12]
        name = data[p + 46:p + 46 + fn].decode("utf-8")
        extra = data[p + 46 + fn:p + 46 + fn + ex]
        cs, us, off = w[8], w[9], w[16]
        zvals = parse_zip64_extra(extra, [cs == 0xffffffff, us == 0xffffffff, off == 0xffffffff])
        j = 0
        if cs == 0xffffffff: cs = zvals[j]; j += 1
        if us == 0xffffffff: us = zvals[j]; j += 1
        if off == 0xffffffff: off = zvals[j]
        entries[name] = {"compressed": cs, "size": us, "offset": off, "method": w[4]}
        p += 46 + fn + ex + co
    if len(entries) != count: raise RuntimeError(f"central directory incomplete {len(entries)}/{count}")
    return entries

def extract_member(fid, meta):
    off = meta["offset"]
    head = range_get(fid, off, off + 29)
    if head[:4] != b"PK\x03\x04": raise RuntimeError("bad local ZIP header")
    _, _, _, method, _, _, _, _, _, fn, ex = struct.unpack("<4s5H3I2H", head)
    raw = range_get(fid, off + 30 + fn + ex, off + 30 + fn + ex + meta["compressed"] - 1)
    if method == 0: return raw
    if method == 8: return zlib.decompress(raw, -15)
    raise RuntimeError(f"unsupported ZIP compression {method}")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--subjects", nargs="+", type=int, default=[1,2,3,4,5]); ap.add_argument("--output", type=Path, default=Path("research-data/facescape-neutral-subset")); args = ap.parse_args()
    if min(args.subjects) not in IMAGE_ARCHIVES or min(args.subjects) != max(args.subjects) // 20 * 20 + 1:
        raise SystemExit("select subjects from one supported archive: 1..20 or 21..40")
    archive_start = min(args.subjects)
    args.output.mkdir(parents=True, exist_ok=True)
    image_archive = IMAGE_ARCHIVES[archive_start]; shape_archive = SHAPE_ARCHIVES[archive_start]
    im = central_directory(image_archive); sm = central_directory(shape_archive)
    manifest = {"dataset": "FaceScape", "expression": "1_neutral", "subjects": args.subjects, "archive_scope": "identities 1-20", "files": []}
    for sid in args.subjects:
        prefix = f"fsmview_trainset/{sid}/1_neutral/"
        selected = [n for n in im if n.startswith(prefix) and (n.endswith(".jpg") or n.endswith("params.json"))]
        if not selected: raise RuntimeError(f"no image members for subject {sid}")
        out_dir = args.output / str(sid); out_dir.mkdir(exist_ok=True)
        for name in selected:
            target = out_dir / Path(name).name; target.write_bytes(extract_member(image_archive, im[name]))
            manifest["files"].append({"subject": sid, "kind": "image", "name": name, "path": str(target), "bytes": target.stat().st_size})
        shape_name = f"fsmview_trainset/{sid}/1_neutral.ply"
        if shape_name not in sm: raise RuntimeError(f"no shape member {shape_name}")
        target = out_dir / "1_neutral.ply"; target.write_bytes(extract_member(shape_archive, sm[shape_name]))
        manifest["files"].append({"subject": sid, "kind": "shape", "name": shape_name, "path": str(target), "bytes": target.stat().st_size})
        print(sid, len(selected), target.stat().st_size)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(args.output)

if __name__ == "__main__": main()
