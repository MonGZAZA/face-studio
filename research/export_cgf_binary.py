"""Export a CGF-Net v11.x JSON model export into a compact IEEE-754 Float16 binary + metadata manifest.

Shrinks `cgf-net-production.json` (~7.77 MB ASCII JSON) down to ~1.8-2.0 MB binary + small JSON metadata
while keeping critical small scalars, thresholds, and integer topology indices exact.

Usage:
    python research/export_cgf_binary.py --in artifacts/cgf_v11_2_model_export.json --out-dir public/models --name cgf-net-v11.2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

# Large dense numeric matrices that compress cleanly to IEEE-754 Float16 (~4x smaller over the wire).
# Everything else (small 1-D thresholds, indices, gate covariances, sparse lists) stays exact JSON/f32.
F16_MIN_ELEMENTS = 1024


def _is_numeric_matrix(x: Any) -> bool:
    if not isinstance(x, list) or not x:
        return False
    first = x[0]
    if isinstance(first, (int, float)):
        return True
    if isinstance(first, list):
        return _is_numeric_matrix(first)
    return False


def _shape_of(x: Any) -> list[int]:
    if not isinstance(x, list):
        return []
    if not x:
        return [0]
    return [len(x)] + _shape_of(x[0])


def _pack_tensors(obj: Any, path: str, chunks: list[bytes], manifest: dict[str, dict], offset_box: list[int], f32_paths: set[str]) -> Any:
    if isinstance(obj, dict):
        return {k: _pack_tensors(v, f"{path}.{k}" if path else k, chunks, manifest, offset_box, f32_paths) for k, v in obj.items()}
    if isinstance(obj, list):
        if _is_numeric_matrix(obj) and path not in ("triangles", "rigidIdx", "ridgeIdx", "sheetIdx", "lCotSparse", "baryReadout.tri_ids", "pnReadout.triLists"):
            try:
                arr = np.asarray(obj, dtype=np.float32)
            except ValueError:
                return [_pack_tensors(v, f"{path}[{i}]", chunks, manifest, offset_box, f32_paths) for i, v in enumerate(obj)]
            if arr.size >= F16_MIN_ELEMENTS:
                # Keep sensitive layer(s) in f32 if explicitly requested for exact parity.
                use_f32 = any(path == p or path.startswith(p + ".") for p in f32_paths)
                dtype = np.float32 if use_f32 else np.float16
                dstr = "f32" if use_f32 else "f16"
                # Align to 4 bytes for clean Float32Array views in JS.
                pad = (4 - (offset_box[0] % 4)) % 4
                if pad:
                    chunks.append(b"\x00" * pad)
                    offset_box[0] += pad
                raw = np.ascontiguousarray(arr.astype(dtype)).tobytes()
                tid = path
                manifest[tid] = {
                    "offset": offset_box[0],
                    "length": int(arr.size),
                    "shape": list(arr.shape),
                    "dtype": dstr,
                }
                chunks.append(raw)
                offset_box[0] += len(raw)
                return {"$tensor": tid}
        return [_pack_tensors(v, f"{path}[{i}]", chunks, manifest, offset_box, f32_paths) for i, v in enumerate(obj)]
    return obj


def export_binary(in_path: Path, out_dir: Path, name: str, f32_paths: set[str]) -> tuple[Path, Path]:
    src = json.loads(in_path.read_text(encoding="utf-8"))
    chunks: list[bytes] = []
    manifest: dict[str, dict] = {}
    offset_box = [0]

    meta_body = _pack_tensors(src, "", chunks, manifest, offset_box, f32_paths)
    meta_doc = {
        "binaryFormat": "cgf-bin-v1",
        "weightsFile": f"{name}.bin",
        "byteLength": offset_box[0],
        "tensors": manifest,
        "model": meta_body,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / f"{name}.meta.json"
    bin_path = out_dir / f"{name}.bin"
    meta_path.write_text(json.dumps(meta_doc, separators=(",", ":")), encoding="utf-8")
    bin_path.write_bytes(b"".join(chunks))

    in_mb = in_path.stat().st_size / (1024 * 1024)
    meta_kb = meta_path.stat().st_size / 1024
    bin_mb = bin_path.stat().st_size / (1024 * 1024)
    print(f"Exported {name}: {in_mb:.2f} MB JSON -> {bin_mb:.2f} MB .bin + {meta_kb:.1f} KB .meta.json ({len(manifest)} tensors, {(1 - (bin_mb + meta_kb/1024)/in_mb)*100:.1f}% smaller)")
    return meta_path, bin_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True)
    ap.add_argument("--out-dir", default="public/models")
    ap.add_argument("--name", required=True)
    ap.add_argument("--f32", nargs="*", default=[], help="Tensor paths to keep in float32 instead of float16")
    args = ap.parse_args()
    export_binary(Path(args.in_path), Path(args.out_dir), args.name, set(args.f32))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
