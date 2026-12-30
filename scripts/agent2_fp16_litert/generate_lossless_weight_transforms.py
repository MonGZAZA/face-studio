"""Generate reversible FP16-weight transforms for Brotli size exploration only."""
from __future__ import annotations

import argparse
from pathlib import Path

import flatbuffers
import numpy as np

from repack_tflite_fp16 import DEFAULT_OUT, Model, TensorType, unpack


MODES = (
    "byte-planes",
    "delta16",
    "delta16-byte-planes",
    "xor16",
    "xor16-byte-planes",
    "row-delta16",
    "row-delta16-byte-planes",
)


def byte_planes(data: bytes) -> bytes:
    return data[::2] + data[1::2]


def unbyte_planes(data: bytes) -> bytes:
    half = len(data) // 2
    restored = np.empty(len(data), dtype=np.uint8)
    restored[::2] = np.frombuffer(data[:half], dtype=np.uint8)
    restored[1::2] = np.frombuffer(data[half:], dtype=np.uint8)
    return restored.tobytes()


def diff_values(values: np.ndarray, mode: str, shape: tuple[int, ...]) -> np.ndarray:
    matrix = values.reshape(shape)
    if mode.startswith("row-"):
        if matrix.ndim < 2:
            left = np.zeros_like(matrix)
            left[..., 1:] = matrix[..., :-1]
        else:
            left = np.zeros_like(matrix)
            left[..., 1:] = matrix[..., :-1]
    else:
        left = np.empty_like(matrix)
        left.flat[0] = 0
        left.flat[1:] = matrix.flat[:-1]
    if "xor16" in mode:
        transformed = matrix ^ left
    else:
        transformed = (matrix.astype(np.uint32) - left.astype(np.uint32)).astype(np.uint16)
    return transformed.reshape(-1)


def restore_values(data: bytes, mode: str, shape: tuple[int, ...]) -> bytes:
    if mode.endswith("byte-planes") or mode == "byte-planes":
        data = unbyte_planes(data)
    values = np.frombuffer(data, dtype="<u2").copy().reshape(shape)
    if mode.startswith("row-"):
        axis = -1
    else:
        values = values.reshape(-1)
        axis = 0
    if "xor16" in mode:
        restored = np.bitwise_xor.accumulate(values, axis=axis).astype("<u2", copy=False)
    elif mode == "byte-planes":
        restored = values.astype("<u2", copy=False)
    else:
        restored = np.cumsum(values.astype(np.uint32), axis=axis, dtype=np.uint32).astype("<u2")
    return restored.tobytes()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/agent2_fp16_litert/compression_transform_probe"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    source, _ = unpack(args.input)
    records = []
    for mode in MODES:
        _, model = unpack(args.input)
        seen: set[int] = set()
        changed = 0
        for subgraph in model.subgraphs:
            for tensor in subgraph.tensors:
                buffer_index = int(tensor.buffer)
                if tensor.type != TensorType.FLOAT16 or buffer_index == 0 or buffer_index in seen:
                    continue
                seen.add(buffer_index)
                buffer_data = model.buffers[buffer_index].data
                raw = bytes(buffer_data) if buffer_data is not None else b""
                if len(raw) % 2:
                    raise ValueError(f"FP16 buffer {buffer_index} has an odd byte count")
                if mode == "byte-planes":
                    transformed = byte_planes(raw)
                else:
                    shape = tuple(int(dimension) for dimension in tensor.shape)
                    values = np.frombuffer(raw, dtype="<u2").copy()
                    diff = diff_values(values, mode, shape)
                    transformed = diff.astype("<u2", copy=False).tobytes()
                    if mode.endswith("byte-planes"):
                        transformed = byte_planes(transformed)
                if len(transformed) != len(raw):
                    raise ValueError(f"transform {mode} changed buffer length")
                if restore_values(transformed, mode, tuple(int(dimension) for dimension in tensor.shape)) != raw:
                    raise ValueError(f"transform {mode} did not round-trip buffer {buffer_index}")
                model.buffers[buffer_index].data = list(transformed)
                changed += 1
        builder = flatbuffers.Builder(1024 * 1024)
        root = model.Pack(builder)
        builder.Finish(root, file_identifier=b"TFL3")
        output_path = args.out_dir / f"{mode}.tflite"
        output_path.write_bytes(bytes(builder.Output()))
        records.append({"mode": mode, "buffers": changed, "sourceBytes": len(source), "outputBytes": output_path.stat().st_size, "path": str(output_path)})
    print("\n".join(f"{item['mode']}\t{item['outputBytes']}\t{item['path']}" for item in records))


if __name__ == "__main__":
    main()
