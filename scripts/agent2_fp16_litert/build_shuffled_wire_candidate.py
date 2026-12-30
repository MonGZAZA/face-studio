"""Build a byte-shuffled wire candidate for compression-only measurement.

The result is NOT a valid inference model: each Float16 buffer stores its low
and high byte planes separately. A client would have to unshuffle each tensor
before passing the reconstructed FlatBuffer to LiteRT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import flatbuffers
import numpy as np

from repack_tflite_fp16 import DEFAULT_OUT, Model, TensorType, unpack


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--output", type=Path, default=Path("artifacts/agent2_fp16_litert/glr_head_small_fp16_shuffled_wire.tflite"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/agent2_fp16_litert/shuffled_wire_manifest.json"))
    parser.add_argument("--mode", choices=["byte-planes", "bit-planes"], default="byte-planes")
    args = parser.parse_args()
    source, model = unpack(args.input)
    transformed: list[dict[str, int]] = []
    seen: set[int] = set()
    for sg_index, subgraph in enumerate(model.subgraphs):
        for tensor_index, tensor in enumerate(subgraph.tensors):
            buffer_index = int(tensor.buffer)
            if tensor.type != TensorType.FLOAT16 or buffer_index == 0 or buffer_index in seen:
                continue
            seen.add(buffer_index)
            raw_data = model.buffers[buffer_index].data
            raw = bytes(raw_data) if raw_data is not None else b""
            if len(raw) % 2:
                raise ValueError(f"Float16 buffer {buffer_index} has odd byte length {len(raw)}")
            if args.mode == "byte-planes":
                shuffled = raw[::2] + raw[1::2]
            else:
                usable_values = (len(raw) // 16) * 8
                values = np.frombuffer(raw[:usable_values * 2], dtype="<u2")
                planes = [np.packbits((values >> bit) & 1, bitorder="little").tobytes()
                          for bit in range(16)]
                shuffled = b"".join(planes) + raw[usable_values * 2:]
            model.buffers[buffer_index].data = list(shuffled)
            transformed.append({"subgraph": sg_index, "tensor": tensor_index,
                                "buffer": buffer_index, "bytes": len(raw)})
    builder = flatbuffers.Builder(1024 * 1024)
    root = model.Pack(builder)
    builder.Finish(root, file_identifier=b"TFL3")
    output = bytes(builder.Output())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(output)
    record = {"input": str(args.input), "inputBytes": len(source),
              "inputSha256": hashlib.sha256(source).hexdigest(),
              "output": str(args.output), "outputBytes": len(output),
              "outputSha256": hashlib.sha256(output).hexdigest(),
              "format": f"TFL3 container with FP16 buffer {args.mode}",
              "validForInferenceWithoutUnshuffle": False,
              "transformedBufferCount": len(transformed), "buffers": transformed}
    args.manifest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in record.items() if k != "buffers"}, indent=2))


if __name__ == "__main__":
    main()
