#!/usr/bin/env python3
"""One-shot symmetric per-channel INT8 storage repack and 10-image parity.

Weights stay INT8 in FlatBuffer constant buffers and standard CAST+MUL ops
restore FP32 before the original operators. No TensorFlow converter is used.
This is a storage/rounding experiment, not a claim of INT8 accelerator kernels.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import flatbuffers
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = ROOT / "scripts/agent2_fp16_litert"
sys.path.insert(0, str(SCRIPT_DIR / "generated_schema"))
sys.path.insert(0, str(SCRIPT_DIR))

from tflite.Model import Model, ModelT
from tflite.Tensor import TensorT
from tflite.Operator import OperatorT
from tflite.OperatorCode import OperatorCodeT
from tflite.Buffer import BufferT
from tflite.TensorType import TensorType
from tflite.BuiltinOperator import BuiltinOperator
from tflite.BuiltinOptions import BuiltinOptions
from tflite.CastOptions import CastOptionsT
from tflite.MulOptions import MulOptionsT
import parity_tflite_fp16 as parity
import repack_tflite_fp16 as fp16_repacker

OUT_DIR = ROOT / "artifacts/agent2_meaningful/m5_compression"
INT8_PATH = OUT_DIR / "glr_head_small_int8_per_channel.tflite"
RESULT_PATH = OUT_DIR / "m5_int8_parity.json"
SOURCE = parity.FP32
INT8_MAX = 127


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def opcode(model: ModelT, kind: int) -> int:
    for i, item in enumerate(model.operatorCodes):
        if item.builtinCode == kind or item.deprecatedBuiltinCode == kind:
            return i
    idx = len(model.operatorCodes)
    model.operatorCodes.append(OperatorCodeT(deprecatedBuiltinCode=kind,
        version=1, builtinCode=kind))
    return idx


def channel_axis(shape: list[int], consumers: list[tuple[int, int]]) -> int:
    """Choose each operator's output-channel axis for symmetric scales."""
    if not shape:
        raise ValueError("scalar constants are not eligible for per-channel conversion")
    if len(shape) == 1:
        return 0
    if not consumers:
        raise ValueError("large constant has no consumer")
    kinds = {kind for kind, _ in consumers}
    if kinds == {BuiltinOperator.CONV_2D}:
        return 0 if all(pos == 1 for _, pos in consumers) else 0
    if kinds == {BuiltinOperator.DEPTHWISE_CONV_2D}:
        return len(shape) - 1 if all(pos == 1 for _, pos in consumers) else 0
    if kinds == {BuiltinOperator.FULLY_CONNECTED}:
        return 0
    if kinds == {BuiltinOperator.BATCH_MATMUL}:
        return len(shape) - 1
    # Broadcast constants for ADD/MUL use their trailing feature dimension.
    if kinds <= {BuiltinOperator.ADD, BuiltinOperator.MUL}:
        return len(shape) - 1
    raise ValueError(f"unsupported large-constant consumer set: {sorted(kinds)}")


def repack() -> dict:
    start = time.perf_counter()
    source_bytes = SOURCE.read_bytes()
    if source_bytes[4:8] != b"TFL3":
        raise ValueError("source is not a TFLite FlatBuffer")
    model = ModelT.InitFromObj(Model.GetRootAsModel(source_bytes, 0))
    selected = fp16_repacker.candidates(model)
    cast_code = opcode(model, BuiltinOperator.CAST)
    mul_code = opcode(model, BuiltinOperator.MUL)
    converted = []
    uses = Counter(t.buffer for sg in model.subgraphs for t in sg.tensors)
    for sg_i, ti, bi in selected:
        sg, tensor = model.subgraphs[sg_i], model.subgraphs[sg_i].tensors[ti]
        if uses[bi] != 1:
            raise ValueError(f"shared buffer {bi} cannot be converted safely")
        shape = [int(v) for v in tensor.shape]
        consumers = []
        for op in sg.operators:
            if op.inputs is None:
                continue
            for pos, ix in enumerate(op.inputs):
                if int(ix) == ti:
                    consumers.append((int(model.operatorCodes[op.opcodeIndex].builtinCode), pos))
        axis = channel_axis(shape, consumers)
        old_data = model.buffers[bi].data
        old = b"" if old_data is None else np.asarray(old_data, dtype=np.uint8).tobytes()
        if len(old) != int(np.prod(shape)) * 4:
            raise ValueError(f"tensor {ti} buffer length disagrees with shape")
        values = np.frombuffer(old, dtype="<f4").reshape(shape)
        moved = np.moveaxis(values, axis, 0)
        flat = moved.reshape(moved.shape[0], -1)
        maxima = np.max(np.abs(flat), axis=1)
        scales = np.where(maxima > 0, maxima / INT8_MAX, 1.0).astype("<f4")
        q = np.clip(np.rint(flat / scales[:, None]), -INT8_MAX, INT8_MAX).astype("i1")
        q = np.moveaxis(q.reshape(moved.shape), 0, axis).copy()
        qbuf = len(model.buffers)
        model.buffers.append(BufferT(data=list(q.tobytes(order="C"))))
        qi = len(sg.tensors)
        sg.tensors.append(TensorT(shape=shape, type=TensorType.INT8, buffer=qbuf,
            name=(tensor.name or b"") + b"_int8_per_channel", isVariable=False,
            shapeSignature=list(tensor.shapeSignature) if tensor.shapeSignature is not None else None,
            hasRank=tensor.hasRank))
        restored_i = len(sg.tensors)
        sg.tensors.append(TensorT(shape=shape, type=TensorType.FLOAT32, buffer=0,
            name=(tensor.name or b"") + b"_int8_dequant", isVariable=False,
            shapeSignature=list(tensor.shapeSignature) if tensor.shapeSignature is not None else None,
            hasRank=tensor.hasRank))
        scale_shape = [1] * len(shape)
        scale_shape[axis] = len(scales)
        scale_buf = len(model.buffers)
        model.buffers.append(BufferT(data=list(scales.tobytes(order="C"))))
        scale_i = len(sg.tensors)
        sg.tensors.append(TensorT(shape=scale_shape, type=TensorType.FLOAT32,
            buffer=scale_buf, name=(tensor.name or b"") + b"_int8_scales",
            isVariable=False, hasRank=True))
        tensor.buffer = 0
        cast = OperatorT(opcodeIndex=cast_code, inputs=[qi], outputs=[restored_i],
            builtinOptionsType=BuiltinOptions.CastOptions,
            builtinOptions=CastOptionsT(inDataType=TensorType.INT8,
                                        outDataType=TensorType.FLOAT32))
        mul = OperatorT(opcodeIndex=mul_code, inputs=[restored_i, scale_i], outputs=[ti],
            builtinOptionsType=BuiltinOptions.MulOptions,
            builtinOptions=MulOptionsT(fusedActivationFunction=0))
        sg.operators[0:0] = [cast, mul]
        model.buffers[bi].data = []
        converted.append({"subgraph": sg_i, "tensor": ti, "shape": shape,
            "axis": axis, "channels": int(len(scales)), "bytesFp32": len(old),
            "bytesInt8": int(q.nbytes), "consumerCodes": [list(v) for v in consumers]})

    builder = flatbuffers.Builder(1024 * 1024)
    root = model.Pack(builder)
    builder.Finish(root, file_identifier=b"TFL3")
    packed = bytes(builder.Output())
    check = Model.GetRootAsModel(packed, 0)
    if check.SubgraphsLength() != len(model.subgraphs):
        raise AssertionError("subgraph count changed")
    dequant_count = sum(1 for sg in model.subgraphs for op in sg.operators
        if model.operatorCodes[op.opcodeIndex].builtinCode in
           (BuiltinOperator.CAST, BuiltinOperator.MUL))
    if dequant_count < 2 * len(converted):
        raise AssertionError("missing INT8 restore operators")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    INT8_PATH.write_bytes(packed)
    return {"startedUtc": datetime.now(timezone.utc).isoformat(),
        "sourcePath": str(SOURCE.relative_to(ROOT)), "sourceBytes": len(source_bytes),
        "sourceSha256": sha256(source_bytes), "candidatePath": str(INT8_PATH.relative_to(ROOT)),
        "candidateBytes": len(packed), "candidateSha256": sha256(packed),
        "convertedTensorCount": len(converted), "addedRestoreOperators": 2 * len(converted),
        "runtimeComputeType": "FP32 after standard INT8 CAST and per-channel MUL",
        "conversion": "symmetric per-channel, round-to-nearest, clamp [-127,127]",
        "elapsedSeconds": time.perf_counter() - start, "tensors": converted}


def evaluate() -> dict:
    # Reuse the project’s frozen, hash-checked crop procedure and FP32 comparator.
    rows = [r for r in json.loads(parity.MANIFEST.read_text(encoding="utf-8"))["rows"]
            if r.get("detected")][:10]
    if len(rows) != 10:
        raise ValueError(f"expected ten manifest-selected images, found {len(rows)}")
    a, ain, aout = parity.make_interpreter(SOURCE)
    b, binp, bout = parity.make_interpreter(INT8_PATH)
    if ain["dtype"] != binp["dtype"] or tuple(ain["shape"]) != tuple(binp["shape"]):
        raise ValueError("input interface changed")
    per, cors = [], []
    max_axis = max_euclid = 0.0
    started = time.perf_counter()
    for row in rows:
        image, step, path = parity.crop(row)
        xy0, var0 = parity.output(a, ain, aout, image)
        xy1, var1 = parity.output(b, binp, bout, image)
        d = (xy1 - xy0) * step
        axis = float(np.max(np.abs(d)))
        euclid = float(np.max(np.linalg.norm(d, axis=-1)))
        corr = float(np.corrcoef(var0.reshape(-1), var1.reshape(-1))[0, 1])
        max_axis, max_euclid = max(max_axis, axis), max(max_euclid, euclid)
        cors.append(corr)
        per.append({"subject": int(row["subject"]), "view": int(row["view"]),
            "image": str(path.relative_to(ROOT)), "inputSha256": row["sha256"],
            "maxAbsAxisDriftPx": axis, "maxEuclideanDriftPx": euclid,
            "varianceCorrelation": corr})
    return {"images": len(rows), "interpreter": "ai-edge-litert XNNPACK CPU",
        "inferenceSeconds": time.perf_counter() - started,
        "maxAbsAxisDriftPx": max_axis, "maxEuclideanDriftPx": max_euclid,
        "minimumVarianceCorrelation": float(min(cors)),
        "landmarkGateLt012Px": max_euclid < 0.12,
        "varianceGateGt09999": min(cors) > 0.9999, "perImage": per}


def main() -> None:
    if RESULT_PATH.exists() or INT8_PATH.exists():
        raise FileExistsError("M5 candidate already exists; no rerun or retuning")
    started = datetime.now(timezone.utc).isoformat()
    repack_result = repack()
    parity_result = evaluate()
    result = {"status": "COMPLETE", "milestone": "M5_int8_storage_repack",
        "startedUtc": started, "sourceSha256": repack_result["sourceSha256"],
        "model": repack_result, "parity": parity_result,
        "candidatePromoted": False,
        "claimBoundary": "Ten existing hash-verified RealDenseFace validation images; not a scan-accuracy or production claim."}
    RESULT_PATH.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"modelBytes": repack_result["candidateBytes"], **
        {k: parity_result[k] for k in ("images", "maxEuclideanDriftPx",
            "minimumVarianceCorrelation", "landmarkGateLt012Px", "varianceGateGt09999")}}, indent=2))


if __name__ == "__main__":
    main()
