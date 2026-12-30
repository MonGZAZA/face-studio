"""Rank FP32 tensor preservation by its effect on FP16 landmark drift.

This CPU-only experiment keeps every eligible tensor in FP16 except one
original FP32 tensor per candidate. Each candidate is evaluated on the same
ten hash-verified images used by parity_tflite_fp16.py. The temporary model is
overwritten for each candidate; only the JSON ledger is retained.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter

import parity_tflite_fp16 as parity
from repack_tflite_fp16 import candidates, convert, unpack


ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts" / "agent2_fp16_litert"
DEFAULT_OUT = ART / "tensor_preservation_sensitivity.json"


def build_interpreter(path: Path):
    interpreter = Interpreter(model_path=str(path), num_threads=2)
    interpreter.allocate_tensors()
    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()
    if len(inputs) != 1 or tuple(inputs[0]["shape"]) != (1, 448, 448, 3):
        raise ValueError(f"unexpected model input: {inputs}")
    return interpreter, inputs[0], outputs


def infer(interpreter, input_detail, outputs, image):
    interpreter.set_tensor(input_detail["index"], image)
    interpreter.invoke()
    vals = [interpreter.get_tensor(o["index"]).astype(np.float32) for o in outputs]
    xy = next(v for v in vals if v.shape == (1, 729, 2))[0]
    return xy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--limit", type=int, default=0, help="debug limit; 0 evaluates all eligible tensors")
    parser.add_argument("--start", type=int, default=0, help="first candidate index in the full eligible-tensor list")
    parser.add_argument("--stop", type=int, default=0, help="exclusive candidate index; 0 means end")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    rows = [r for r in json.loads(parity.MANIFEST.read_text(encoding="utf-8"))["rows"] if r.get("detected")][:10]
    samples = [parity.crop(row) for row in rows]
    reference, ref_input, ref_outputs = build_interpreter(parity.FP32)
    baseline, base_input, base_outputs = build_interpreter(parity.FP16)
    baseline_xy = [infer(baseline, base_input, base_outputs, image) for image, _, _ in samples]
    ref_xy = [infer(reference, ref_input, ref_outputs, image) for image, _, _ in samples]
    baseline_errors = [float(np.max(np.linalg.norm((b - a) * step, axis=-1)))
                       for a, b, (_, step, _) in zip(ref_xy, baseline_xy, samples)]

    _, model = unpack(parity.FP32)
    selected = candidates(model)
    total_candidates = len(selected)
    if args.limit:
        selected = selected[:args.limit]
        total_candidates = len(selected)
    stop = args.stop or len(selected)
    if args.start < 0 or stop < args.start or stop > len(selected):
        raise ValueError(f"candidate range must be within [0, {len(selected)}): [{args.start}, {stop})")
    selected = selected[args.start:stop]
    # Tensor ids in this model are in subgraph zero; fail closed if this assumption changes.
    if any(sg != 0 for sg, _, _ in selected):
        raise ValueError("sensitivity runner expects one model subgraph")
    output = {"images": len(samples), "baselineMaxEuclideanPx": max(baseline_errors),
              "baselinePerImageMaxEuclideanPx": baseline_errors,
              "candidateCount": total_candidates, "rangeStart": args.start,
              "rangeStop": stop, "completed": 0, "records": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="fp16-sensitivity-", dir=ART) as td:
        model_path = Path(td) / "candidate.tflite"
        manifest_path = Path(td) / "candidate.json"
        for ordinal, (sg_i, tensor_i, buffer_i) in enumerate(selected, start=args.start + 1):
            convert(parity.FP32, model_path, manifest_path, {tensor_i})
            candidate, cand_input, cand_outputs = build_interpreter(model_path)
            errors = []
            for ref, (image, step, _) in zip(ref_xy, samples):
                xy = infer(candidate, cand_input, cand_outputs, image)
                errors.append(float(np.max(np.linalg.norm((xy - ref) * step, axis=-1))))
            size = model_path.stat().st_size
            record = {"ordinal": ordinal, "subgraph": sg_i, "tensor": tensor_i, "buffer": buffer_i,
                      "tensorName": str(model.subgraphs[sg_i].tensors[tensor_i].name or b""),
                      "preservedFp32Bytes": int(np.asarray(model.buffers[buffer_i].data).size),
                      "rawModelBytes": size, "maxEuclideanPx": max(errors),
                      "perImageMaxEuclideanPx": errors,
                      "improvementPx": max(baseline_errors) - max(errors)}
            output["records"].append(record)
            output["completed"] = ordinal
            output["elapsedSeconds"] = time.perf_counter() - started
            output["bestByDrift"] = sorted(output["records"], key=lambda r: r["maxEuclideanPx"])[:20]
            args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
            del candidate, cand_input, cand_outputs
            gc.collect()
            if ordinal % 10 == 0 or ordinal == len(selected):
                print(json.dumps({"completed": ordinal, "total": len(selected),
                                  "bestMaxEuclideanPx": output["bestByDrift"][0]["maxEuclideanPx"],
                                  "elapsedSeconds": round(output["elapsedSeconds"], 1)}), flush=True)


if __name__ == "__main__":
    main()
