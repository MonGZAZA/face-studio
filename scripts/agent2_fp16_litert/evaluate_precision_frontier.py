"""Evaluate cumulative top-ranked FP32-preservation sets from the sensitivity scan."""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter

import parity_tflite_fp16 as parity
from repack_tflite_fp16 import convert

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts" / "agent2_fp16_litert"
SHARDS = [ART / f"tensor_preservation_sensitivity_{i}.json" for i in range(6)]
DEFAULT_OUT = ART / "precision_frontier.json"
DEFAULT_COUNTS = [1, 3, 5, 10, 20, 40, 80, 120, 160, 236, 237]


def make_interpreter(path: Path):
    it = Interpreter(model_path=str(path), num_threads=2)
    it.allocate_tensors()
    inp, outs = it.get_input_details()[0], it.get_output_details()
    return it, inp, outs


def infer(it, inp, outs, image):
    it.set_tensor(inp["index"], image)
    it.invoke()
    vals = [it.get_tensor(o["index"]).astype(np.float32) for o in outs]
    return next(v for v in vals if v.shape == (1, 729, 2))[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--counts", type=int, nargs="+", default=DEFAULT_COUNTS)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    rows = [r for r in json.loads(parity.MANIFEST.read_text(encoding="utf-8"))["rows"] if r.get("detected")][:10]
    samples = [parity.crop(row) for row in rows]
    reference, ref_in, ref_out = make_interpreter(parity.FP32)
    refs = [infer(reference, ref_in, ref_out, image) for image, _, _ in samples]
    shards = [json.loads(path.read_text(encoding="utf-8")) for path in SHARDS]
    records = [record for shard in shards for record in shard["records"]]
    if len(records) != 237 or len({r["tensor"] for r in records}) != 237:
        raise ValueError(f"expected 237 unique tensor records, got {len(records)}")
    ranked = sorted(records, key=lambda r: (r["maxEuclideanPx"], -r["improvementPx"]))
    size_min_bytes = int(15.9 * 1024 * 1024)
    size_max_bytes = int(16.2 * 1024 * 1024)
    out = {"method": "cumulative preservation sorted by best single-tensor max drift",
           "images": 10, "candidateTensorCount": 237, "baselineFp16MaxEuclideanPx": shards[0]["baselineMaxEuclideanPx"],
           "rawSizeBandMiB": [15.9, 16.2], "rawSizeBandBytes": [size_min_bytes, size_max_bytes],
           "rankedTensorIds": [r["tensor"] for r in ranked], "evaluations": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="fp16-frontier-", dir=ART) as td:
        model_path = Path(td) / "candidate.tflite"
        manifest_path = Path(td) / "candidate.json"
        for count in sorted(set(args.counts)):
            if count < 1 or count > len(ranked):
                raise ValueError(f"preserve count out of range: {count}")
            keep = {int(r["tensor"]) for r in ranked[:count]}
            if count == len(ranked):
                shutil.copyfile(parity.FP32, model_path)
            else:
                convert(parity.FP32, model_path, manifest_path, keep)
            candidate, cand_in, cand_out = make_interpreter(model_path)
            errors = []
            for ref, (image, step, _) in zip(refs, samples):
                xy = infer(candidate, cand_in, cand_out, image)
                errors.append(float(np.max(np.linalg.norm((xy - ref) * step, axis=-1))))
            rec = {"preservedTensorCount": count, "preservedTensorIds": sorted(keep),
                   "rawModelBytes": model_path.stat().st_size, "maxEuclideanPx": max(errors),
                   "perImageMaxEuclideanPx": errors,
                   "passesSizeBand": size_min_bytes <= model_path.stat().st_size <= size_max_bytes,
                   "passesDriftGate": max(errors) < 0.02}
            out["evaluations"].append(rec)
            args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({k: rec[k] for k in ("preservedTensorCount", "rawModelBytes", "maxEuclideanPx", "passesSizeBand", "passesDriftGate")}), flush=True)
            del candidate, cand_in, cand_out
            gc.collect()
    out["elapsedSeconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "elapsedSeconds": round(out["elapsedSeconds"], 2)}))


if __name__ == "__main__":
    main()
