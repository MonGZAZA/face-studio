"""Search pairwise FP32 tensor preservation for the ten-image FP16 parity gate."""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter

import parity_tflite_fp16 as parity
from repack_tflite_fp16 import convert

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts" / "agent2_fp16_litert"
BASE_BYTES = 16_759_932
MAX_BYTES = int(16.2 * 1024 * 1024)


def make_interpreter(path: Path):
    interpreter = Interpreter(model_path=str(path), num_threads=2)
    interpreter.allocate_tensors()
    return interpreter, interpreter.get_input_details()[0], interpreter.get_output_details()


def infer(interpreter, input_detail, outputs, image):
    interpreter.set_tensor(input_detail["index"], image)
    interpreter.invoke()
    values = [interpreter.get_tensor(out["index"]).astype(np.float32) for out in outputs]
    return next(value for value in values if value.shape == (1, 729, 2))[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topn", type=int, default=20)
    parser.add_argument("--output", type=Path, default=ART / "precision_pair_search.json")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    rows = [row for row in json.loads(parity.MANIFEST.read_text(encoding="utf-8"))["rows"] if row.get("detected")][:10]
    samples = [parity.crop(row) for row in rows]
    reference, ref_input, ref_outputs = make_interpreter(parity.FP32)
    ref_xy = [infer(reference, ref_input, ref_outputs, image) for image, _, _ in samples]

    sensitivity = json.loads((ART / "tensor_preservation_sensitivity.json").read_text(encoding="utf-8"))
    ranked = sorted(sensitivity["records"], key=lambda row: row["maxEuclideanPx"])
    eligible = [row for row in ranked[:args.topn]
                if row["rawModelBytes"] - BASE_BYTES <= MAX_BYTES - BASE_BYTES]
    pairs = [(a, b) for a, b in itertools.combinations(eligible, 2)
             if (a["rawModelBytes"] - BASE_BYTES) + (b["rawModelBytes"] - BASE_BYTES) <= MAX_BYTES - BASE_BYTES]
    output = {"images": len(samples), "topN": args.topn,
              "selectedTensorIds": [row["tensor"] for row in eligible],
              "pairCount": len(pairs), "baseBytes": BASE_BYTES, "maxBytes": MAX_BYTES,
              "records": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="fp16-pairs-", dir=ART) as td:
        model_path = Path(td) / "candidate.tflite"
        manifest_path = Path(td) / "candidate.json"
        for index, (first, second) in enumerate(pairs, start=1):
            keep = {int(first["tensor"]), int(second["tensor"])}
            convert(parity.FP32, model_path, manifest_path, keep)
            candidate, cand_input, cand_outputs = make_interpreter(model_path)
            per_image = []
            for expected, (image, step, _) in zip(ref_xy, samples):
                xy = infer(candidate, cand_input, cand_outputs, image)
                per_image.append(float(np.max(np.linalg.norm((xy - expected) * step, axis=-1))))
            record = {"tensors": sorted(keep), "rawModelBytes": model_path.stat().st_size,
                      "maxEuclideanPx": max(per_image), "perImageMaxEuclideanPx": per_image}
            output["records"].append(record)
            output["bestByDrift"] = sorted(output["records"], key=lambda row: row["maxEuclideanPx"])[:20]
            output["completed"] = index
            output["elapsedSeconds"] = time.perf_counter() - started
            args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
            del candidate, cand_input, cand_outputs
            gc.collect()
            if index % 10 == 0 or index == len(pairs):
                best = min(row["maxEuclideanPx"] for row in output["records"])
                print(json.dumps({"completed": index, "total": len(pairs),
                                  "bestMaxEuclideanPx": best,
                                  "elapsedSeconds": round(output["elapsedSeconds"], 1)}), flush=True)


if __name__ == "__main__":
    main()
