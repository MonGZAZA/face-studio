#!/usr/bin/env python3
"""Validate Agent 1's v13.2 browser bundle and Agent 2's input supplement."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
READY = ROOT / "artifacts" / "cgf_v13_2_glr" / "READY_FOR_BROWSER"
SUPPLEMENT = ROOT / "artifacts" / "agent2_fp16_litert" / "v13_2_golden_inputs_supplement.json"
OUTPUT = ROOT / "artifacts" / "agent2_fp16_litert" / "v13_2_handoff_audit.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    model_path = READY / "cgf-net-v13.2-glr.bin"
    meta = json.loads((READY / "cgf-net-v13.2-glr.meta.json").read_text(encoding="utf-8"))
    spec = json.loads((READY / "tensor_spec.json").read_text(encoding="utf-8"))
    fixture = json.loads((READY / "golden_parity_fixture.json").read_text(encoding="utf-8"))
    supplement = json.loads(SUPPLEMENT.read_text(encoding="utf-8"))
    raw = model_path.read_bytes()

    if len(raw) != int(meta["binBytes"]) or len(raw) != int(spec["totalBytes"]):
        raise ValueError("Binary length disagrees with metadata or tensor specification")
    actual_hash = sha256(model_path)
    if actual_hash != meta["binSha256"] or actual_hash != supplement["sourceHashes"]["modelBin"]:
        raise ValueError("Model binary SHA-256 mismatch")

    expected_offset = 0
    tensor_report = []
    for tensor in spec["tensors"]:
        offset = int(tensor["byteOffset"])
        length = int(tensor["byteLength"])
        count = int(np.prod(tensor["shape"]))
        if offset != expected_offset or length != count * 2 or tensor["dtype"] != "float16":
            raise ValueError(f"Invalid layout for tensor {tensor['name']}")
        values = np.frombuffer(raw, dtype="<f2", count=count, offset=offset)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite value in tensor {tensor['name']}")
        tensor_report.append({"name": tensor["name"], "shape": tensor["shape"], "bytes": length})
        expected_offset += length
    if expected_offset != len(raw):
        raise ValueError("Tensor table does not cover the complete model binary")

    fixture_ids = [int(sample["subjectId"]) for sample in fixture["samples"]]
    supplement_ids = [int(sample["subjectId"]) for sample in supplement["samples"]]
    if fixture_ids != supplement_ids:
        raise ValueError("Golden fixture and input supplement subject order differs")
    for sample in supplement["samples"]:
        if len(sample["xGeom"]) != 2676 or len(sample["sh9Summary"]) != 36 or len(sample["x0CmFlat"]) != 1404:
            raise ValueError(f"Incorrect supplement shape for subject {sample['subjectId']}")
        if len(fixture["samples"][supplement_ids.index(sample["subjectId"])]["expectedMeshCmFlat"]) != 1404:
            raise ValueError(f"Incorrect expected mesh shape for subject {sample['subjectId']}")

    result = {
        "modelSha256": actual_hash,
        "modelBytes": len(raw),
        "tensorCount": len(tensor_report),
        "allTensorsFiniteAndContiguous": True,
        "subjects": fixture_ids,
        "supplementShapes": {"xGeom": 2676, "sh9Summary": 36, "x0CmFlat": 1404},
        "goldenExpectedFlips": int(fixture["expectedFlips"]),
        "goldenFp16VsFp32MaxVertexDiffMm": float(fixture["expectedFp16MaxDiffVsFp32Mm"]),
        "tsParityVerified": False,
        "promotionGatePassed": False,
        "tensors": tensor_report,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Validated {len(tensor_report)} tensors ({len(raw)} bytes), 3 golden subjects; TS parity remains unverified")


if __name__ == "__main__":
    main()
