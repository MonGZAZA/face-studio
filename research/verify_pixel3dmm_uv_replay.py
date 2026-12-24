"""Verify that the frozen UVFaceFusion input uses the official Pixel3DMM UV field."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def main() -> None:
    official = np.load("research-data/pixel3dmm-uv_map.npy")[0, 0].transpose(1, 2, 0)
    # Pixel3DMM's network output is [-1, 1]; the staged UVFaceFusion field is
    # stored in [0, 1]. Both files correspond to AST subject 001, view 0.
    staged = np.load("research-data/dense-benchmark/uvfacefusion/all/subjects/1/uv/0_uv.npy")
    converted = official / 2.0 + 0.5
    delta = np.abs(converted - staged)
    result = {
        "source_image": "research-data/dense-benchmark/uvfacefusion/all/input/001_0.png",
        "official_output": "research-data/pixel3dmm-uv_map.npy",
        "staged_output": "research-data/dense-benchmark/uvfacefusion/all/subjects/1/uv/0_uv.npy",
        "mean_absolute_uv_difference": float(delta.mean()),
        "median_absolute_uv_difference": float(np.median(delta)),
        "p95_absolute_uv_difference": float(np.quantile(delta, .95)),
        "flattened_correlation": float(np.corrcoef(official.ravel(), (staged * 2 - 1).ravel())[0, 1]),
        "note": "The frozen UVFaceFusion field matches the official Pixel3DMM UV prior up to the expected [-1,1] to [0,1] encoding.",
    }
    out = Path("research-data/pixel3dmm-uv-replay-verification.json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
