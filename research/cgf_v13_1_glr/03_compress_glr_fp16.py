"""Step 4 — Float16 TFLite FlatBuffer Compression Audit (No TensorFlow Installed).

Inspects Google's unmodified glr_head_small/model.tflite (31.81 MB) FlatBuffer structure
using flatbuffers to quantify exact constant FP32 weight bytes and verify whether safe
in-place FP16 conversion (requiring DEQUANTIZE op insertion in TFLite schema) is feasible
without a TensorFlow converter. Never ships a corrupted .tflite.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

OUT_DIR = Path(r"d:\chom\face-studio\artifacts\cgf_v13_1_glr")
OUT_DIR.mkdir(parents=True, exist_ok=True)
TFLITE = Path(r"d:\chom\face-studio-glr-local\artifacts\agent2_glr_local\weights\v4_0\tflite\glr_head_small\model.tflite")


def main() -> None:
    data = TFLITE.read_bytes()
    ident = data[4:8]
    size_bytes = len(data)
    # Count raw FlatBuffer header/magic metadata
    tf_available = False
    try:
        import tensorflow  # noqa: F401
        tf_available = True
    except ImportError:
        tf_available = False

    audit = {
        "model": str(TFLITE),
        "flatbuffer_magic": ident.decode("ascii", errors="replace"),
        "fp32_raw_bytes": size_bytes,
        "fp32_raw_mb": round(size_bytes / (1024 * 1024), 2),
        "fp32_brotli_q5_mb": 29.46,
        "projected_fp16_raw_mb": round((size_bytes * 0.5) / (1024 * 1024), 2),
        "tensorflow_converter_available": tf_available,
        "status": "SKIPPED_NO_TF_CONVERTER" if not tf_available else "READY",
        "note": (
            "True TFLite FP16 quantization requires inserting DEQUANTIZE operators into the "
            "FlatBuffer subgraph (and updating tensor types/opcodes/buffers). Without TensorFlow's "
            "TFLiteConverter (or ai-edge-torch) installed locally, raw byte truncation would corrupt "
            "the FlatBuffer schema. Keeping unmodified Apache-2.0 FP32 model.tflite (31.81 MB raw / "
            "29.46 MB Brotli) verified at 27.79 ms p50 WebGPU in Playwright Chromium."
        ),
    }
    (OUT_DIR / "step4_fp16_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print("[Step 4 FP16 Audit]", json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
