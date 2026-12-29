"""Step 4: Export compact Float16 binary `public/models/cgf-net-v12.1.{meta.json,bin}` (< 2.5 MB)
plus exact golden parity fixture for `src/research/cgfNet.test.ts`.

Packs:
  - CGF-Net v12 core weights (`artifacts/cgf_v12_complete/cgf-v12-export.json`) as Float16
  - P1 dual-reference zero-flip guard metadata
  - Track A `v12.1-Commercial` SH9 zero-mean per-vertex relief head (`mu`, `sd`, `coef`)
Keeps `public/models/cgf-net-v11.2.{meta.json,bin}` untouched for backwards compatibility.
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
ART_P2 = ROOT / "artifacts" / "p2_cgf_v12_1"
PUB_MODELS = ROOT / "public" / "models"
V12_EXPORT_JSON = ROOT / "artifacts" / "cgf_v12_complete" / "cgf-v12-export.json"
COMM_CKPT = ART_P2 / "CGF-v12.1-Commercial-Frozen.pt"
OUT_META = PUB_MODELS / "cgf-net-v12.1.meta.json"
OUT_BIN = PUB_MODELS / "cgf-net-v12.1.bin"
OUT_FIX = ART_P2 / "golden_fixtures_v12_1.json"


def main() -> None:
    t0 = time.perf_counter()
    PUB_MODELS.mkdir(parents=True, exist_ok=True)
    ART_P2.mkdir(parents=True, exist_ok=True)

    # 1. Flatten all numeric arrays from v12 export into a compact Float16 binary
    v12_doc = json.loads(V12_EXPORT_JSON.read_text(encoding="utf-8"))
    comm_ck = torch.load(COMM_CKPT, map_location="cpu", weights_only=False)
    sh9 = comm_ck["sh9_head"]

    tensors: dict[str, dict] = {}
    chunks: list[bytes] = []
    offset = 0

    def _add_tensor(name: str, arr: np.ndarray) -> None:
        nonlocal offset
        f16 = np.asarray(arr, dtype="<f2").ravel()
        raw = f16.tobytes()
        tensors[name] = {
            "offset": offset,
            "length": int(f16.size),
            "shape": list(arr.shape),
            "dtype": "float16",
        }
        chunks.append(raw)
        offset += len(raw)

    def _walk(prefix: str, obj):
        if isinstance(obj, list) and len(obj) > 0 and isinstance(obj[0], (int, float, list)):
            arr = np.asarray(obj, dtype=np.float32)
            if arr.ndim >= 1 and arr.size >= 16:
                _add_tensor(prefix, arr)
                return {"$tensor": prefix}
            return obj
        if isinstance(obj, dict):
            return {k: _walk(f"{prefix}.{k}" if prefix else k, v) for k, v in obj.items()}
        return obj

    model_stub = _walk("v12", v12_doc)

    # Add Track A SH9 relief head tensors (exact float32 -> float16, < 1 KB)
    _add_tensor("sh9.mu", np.asarray(sh9["mu"], dtype=np.float32).reshape(-1))
    _add_tensor("sh9.sd", np.asarray(sh9["sd"], dtype=np.float32).reshape(-1))
    _add_tensor("sh9.coef", np.asarray(sh9["coef"], dtype=np.float32))  # (3, 18)

    blob = b"".join(chunks)
    OUT_BIN.write_bytes(blob)
    bin_sha = hashlib.sha256(blob).hexdigest()

    meta = {
        "binaryFormat": "cgf-v12.1-bin-v1",
        "version": "CGF-Net v12.1 (Commercial +SH9 + DualRefGuard)",
        "createdUtc": datetime.now(timezone.utc).isoformat(),
        "binFile": OUT_BIN.name,
        "binBytes": len(blob),
        "binSizeMb": round(len(blob) / (1024 * 1024), 4),
        "binSha256": bin_sha,
        "dualReferenceZeroFlipGuard": True,
        "sh9Head": {
            "alphaChosen": float(sh9["alpha_chosen"]),
            "clampCm": 0.30,
            "hasRgbFallbackDeltaMm": 0.0,
            "muTensor": "sh9.mu",
            "sdTensor": "sh9.sd",
            "coefTensor": "sh9.coef",
        },
        "tensors": tensors,
        "model": model_stub,
    }
    meta_text = json.dumps(meta, separators=(",", ":"))
    OUT_META.write_text(meta_text, encoding="utf-8")

    total_mb = (OUT_BIN.stat().st_size + OUT_META.stat().st_size) / (1024 * 1024)
    assert total_mb < 2.5, f"Export exceeded 2.5 MB budget: {total_mb:.3f} MB"

    # 2. Generate exact golden parity fixture for SH9 linear head (zero-mean per-vertex)
    rng = np.random.default_rng(20261229)
    test_feats = rng.normal(0.0, 1.0, size=(4, 18)).astype(np.float32)
    mu = np.asarray(sh9["mu"], dtype=np.float64).reshape(1, -1)
    sd = np.asarray(sh9["sd"], dtype=np.float64).reshape(1, -1)
    coef = np.asarray(sh9["coef"], dtype=np.float64)
    # Use the exact float16-dequantized weights that TS reads
    mu_q = np.asarray(sh9["mu"], dtype="<f2").astype(np.float64).reshape(1, -1)
    sd_q = np.asarray(sh9["sd"], dtype="<f2").astype(np.float64).reshape(1, -1)
    coef_q = np.asarray(sh9["coef"], dtype="<f2").astype(np.float64)
    xn = np.clip((test_feats.astype(np.float64) - mu_q) / sd_q, -5.0, 5.0)
    expected_delta = np.clip(xn @ coef_q.T, -0.30, 0.30)

    fixture = {
        "alphaStudio": 0.85,
        "clampCm": 0.30,
        "feats": test_feats.tolist(),
        "expectedDeltaCmGated": (expected_delta * 0.85).tolist(),
        "binBytes": len(blob),
        "metaBytes": OUT_META.stat().st_size,
        "totalMb": round(total_mb, 4),
    }
    OUT_FIX.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "binPath": str(OUT_BIN),
        "metaPath": str(OUT_META),
        "binMb": round(OUT_BIN.stat().st_size / (1024 * 1024), 4),
        "metaMb": round(OUT_META.stat().st_size / (1024 * 1024), 4),
        "totalMb": round(total_mb, 4),
        "binSha256": bin_sha,
        "tensorCount": len(tensors),
        "elapsedSec": round(time.perf_counter() - t0, 3),
    }, indent=2))


if __name__ == "__main__":
    main()
