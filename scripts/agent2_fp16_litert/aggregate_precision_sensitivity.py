"""Combine and validate the six complete tensor-preservation scan ledgers."""
from __future__ import annotations

import json
from pathlib import Path

ART = Path(__file__).resolve().parents[2] / "artifacts" / "agent2_fp16_litert"
SHARDS = [ART / f"tensor_preservation_sensitivity_{i}.json" for i in range(6)]
OUT = ART / "tensor_preservation_sensitivity.json"


def main() -> None:
    docs = [json.loads(path.read_text(encoding="utf-8")) for path in SHARDS]
    records = [r for doc in docs for r in doc["records"]]
    tensor_ids = [r["tensor"] for r in records]
    if len(records) != 237 or len(set(tensor_ids)) != 237:
        raise ValueError(f"expected 237 unique candidate records, got {len(records)} records / {len(set(tensor_ids))} ids")
    baseline = [doc["baselineMaxEuclideanPx"] for doc in docs]
    if max(baseline) - min(baseline) > 1e-12:
        raise ValueError(f"baseline drift differs across shards: {baseline}")
    records.sort(key=lambda r: (r["maxEuclideanPx"], -r["improvementPx"]))
    min_bytes, max_bytes = int(15.9 * 1024 * 1024), int(16.2 * 1024 * 1024)
    for record in records:
        record["passesRawSizeBand"] = min_bytes <= record["rawModelBytes"] <= max_bytes
        record["passesDriftGate"] = record["maxEuclideanPx"] < 0.02
    summary = {
        "images": 10,
        "eligibleTensorCount": 237,
        "baselineFp16MaxEuclideanPx": baseline[0],
        "rawSizeBandMiB": [15.9, 16.2],
        "rawSizeBandBytes": [min_bytes, max_bytes],
        "bestSingleTensorPreservation": records[0],
        "bestSingleTensorWithinSizeBand": next((r for r in records if r["passesRawSizeBand"]), None),
        "singleTensorPreservationsPassingBothGates": sum(r["passesDriftGate"] and r["passesRawSizeBand"] for r in records),
        "records": records,
        "shards": [str(path.relative_to(ART)) for path in SHARDS],
    }
    OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("images", "eligibleTensorCount", "baselineFp16MaxEuclideanPx", "singleTensorPreservationsPassingBothGates")} | {
        "bestTensor": summary["bestSingleTensorPreservation"]["tensor"],
        "bestDriftPx": summary["bestSingleTensorPreservation"]["maxEuclideanPx"],
        "bestRawBytes": summary["bestSingleTensorPreservation"]["rawModelBytes"],
        "bestWithinBandTensor": summary["bestSingleTensorWithinSizeBand"]["tensor"],
        "bestWithinBandDriftPx": summary["bestSingleTensorWithinSizeBand"]["maxEuclideanPx"],
        "output": str(OUT),
    }, indent=2))


if __name__ == "__main__":
    main()
