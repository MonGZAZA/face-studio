"""Transfer the RealDenseFace endpoint readout to available Multiface cohorts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from score_realdenseface_endpoint import canonical_uvs, load_model, mape, predict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("research-data"))
    parser.add_argument("--repo", type=Path, default=Path("research-data/RealDenseFace"))
    parser.add_argument("--weights", type=Path, default=Path("research-data/RealDenseFace/weights/realdenseface/vits.pth"))
    parser.add_argument("--output", type=Path, default=Path("research-data/realdenseface-multiface-transfer.json"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    model, scale_coord, scale_depth = load_model(args.repo, args.weights, device)
    uv = canonical_uvs(Path("src/data/canonicalFace.ts"))
    ast_rows = json.loads((args.data / "realdenseface-endpoint-benchmark.json").read_text())["rows"]
    ast_multiplier = float(np.median([r["reference"] / r["prediction"] for r in ast_rows]))
    results = {}
    for name in ("multiface-holdout", "multiface-expansion", "multiface-fresh-v1", "multiface-fresh-v2"):
        root = args.data / name
        depth_path = root / "depth-eye-results.json"
        if not depth_path.exists():
            continue
        references = json.loads(depth_path.read_text())
        rows = []
        for subject, record in references.items():
            image = root / "captures" / str(subject) / "0.png"
            if not image.exists():
                continue
            points = predict(model, [image], uv, device, scale_coord, scale_depth)[0]
            estimate = float(np.linalg.norm(points[0] - points[1]) / np.linalg.norm(points[2] - points[3]))
            rows.append({"subject": str(subject), "prediction": estimate,
                         "reference": float(record["reference_ratio"]), "points": points.tolist()})
        if not rows:
            continue
        pred = np.array([r["prediction"] for r in rows], dtype=np.float64)
        truth = np.array([r["reference"] for r in rows], dtype=np.float64)
        results[name] = {"subjects": len(rows), "raw_mape_percent": mape(pred, truth),
                         "ast_scalar_calibrated_mape_percent": mape(pred * ast_multiplier, truth),
                         "rows": rows}
    output = {"method": "RealDenseFace ViT-S endpoint readout (not FLAME fit)",
              "device": str(device), "ast_scalar_multiplier": ast_multiplier, "cohorts": results,
              "note": "Center crop, frontal view only; references are existing Multiface scan-derived ratios. No FLAME fitting or cross-domain calibration was performed."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {"subjects": v["subjects"], "raw_mape_percent": v["raw_mape_percent"]}
                     for k, v in results.items()}, indent=2))


if __name__ == "__main__":
    main()

