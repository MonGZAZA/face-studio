"""Audit triangle deformation in a saved normal-guided transfer result."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    transfer = json.loads(args.transfer.read_text(encoding="utf-8"))
    rows = []
    for subject, record in sorted(transfer["predictedMeshes"].items(), key=lambda item: int(item[0])):
        base = np.asarray(record["baselineCm"], dtype=np.float64)
        candidate = np.asarray(record["refinedCm"], dtype=np.float64)
        faces = np.asarray(record["faces"], dtype=np.int64)
        base_cross = np.cross(base[faces[:, 1]] - base[faces[:, 0]],
                              base[faces[:, 2]] - base[faces[:, 0]])
        candidate_cross = np.cross(candidate[faces[:, 1]] - candidate[faces[:, 0]],
                                   candidate[faces[:, 2]] - candidate[faces[:, 0]])
        base_area2 = np.linalg.norm(base_cross, axis=1)
        candidate_area2 = np.linalg.norm(candidate_cross, axis=1)
        area_ratio = candidate_area2 / np.maximum(base_area2, 1e-15)
        cosine = np.sum(base_cross * candidate_cross, axis=1) / np.maximum(
            base_area2 * candidate_area2, 1e-15)
        rows.append({
            "subject": int(subject),
            "triangles": int(len(faces)),
            "degenerate_candidate_triangles": int((candidate_area2 < 1e-10).sum()),
            "orientation_flipped_triangles": int((cosine < 0).sum()),
            "area_ratio_below_0_1": int((area_ratio < .1).sum()),
            "area_ratio_above_10": int((area_ratio > 10.).sum()),
            "area_ratio_quantiles_p01_p50_p99": np.quantile(area_ratio, [.01, .5, .99]).tolist(),
        })
    output = {
        "transfer": str(args.transfer),
        "subjects": len(rows),
        "triangles_total": int(sum(row["triangles"] for row in rows)),
        "degenerate_triangles_total": int(sum(row["degenerate_candidate_triangles"] for row in rows)),
        "orientation_flips_total": int(sum(row["orientation_flipped_triangles"] for row in rows)),
        "area_ratio_below_0_1_total": int(sum(row["area_ratio_below_0_1"] for row in rows)),
        "area_ratio_above_10_total": int(sum(row["area_ratio_above_10"] for row in rows)),
        "per_subject": rows,
    }
    output_path = args.output or args.transfer.with_name(args.transfer.stem + "-mesh-quality.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in output.items() if key != "per_subject"}, indent=2))


if __name__ == "__main__":
    main()
