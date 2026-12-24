"""Build scan-supervised mesh targets for the frozen two-view replay."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from prepare_realdenseface_shape_targets import FLAME_ASSETS, target_shape

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
INPUT = DATA / "realdenseface-two-view-shape-inputs.json"
OUTPUT = DATA / "realdenseface-two-view-shape-targets.json"


def main() -> None:
    source = json.loads(INPUT.read_text(encoding="utf-8"))
    faces = np.load(FLAME_ASSETS, allow_pickle=False)["faces"].astype(np.int64)
    datasets = {}
    for split, split_data in source["datasets"].items():
        rows = []
        diagnostics = []
        for row in split_data["rows"]:
            target, audit = target_shape(row, faces)
            rows.append({**row, "targetPositionsCm": target.reshape(-1).tolist()})
            diagnostics.append(audit)
        datasets[split] = {"subjects": len(rows), "rows": rows,
                           "meanTargetProjectionDiagnostics": {
                               key: float(np.mean([r[key] for r in diagnostics])) for key in diagnostics[0]}}
    output = {"dataset": source["dataset"], "viewCount": source["viewCount"],
              "protocol": "Exact registered scan target generation from two-view Face Studio meshes; stable scan anchors align the mesh, then libigl projects all vertices to the registered FLAME surface and inverse-transforms target points to the observed mesh frame.",
              "inputProtocol": source["protocol"], "datasets": datasets}
    OUTPUT.write_text(json.dumps(output, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({split: data["subjects"] for split, data in datasets.items()}, indent=2))


if __name__ == "__main__":
    main()
