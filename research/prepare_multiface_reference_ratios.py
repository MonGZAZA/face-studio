"""Derive four-point ratio references from held-out Multiface annotations."""
import json
import sys
from pathlib import Path
import numpy as np

from ratio_geometry import dlt

ROOT = Path(__file__).resolve().parents[1]

def main(dataset_name: str):
    root = ROOT / "research-data" / dataset_name
    manifest = json.loads((root / "input-manifest.json").read_text())
    marks = json.loads((root / "reference-marks.json").read_text())
    rows = []
    for item in manifest["rows"]:
        points = []
        for li in range(4):
            obs = []
            for cam in item["annotation_photos"]:
                mark = marks[item["identity"]][cam["camera"]]
                visible = mark.get("visible", [True] * 4)
                if li >= len(visible) or visible[li] is False:
                    continue
                P = np.asarray(cam["intrinsics"], float) @ np.asarray(cam["extrinsics"], float)
                obs.append((P, np.asarray(mark["pixels"][li], float)))
            if len(obs) < 2:
                raise RuntimeError(f"not enough observations for subject {item['subject']} landmark {li}")
            points.append(dlt(np.stack([x[0] for x in obs]), np.stack([x[1] for x in obs])))
        p = np.asarray(points)
        nose = float(np.linalg.norm(p[0] - p[1]))
        eye = float(np.linalg.norm(p[2] - p[3]))
        rows.append({"subject": item["subject"], "identity": item["identity"],
                     "reference": {"ratio": nose / eye, "nasal_width_mm": nose,
                                   "inner_eye_distance_mm": eye}})
    out = {"dataset": dataset_name, "protocol": "DLT triangulation of the four annotated held-out cameras; no input photos or model outputs used", "rows": rows}
    (root / "reference-ratios.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "multiface-fresh-v1")
