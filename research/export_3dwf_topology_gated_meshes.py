"""Export the scan-independent topology-gated 3DWF research meshes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
BASE = DATA / "3dwf-full-fusion-meshes.json"
FULL = DATA / "3dwf-nested-sensor-shape-correction-meshes" / "meshes-and-measurements.json"
GATE = DATA / "3dwf-topology-gated-sensor-correction.json"
OUT = DATA / "3dwf-topology-gated-sensor-correction-meshes"


def main() -> None:
    base_data = json.loads(BASE.read_text(encoding="utf-8"))
    full_data = json.loads(FULL.read_text(encoding="utf-8"))
    gate_data = json.loads(GATE.read_text(encoding="utf-8"))
    faces = np.asarray(full_data["topology"], dtype=np.int64)
    base = {int(row["subject"]): np.asarray(row["positionsCm"], dtype=np.float64).reshape(-1, 3)
            for row in base_data["rows"]}
    corrected = {int(row["subject"]): np.asarray(row["positionsCm"], dtype=np.float64)
                 for row in full_data["meshes"]}
    gate_rows = {int(row["subject"]): row for row in gate_data["rows"]}
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for sid in sorted(base):
        b, c = base[sid], corrected[sid]
        alpha = float(gate_rows[sid]["topologyGateAlpha"])
        mesh = b + alpha * (c - b)
        ratio = float(np.linalg.norm(mesh[129] - mesh[358]) /
                      np.linalg.norm(mesh[133] - mesh[362]))
        path = OUT / f"subject-{sid:03d}.ply"
        trimesh.Trimesh(vertices=mesh, faces=faces, process=False).export(path)
        rows.append({"subject": sid, "alpha": alpha, "ratioPrediction": ratio,
                     "ply": path.name, "positionsCm": mesh.tolist()})
    ratios = np.asarray([r["ratioPrediction"] for r in rows])
    output = {"dataset": "3DWF", "method": gate_data["method"],
              "coordinateUnits": "centimeters in the original Face Studio mesh frame",
              "topology": faces.tolist(), "n": len(rows),
              "meanMeshDerivedAlarWidthToIod": float(ratios.mean()),
              "medianMeshDerivedAlarWidthToIod": float(np.median(ratios)),
              "ratioAccuracyScored": False, "meshes": rows}
    out_file = OUT / "meshes-and-measurements.json"
    out_file.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out_file), "plyDirectory": str(OUT), "n": len(rows),
                      "meanRatioPrediction": output["meanMeshDerivedAlarWidthToIod"],
                      "medianRatioPrediction": output["medianMeshDerivedAlarWidthToIod"]}, indent=2))


if __name__ == "__main__":
    main()
