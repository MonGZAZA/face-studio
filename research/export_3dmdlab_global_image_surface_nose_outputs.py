"""Export paired research meshes and mesh-derived measurements for 3dMDLab."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from dense_ply_io import write_ply
import experiment_normal_guided_local_alar_correction as alar

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "research-data" / "skullptor-normal-estimator" / "3dmdlab-global-image-surface-nose-corrector.json"
DEST = ROOT / "research-output" / "global-image-surface-nose-corrector-3dmdlab"
MEASUREMENTS = DEST / "mesh-measurements.json"


def measurements_cm(vertices: np.ndarray) -> dict:
    alar_width = float(np.linalg.norm(vertices[129] - vertices[358]))
    iod = float(np.linalg.norm(vertices[133] - vertices[362]))
    length = float(np.linalg.norm(vertices[168] - vertices[4]))
    height = float(np.linalg.norm(vertices[168] - vertices[2]))
    return {
        "coordinateUnit": "cm",
        "alarWidthCm": alar_width,
        "innerCanthalDistanceCm": iod,
        "alarWidthOverInnerCanthal": alar_width / max(iod, 1e-12),
        "noseLengthNasion168ToPronasale4Cm": length,
        "nasalHeightNasion168ToSubnasale2Cm": height,
        "noseLengthOverInnerCanthal": length / max(iod, 1e-12),
        "nasalHeightOverInnerCanthal": height / max(iod, 1e-12),
    }


def main() -> None:
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    DEST.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, mesh in sorted(data["predictedMeshes"].items(), key=lambda pair: int(pair[0])):
        sid = int(key)
        faces = np.asarray(mesh["faces"], dtype=np.int64)
        baseline = np.asarray(mesh["baselineCm"], dtype=np.float64)
        candidate = np.asarray(mesh["refinedCm"], dtype=np.float64)
        base_path = DEST / f"subject-{sid:03d}-face-studio.ply"
        cand_path = DEST / f"subject-{sid:03d}-nose-corrector.ply"
        write_ply(base_path, SimpleNamespace(vertices=baseline, triangles=faces))
        write_ply(cand_path, SimpleNamespace(vertices=candidate, triangles=faces))
        rows.append({
            "subject": sid,
            "baselinePly": base_path.name,
            "candidatePly": cand_path.name,
            "baselineMeasurements": measurements_cm(baseline),
            "candidateMeasurements": measurements_cm(candidate),
            "meshQuality": alar.mesh_quality(baseline, candidate, faces),
        })
    report = {
        "dataset": "iBUG 3dMDLab paired real-photo/3D-scan diagnostic cohort",
        "independentSubjects": len(rows),
        "meshTopology": "Face Studio 468-vertex topology; triangle connectivity preserved",
        "coordinateUnit": "centimeters in PLY vertex coordinates",
        "measurementConventions": {
            "alarWidth": "Euclidean distance between MediaPipe vertices 129 and 358",
            "innerCanthalDistance": "Euclidean distance between vertices 133 and 362",
            "noseLength": "Euclidean distance from bridge root vertex 168 to pronasale vertex 4",
            "nasalHeight": "Euclidean distance from bridge root vertex 168 to subnasale vertex 2",
            "ratios": "Each numerator divided by same-mesh inner-canthal distance",
        },
        "sourceTransfer": str(SOURCE.relative_to(ROOT)),
        "rows": rows,
    }
    MEASUREMENTS.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"outputDirectory": str(DEST), "measurementFile": str(MEASUREMENTS),
                      "subjects": len(rows), "qualityTotals": {
                          key: sum(row["meshQuality"][key] for row in rows)
                          for key in rows[0]["meshQuality"]}}, indent=2))


if __name__ == "__main__":
    main()
