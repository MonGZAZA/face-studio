"""Transfer RealDenseFace-only anchor-corrected models to frozen 3dMDLab inputs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import canonical_fs
from score_realdenseface_anchor_corrected_shape import corrected_target, ratio
from score_realdenseface_dense_uv_correction import fit_model, measurements, predict, write_ply
from score_realdenseface_calibrated_uv_triangulation import DATA, TARGETS_PATH

ROOT = Path(__file__).resolve().parents[1]
FS_PATH = DATA / "3dmdlab-face-studio-meshes.json"
OUT = DATA / "3dmdlab-anchor-corrected-transfer.json"


def main() -> None:
    training = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))["datasets"]["train"]["rows"]
    source = np.asarray([row["positionsCm"] for row in training], dtype=np.float64)
    target = np.asarray([corrected_target(row).reshape(-1) for row in training], dtype=np.float64)
    cue = np.zeros((len(training), 468, 4), dtype=np.float64)
    _, faces = canonical_fs()
    inputs = json.loads(FS_PATH.read_text(encoding="utf-8"))
    out_dir = DATA / "3dmdlab-anchor-corrected-meshes"
    out_dir.mkdir(exist_ok=True)
    results = {}
    for label, rank in (("rank50_ridge10", 50), ("rank75_ridge10", 75)):
        model = fit_model(source, target, cue, 10., "coordinates", rank)
        rows = []
        for row in inputs["rows"]:
            raw = np.asarray(row["geometry"]["positionsCm"], dtype=np.float64).reshape(1, -1)
            positions = predict(model, raw, np.zeros((1, 468, 4), dtype=np.float64))[0].reshape(468, 3)
            filename = f"subject-{int(row['subject']):02d}-{label}.ply"
            write_ply(out_dir / filename, positions, faces)
            rows.append({"subject": int(row["subject"]), "positionsCm": positions.reshape(-1).tolist(),
                         "ratio": ratio(positions), "measurements": measurements(positions),
                         "meshPly": str((out_dir / filename).relative_to(DATA))})
        results[label] = rows
    output = {"dataset": "iBUG 3dMDLab real, external transfer pilot", "trainingDataset": "RealDenseFace-Ava256 train split only",
              "trainingSubjects": len(training), "trainingTarget": "closest registered scan surface target with four exact scan-atlas anchor endpoints",
              "ranks": {"rank50_ridge10": {"rank": 50, "ridge": 10.0}, "rank75_ridge10": {"rank": 75, "ridge": 10.0}},
              "inputManifestSha256": inputs["detectorInputManifestSha256"], "adaptedOn3dMDLab": False,
              "limitations": ["Four independent subjects and two views per subject.", "Two-view external inputs differ from the five-view RealDenseFace training replay.", "Results are exploratory and cannot establish state-of-the-art superiority."],
              "rowsByMethod": results}
    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "subjects": len(inputs["rows"]),
                      "meanRatios": {name: float(np.mean([r["ratio"] for r in rows])) for name, rows in results.items()}}, indent=2))


if __name__ == "__main__":
    main()
