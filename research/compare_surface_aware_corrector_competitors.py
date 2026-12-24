"""Compare the surface-aware corrector with matched RealDenseFace baselines."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from dense_ply_io import read_ply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
SOURCE = DATA / "realdenseface-shape-correction-predictions.json"
MESH_DIR = DATA / "skullptor-normal-estimator" / "surface-aware-projected-corrector-area-guard5-meshes"
OUTPUT_INPUT = DATA / "surface-aware-corrector-competitor-input.json"
OUTPUT_SCORE = DATA / "surface-aware-corrector-competitor-surface-score.json"


def paired(candidate: np.ndarray, baseline: np.ndarray, seed: int) -> dict:
    delta = np.asarray(candidate) - np.asarray(baseline)
    rng = np.random.default_rng(seed)
    boot = rng.choice(delta, size=(50_000, len(delta)), replace=True).mean(axis=1)
    return {"meanDifference": float(delta.mean()),
            "ci95": [float(x) for x in np.quantile(boot, [.025, .975])],
            "candidateBetter": int(np.sum(delta < 0)),
            "candidateWorse": int(np.sum(delta > 0))}


def main() -> None:
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    for row in source["rows"]:
        subject = int(row["subject"])
        vertices, _ = read_ply(MESH_DIR / f"validation-{subject:03d}.ply")
        if vertices.shape != (468, 3):
            raise ValueError(f"Subject {subject}: unexpected candidate topology {vertices.shape}")
        # The shared scorer expects centimeters and converts to millimeters.
        row["coordinateCorrectedPositionsCm"] = vertices.reshape(-1).tolist()
    OUTPUT_INPUT.write_text(json.dumps(source), encoding="utf-8")

    from score_realdenseface_shape_correction_surface import main as score_main
    import sys

    original_argv = sys.argv
    try:
        sys.argv = ["score_realdenseface_shape_correction_surface.py",
                    str(OUTPUT_INPUT), str(OUTPUT_SCORE)]
        score_main()
    finally:
        sys.argv = original_argv

    # The shared scorer's legacy paired table is for its pre-existing
    # "correction" field. This candidate is the newly injected
    # "coordinateCorrection" field, so compute its paired deltas explicitly.
    scored = json.loads(OUTPUT_SCORE.read_text(encoding="utf-8"))
    rows = scored["rows"]
    comparisons = {}
    for offset, baseline in enumerate(("raw", "UVFaceFusion", "VGGTFace")):
        block = {}
        for metric, field in (("wholeSurface", "surface"),
                              ("faceRegionSurface", "faceRegionSurface"),
                              ("ratioMapePercent", "ratio")):
            if field == "ratio":
                candidate = np.asarray([abs(r["coordinateCorrection"]["ratio"] /
                                             r["referenceRatio"] - 1) * 100 for r in rows])
                other = np.asarray([abs(r[baseline]["ratio"] /
                                         r["referenceRatio"] - 1) * 100 for r in rows])
            else:
                candidate = np.asarray([r["coordinateCorrection"][field]["mean_mm"] for r in rows])
                other = np.asarray([r[baseline][field]["mean_mm"] for r in rows])
            block[metric] = {"candidateMean": float(candidate.mean()),
                             "baselineMean": float(other.mean()),
                             "paired": paired(candidate, other, 20261280 + offset * 10 + len(metric))}
        comparisons[baseline] = block
    scored["surfaceAwareCandidateComparisons"] = comparisons
    OUTPUT_SCORE.write_text(json.dumps(scored, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
