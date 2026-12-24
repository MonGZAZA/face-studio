"""Test whether a UVFaceFusion ratio prior can be added to a scan-corrected mesh."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from dense_ply_io import read_ply, write_ply
from score_3dmdlab_face_studio_surface import apply_ratio_to_mesh
from score_realdenseface_dense_uv_correction import measurements

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
BASE = DATA / "skullptor-normal-estimator"
SOURCE = DATA / "realdenseface-shape-correction-predictions.json"
BASE_SCORE = DATA / "surface-aware-corrector-competitor-surface-score.json"
MESH_DIR = BASE / "surface-aware-projected-corrector-area-guard5-meshes"
OUT_DIR = DATA / "surface-mesh-uv-ratio-hybrid"
INPUT = OUT_DIR / "score-input.json"
SCORE = OUT_DIR / "matched-surface-score.json"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def mesh_quality(before: np.ndarray, after: np.ndarray, faces: np.ndarray) -> dict:
    a, b = before[faces], after[faces]
    n0 = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    n1 = np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0])
    area0 = np.linalg.norm(n0, axis=1)
    area1 = np.linalg.norm(n1, axis=1)
    return {
        "degenerate": int(np.sum(area1 < 1e-10)),
        "orientationFlips": int(np.sum(np.sum(n0 * n1, axis=1) < 0)),
        "areaRatioBelow0_1": int(np.sum(area1 / np.maximum(area0, 1e-12) < .1)),
        "areaRatioAbove10": int(np.sum(area1 / np.maximum(area0, 1e-12) > 10)),
    }


def paired(candidate: np.ndarray, baseline: np.ndarray, seed: int) -> dict:
    delta = np.asarray(candidate, dtype=float) - np.asarray(baseline, dtype=float)
    rng = np.random.default_rng(seed)
    boot = rng.choice(delta, size=(50_000, len(delta)), replace=True).mean(axis=1)
    return {"meanDifference": float(delta.mean()),
            "ci95": [float(x) for x in np.quantile(boot, [.025, .975])],
            "candidateBetter": int(np.sum(delta < 0)),
            "candidateWorse": int(np.sum(delta > 0))}


def main() -> None:
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    base_score = json.loads(BASE_SCORE.read_text(encoding="utf-8"))
    score_rows = {int(row["subject"]): row for row in base_score["rows"]}
    results = []
    for row in source["rows"]:
        subject = int(row["subject"])
        candidate, faces = read_ply(MESH_DIR / f"validation-{subject:03d}.ply")
        ratio_prior = float(score_rows[subject]["UVFaceFusion"]["ratio"])
        hybrid = apply_ratio_to_mesh(candidate, ratio_prior)
        row["coordinateCorrectedPositionsCm"] = hybrid.reshape(-1).tolist()
        quality = mesh_quality(candidate, hybrid, faces)
        m = measurements(hybrid)
        results.append({"subject": subject, "uvFaceFusionRatioPrior": ratio_prior,
                        "meshDerivedMeasurementsCm": m,
                        "meshQuality": quality,
                        "candidateMesh": f"subject-{subject:03d}.ply"})
        write_ply(OUT_DIR / f"subject-{subject:03d}.ply",
                  SimpleNamespace(vertices=hybrid, triangles=faces))
    INPUT.write_text(json.dumps(source), encoding="utf-8")
    old = sys.argv
    try:
        sys.argv = ["score_realdenseface_shape_correction_surface.py", str(INPUT), str(SCORE)]
        from score_realdenseface_shape_correction_surface import main as score_main
        score_main()
    finally:
        sys.argv = old
    scored = json.loads(SCORE.read_text(encoding="utf-8"))
    score_rows = scored["rows"]
    comparisons = {}
    for offset, baseline in enumerate(("raw", "UVFaceFusion", "VGGTFace")):
        block = {}
        for metric, field in (("wholeSurface", "surface"),
                              ("faceRegionSurface", "faceRegionSurface"),
                              ("ratioMapePercent", "ratio")):
            if field == "ratio":
                candidate_values = np.asarray([abs(r["coordinateCorrection"]["ratio"] /
                                                    r["referenceRatio"] - 1) * 100 for r in score_rows])
                baseline_values = np.asarray([abs(r[baseline]["ratio"] /
                                                   r["referenceRatio"] - 1) * 100 for r in score_rows])
            else:
                candidate_values = np.asarray([r["coordinateCorrection"][field]["mean_mm"] for r in score_rows])
                baseline_values = np.asarray([r[baseline][field]["mean_mm"] for r in score_rows])
            block[metric] = {"candidateMean": float(candidate_values.mean()),
                             "baselineMean": float(baseline_values.mean()),
                             "paired": paired(candidate_values, baseline_values,
                                              20261310 + offset * 10 + len(metric))}
        comparisons[baseline] = block
    result = {
        "method": "surface-aware corrector mesh plus local alar-width warp to same-input UVFaceFusion ratio",
        "isIndependentRatioPredictor": False,
        "ratioPrior": "UVFaceFusion prediction from the exact same input images; no scan labels used at inference",
        "localWarp": "existing Gaussian alar warp; sigma 0.12 times interocular distance",
        "matchedEvaluation": {"methods": scored["methods"],
                              "pairedCorrectionComparisons": scored["pairedCorrectionComparisons"],
                              "protocol": scored["protocol"]},
        "hybridCandidateComparisons": comparisons,
        "meshQualitySummary": {k: int(sum(r["meshQuality"][k] for r in results))
                               for k in results[0]["meshQuality"]},
        "rows": results,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
