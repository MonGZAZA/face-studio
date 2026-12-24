"""Preserve Face Studio's base mesh and apply a same-input UVFaceFusion ratio prior."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from dense_ply_io import read_ply, write_ply
from evaluate_realdenseface_corrector_on_ast import score
from score_3dmdlab_face_studio_surface import apply_ratio_to_mesh
from score_realdenseface_dense_surface_shape_cues import canonical_fs
from score_realdenseface_dense_uv_correction import measurements

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
REAL_SOURCE = DATA / "realdenseface-shape-correction-predictions.json"
REAL_COMPARISON = DATA / "surface-aware-corrector-competitor-surface-score.json"
AST_PRIOR = DATA / "dense-benchmark" / "two-view-nasal-patch-ast-transfer.json"
AST_BASE = DATA / "five-view-mesh-predictions.json"
AST_TRUTH = DATA / "ast-face" / "registered.f32"
OUT_DIR = DATA / "dense-benchmark" / "facestudio-base-uv-ratio-hybrid"
RESULT = OUT_DIR / "results.json"
REAL_SCORE_INPUT = OUT_DIR / "realdenseface-score-input.json"
REAL_SCORE = OUT_DIR / "realdenseface-score.json"
REAL_MESH_DIR = OUT_DIR / "realdenseface-meshes"
AST_MESH_DIR = OUT_DIR / "ast-meshes"


def paired_delta(candidate: np.ndarray, baseline: np.ndarray, seed: int) -> dict:
    delta = np.asarray(candidate, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(delta, size=(50_000, len(delta)), replace=True).mean(axis=1)
    return {"meanCandidateMinusBaseline": float(delta.mean()),
            "bootstrap95CI": [float(x) for x in np.quantile(draws, [.025, .975])],
            "subjectsImproved": int(np.sum(delta < 0)), "subjectsWorse": int(np.sum(delta > 0)),
            "subjectsTied": int(np.sum(delta == 0))}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REAL_MESH_DIR.mkdir(parents=True, exist_ok=True)
    AST_MESH_DIR.mkdir(parents=True, exist_ok=True)
    source = json.loads(REAL_SOURCE.read_text(encoding="utf-8"))
    real_baselines = {int(r["subject"]): r for r in json.loads(REAL_COMPARISON.read_text(encoding="utf-8"))["rows"]}
    _, faces = canonical_fs()
    real_rows = []
    for row in source["rows"]:
        sid = int(row["subject"])
        base = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3)
        prior = float(real_baselines[sid]["UVFaceFusion"]["ratio"])
        hybrid = apply_ratio_to_mesh(base, prior)
        row["coordinateCorrectedPositionsCm"] = hybrid.reshape(-1).tolist()
        mesh_path = REAL_MESH_DIR / f"subject-{sid:03d}.ply"
        write_ply(mesh_path, SimpleNamespace(vertices=hybrid, triangles=faces))
        real_rows.append({"subject": sid, "mesh": str(mesh_path.relative_to(DATA)),
                          "uvFaceFusionRatioPrior": prior,
                          "meshDerivedMeasurementsCm": measurements(hybrid.reshape(-1))})
    REAL_SCORE_INPUT.write_text(json.dumps(source), encoding="utf-8")
    from score_realdenseface_shape_correction_surface import main as score_main
    old = sys.argv
    try:
        sys.argv = ["score_realdenseface_shape_correction_surface.py", str(REAL_SCORE_INPUT), str(REAL_SCORE)]
        score_main()
    finally:
        sys.argv = old
    real_scored = json.loads(REAL_SCORE.read_text(encoding="utf-8"))["rows"]
    real_summary = {}
    real_comparisons = {}
    for method in ("raw", "UVFaceFusion", "VGGTFace", "coordinateCorrection"):
        real_summary[method] = {
            "wholeSurfaceMeanMm": float(np.mean([r[method]["surface"]["mean_mm"] for r in real_scored])),
            "faceRegionSurfaceMeanMm": float(np.mean([r[method]["faceRegionSurface"]["mean_mm"] for r in real_scored])),
            "ratioMapePercent": float(np.mean([abs(r[method]["ratio"] / r["referenceRatio"] - 1) * 100 for r in real_scored])),
        }
    for baseline in ("raw", "UVFaceFusion", "VGGTFace"):
        real_comparisons[baseline] = {}
        for metric, field, transform in (
            ("wholeSurfaceMm", "surface", lambda x: x["mean_mm"]),
            ("faceRegionSurfaceMm", "faceRegionSurface", lambda x: x["mean_mm"]),
            ("ratioMapePercent", "ratio", lambda x: abs(x / 1.0 - 1) * 100),
        ):
            if field == "ratio":
                candidate_values = np.asarray([abs(r["coordinateCorrection"]["ratio"] / r["referenceRatio"] - 1) * 100 for r in real_scored])
                baseline_values = np.asarray([abs(r[baseline]["ratio"] / r["referenceRatio"] - 1) * 100 for r in real_scored])
            else:
                candidate_values = np.asarray([transform(r["coordinateCorrection"][field]) for r in real_scored])
                baseline_values = np.asarray([transform(r[baseline][field]) for r in real_scored])
            real_comparisons[baseline][metric] = paired_delta(candidate_values, baseline_values,
                                                               20261240 + len(real_comparisons[baseline]))

    ast_prior_rows = {int(r["subject"]): r for r in json.loads(AST_PRIOR.read_text(encoding="utf-8"))["rows"]}
    ast_base_rows = {int(r["subject"]): r for r in json.loads(AST_BASE.read_text(encoding="utf-8"))["rows"]}
    truth = np.fromfile(AST_TRUTH, "<f4").reshape(-1, 468, 3)
    ast_rows, ast_scores = [], []
    for sid in sorted(set(ast_prior_rows) & set(ast_base_rows)):
        base = np.asarray(ast_base_rows[sid]["currentFiveViewFusion"], dtype=np.float64).reshape(468, 3)
        prior = float(ast_prior_rows[sid]["UVFaceFusion"]["widthIwdRatio"])
        hybrid = apply_ratio_to_mesh(base, prior)
        hybrid_score = score(hybrid, truth[sid])
        mesh_path = AST_MESH_DIR / f"subject-{sid:03d}.ply"
        write_ply(mesh_path, SimpleNamespace(vertices=hybrid, triangles=faces))
        ast_rows.append({"subject": sid, "mesh": str(mesh_path.relative_to(DATA)),
                         "uvFaceFusionRatioPrior": prior,
                         "meshDerivedMeasurementsCm": measurements(hybrid.reshape(-1)),
                         "FaceStudio": score(base, truth[sid]),
                         "UVFaceFusion": ast_prior_rows[sid]["UVFaceFusion"],
                         "hybrid": hybrid_score})
        ast_scores.append(hybrid_score)
    ast_summary = {key: float(np.mean([r["hybrid"][key] for r in ast_rows])) for key in ast_rows[0]["hybrid"]}
    ast_comparisons = {baseline: {
        metric: paired_delta(np.asarray([r["hybrid"][metric] for r in ast_rows]),
                             np.asarray([r[baseline][metric] for r in ast_rows]),
                             20261260 + index)
        for index, metric in enumerate(("whole468MeanErrorMm", "nose12MeanErrorMm",
                                        "widthIwdRatioApePercent", "noseLengthMaeMm", "noseHeightMaeMm"))}
        for baseline in ("FaceStudio", "UVFaceFusion")}
    result = {
        "method": "Face Studio base mesh + local Gaussian alar warp to same-input UVFaceFusion width/IOD ratio",
        "ratioSource": "same exact input photos; no scan labels used to construct either cohort's hybrid mesh",
        "warp": "existing local Gaussian warp centered on each alar anchor, sigma 0.12 times interocular distance; target ratio verified from final mesh",
        "realDenseFace": {"subjects": len(real_scored), "summary": real_summary, "paired": real_comparisons,
                          "rows": real_rows},
        "astFace": {"subjects": len(ast_rows), "summary": ast_summary, "paired": ast_comparisons,
                    "rows": ast_rows},
        "limitations": ["RealDenseFace validation identities have been reused in prior research and are not a fresh final test.",
                        "AST-Face is controlled-render and has been used in other project experiments.",
                        "The hybrid inherits UVFaceFusion's ratio estimate by construction; its ratio MAPE is not an independent predictor improvement.",
                        "This test evaluates a mesh/measurement Pareto construction, not a newly trained model."],
    }
    RESULT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"realDenseFace": {"subjects": result["realDenseFace"]["subjects"], "summary": real_summary, "paired": real_comparisons},
                      "astFace": {"subjects": result["astFace"]["subjects"], "summary": ast_summary, "paired": ast_comparisons}}, indent=2))


if __name__ == "__main__":
    main()
