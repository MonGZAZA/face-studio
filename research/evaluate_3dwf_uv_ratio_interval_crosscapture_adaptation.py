"""Cross-capture scalar adaptation for the frozen UV-input 3DWF ratio method.

Each Pan Shot cohort supplies only one global scalar calibration. The other
cohort is held out for evaluation. The source scalar minimizes expected ratio
APE under a uniform distribution across each source subject's annotated
reference interval.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
SOURCE = DATA / "3dwf-uv-input-ratio-panshot-transfer.json"
OUT = DATA / "3dwf-uv-ratio-interval-crosscapture-adaptation.json"
MESH_DIR = DATA / "3dwf-uv-ratio-interval-crosscapture-meshes"
UV_ROOTS = {
    "pan-shot-final": DATA / "dense-benchmark" / "uvfacefusion" / "pan-shot-final-all" / "subjects",
    "pan-shot-fresh": DATA / "dense-benchmark" / "uvfacefusion" / "pan-shot-fresh-all" / "subjects",
}
sys.path.insert(0, str(ROOT / "research"))

from dense_ply_io import read_ply, write_ply, TriangleMesh  # noqa: E402
from experiment_native_uvfacefusion_ratio_warp_3dmdlab import local_width_warp  # noqa: E402
from experiment_surface_mesh_uv_ratio_hybrid import mesh_quality  # noqa: E402
from score_dense_benchmark import measure, reference_anchors  # noqa: E402


def expected_interval_ape(prediction: np.ndarray, lower: np.ndarray,
                          upper: np.ndarray) -> np.ndarray:
    """Mean |prediction / truth - 1| over a uniform truth interval."""
    pred = np.asarray(prediction, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    width = hi - lo
    log_range = np.log(hi / lo)
    below = 1.0 - pred * log_range / width
    above = pred * log_range / width - 1.0
    inside = (pred * np.log(pred / lo) - (pred - lo) +
              (hi - pred) - pred * np.log(hi / pred)) / width
    return np.where(pred <= lo, below, np.where(pred >= hi, above, inside)) * 100.0


def fit_interval_scalar(rows: list[dict], grid: np.ndarray) -> tuple[float, np.ndarray]:
    candidate = np.asarray([row["candidateRatioFromWarpedMesh"] for row in rows])
    intervals = np.asarray([row["referenceInterval"] for row in rows])
    predictions = candidate[None, :] * grid[:, None]
    losses = expected_interval_ape(predictions, intervals[:, 0][None, :], intervals[:, 1][None, :])
    mean_loss = losses.mean(axis=1)
    return float(grid[int(mean_loss.argmin())]), mean_loss


def midpoint_mape(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(np.abs(prediction / truth - 1.0) * 100.0))


def midpoint_comparison(candidate: np.ndarray, baseline: np.ndarray,
                        truth: np.ndarray, seed: int) -> dict:
    delta = np.abs(candidate / truth - 1.0) * 100 - np.abs(baseline / truth - 1.0) * 100
    rng = np.random.default_rng(seed)
    boot = rng.choice(delta, (100_000, len(delta)), replace=True).mean(axis=1)
    signs = np.asarray([[1 if mask & (1 << i) else -1 for i in range(len(delta))]
                        for mask in range(1 << len(delta))], dtype=np.float64)
    pvalue = float(np.mean(np.abs((signs * delta).mean(axis=1)) >= abs(delta.mean()) - 1e-12))
    return {
        "candidateMinusBaselineMapePp": float(delta.mean()),
        "subjectBootstrapCi95Pp": [float(x) for x in np.quantile(boot, [.025, .975])],
        "exactTwoSidedSignFlipP": pvalue,
        "subjectsCandidateLower": int((delta < 0).sum()),
        "subjects": int(len(delta)),
        "perSubjectDeltaPp": delta.tolist(),
    }


def interval_comparison(candidate: np.ndarray, baseline: np.ndarray,
                        intervals: np.ndarray, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    truth_draws = rng.uniform(intervals[:, 0], intervals[:, 1],
                              size=(100_000, len(candidate)))
    delta = (np.abs(candidate[None, :] / truth_draws - 1) -
             np.abs(baseline[None, :] / truth_draws - 1)) * 100
    robust_wins = robust_losses = ambiguous = 0
    for prediction, base, (lo, hi) in zip(candidate, baseline, intervals, strict=True):
        points = [lo, hi]
        points.extend(x for x in (prediction, base) if lo <= x <= hi)
        paired = [abs(prediction / x - 1) - abs(base / x - 1) for x in points]
        if max(paired) < -1e-12:
            robust_wins += 1
        elif min(paired) > 1e-12:
            robust_losses += 1
        else:
            ambiguous += 1
    return {
        "meanUniformIntervalSampledDeltaPp": float(delta.mean()),
        "uniformIntervalSampledCi95Pp": [float(x) for x in np.quantile(delta.mean(axis=1), [.025, .975])],
        "candidateWinsForEveryAllowedTruth": robust_wins,
        "candidateLosesForEveryAllowedTruth": robust_losses,
        "intervalDependentOrTied": ambiguous,
        "subjects": int(len(candidate)),
    }


def joint_source_target_bootstrap(source_rows: list[dict], target_rows: list[dict],
                                  factor_grid: np.ndarray, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    target_candidate = np.asarray([row["candidateRatioFromWarpedMesh"] for row in target_rows])
    target_truth = np.asarray([row["referenceMidpoint"] for row in target_rows])
    target_face = np.asarray([row["faceStudioRatio"] for row in target_rows])
    source_factors = np.empty(3000, dtype=np.float64)
    target_deltas = np.empty(3000, dtype=np.float64)
    for draw in range(3000):
        source_indices = rng.integers(0, len(source_rows), len(source_rows))
        factor, _ = fit_interval_scalar([source_rows[i] for i in source_indices], factor_grid)
        target_indices = rng.integers(0, len(target_rows), len(target_rows))
        pred = target_candidate[target_indices] * factor
        truth = target_truth[target_indices]
        face = target_face[target_indices]
        source_factors[draw] = factor
        target_deltas[draw] = midpoint_mape(pred, truth) - midpoint_mape(face, truth)
    return {
        "replicates": int(len(source_factors)),
        "sourceScalarBootstrapPercentiles": [float(x) for x in np.quantile(source_factors, [.025, .5, .975])],
        "jointSourceAndTargetSubjectBootstrapCandidateMinusFaceStudioPp": [
            float(x) for x in np.quantile(target_deltas, [.025, .5, .975])],
        "jointBootstrapFractionCandidateBetterThanFaceStudio": float(np.mean(target_deltas < 0)),
    }


def main() -> None:
    source_data = json.loads(SOURCE.read_text(encoding="utf-8"))
    rows_by_cohort = {
        cohort: [row for row in source_data["perSubject"] if row["dataset"] == cohort]
        for cohort in source_data["datasets"]
    }
    grid = np.linspace(0.5, 1.75, 5001)
    sigma = float(source_data["trainingProtocol"]["warpSupportSigmaEyeWidth"])
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uv_tex = np.load(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    uv_anchors = reference_anchors(uv_template, uv_faces, uv_tex)
    MESH_DIR.mkdir(exist_ok=True)
    results = {}
    for source_name, target_name in (("pan-shot-final", "pan-shot-fresh"),
                                     ("pan-shot-fresh", "pan-shot-final")):
        source_rows = rows_by_cohort[source_name]
        target_rows = rows_by_cohort[target_name]
        scalar, source_loss_curve = fit_interval_scalar(source_rows, grid)
        candidate = np.asarray([row["candidateRatioFromWarpedMesh"] * scalar for row in target_rows])
        truth = np.asarray([row["referenceMidpoint"] for row in target_rows])
        intervals = np.asarray([row["referenceInterval"] for row in target_rows])
        face = np.asarray([row["faceStudioRatio"] for row in target_rows])
        uv = np.asarray([row["uvFaceFusionRatio"] for row in target_rows])
        raw_candidate = np.asarray([row["candidateRatioFromWarpedMesh"] for row in target_rows])
        candidate_rows = []
        for index, row in enumerate(target_rows):
            path = UV_ROOTS[target_name] / str(row["subject"]) / "result.ply"
            base, faces = read_ply(path)
            warped, warp_alpha = local_width_warp(base, faces, uv_anchors, float(candidate[index]), sigma)
            _, anchor_points = measure(base, uv_anchors)
            iwd = float(np.linalg.norm(anchor_points[2] - anchor_points[3]))
            quality = mesh_quality(base, warped, faces)
            mesh_path = MESH_DIR / f"source-{source_name}-{target_name}-{int(row['subject']):03d}.ply"
            write_ply(mesh_path, TriangleMesh(warped, faces))
            candidate_rows.append({
                "subject": int(row["subject"]),
                "referenceMidpoint": float(truth[index]),
                "referenceInterval": intervals[index].tolist(),
                "faceStudioRatio": float(face[index]),
                "uvFaceFusionRatio": float(uv[index]),
                "uncalibratedRatioCandidate": float(raw_candidate[index]),
                "intervalCalibratedRatioCandidate": float(candidate[index]),
                "warpAlpha": float(warp_alpha),
                "rmsVertexDisplacementIwd": float(np.sqrt(np.mean(np.sum((warped - base) ** 2, axis=1))) / iwd),
                "meshQuality": quality,
                "mesh": str(mesh_path.relative_to(DATA)),
            })
        results[f"{source_name}_to_{target_name}"] = {
            "sourceSubjects": len(source_rows),
            "targetSubjects": len(target_rows),
            "sourceScalar": scalar,
            "sourceExpectedIntervalMapeAtSelectedScalar": float(source_loss_curve.min()),
            "sourceScalarSelection": "Minimize mean expected APE assuming each source reference is uniformly distributed over its published interval; target labels are not used.",
            "targetMidpointMapePercent": {
                "intervalCalibratedCandidate": midpoint_mape(candidate, truth),
                "uncalibratedCandidate": midpoint_mape(raw_candidate, truth),
                "faceStudio": midpoint_mape(face, truth),
                "uvFaceFusion": midpoint_mape(uv, truth),
            },
            "candidateMinusFaceStudio": {
                "midpoint": midpoint_comparison(candidate, face, truth, 20261251),
                "referenceIntervals": interval_comparison(candidate, face, intervals, 20261252),
            },
            "candidateMinusUvFaceFusion": {
                "midpoint": midpoint_comparison(candidate, uv, truth, 20261253),
                "referenceIntervals": interval_comparison(candidate, uv, intervals, 20261254),
            },
            "candidateMinusUncalibrated": midpoint_comparison(candidate, raw_candidate, truth, 20261255),
            "jointSourceTargetBootstrapVsFaceStudio": joint_source_target_bootstrap(
                source_rows, target_rows, grid, 20261256),
            "meanRmsVertexDisplacementIwd": float(np.mean([r["rmsVertexDisplacementIwd"] for r in candidate_rows])),
            "allMeshesPassTopologyChecks": all(r["meshQuality"]["degenerate"] == 0 and
                                                 r["meshQuality"]["orientationFlips"] == 0 and
                                                 r["meshQuality"]["areaRatioBelow0_1"] == 0 and
                                                 r["meshQuality"]["areaRatioAbove10"] == 0 for r in candidate_rows),
            "perSubject": candidate_rows,
        }
    output = {
        "method": "One global scalar per source capture cohort, selected from source-only reference intervals, applied to the frozen 3DWF-on-UV ratio candidate, then evaluated on the other Pan Shot capture cohort.",
        "scalarSelectionAssumption": "Uniform distribution over each subject's declared reference interval; tested only as a sensitivity model because the true reference distribution is unknown.",
        "factorGrid": [float(grid[0]), float(grid[-1]), int(len(grid))],
        "cohorts": results,
        "limitations": [
            "Only 6 and 9 labeled target subjects are available; two cohorts come from the same broader Pan Shot project.",
            "Published ratio intervals are broad and interval-sampled effects can cross zero.",
            "This adapts a scalar ratio and deforms only local alar width; no independent scan-surface truth is available for Pan Shot.",
            "The source calibration requires labeled subjects from a prior capture cohort and is not a zero-shot phone improvement.",
        ],
    }
    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT.relative_to(ROOT)), "cohorts": {
        name: {key: block[key] for key in (
            "sourceScalar", "targetMidpointMapePercent", "candidateMinusFaceStudio",
            "candidateMinusUvFaceFusion", "jointSourceTargetBootstrapVsFaceStudio",
            "meanRmsVertexDisplacementIwd", "allMeshesPassTopologyChecks")}
        for name, block in results.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
