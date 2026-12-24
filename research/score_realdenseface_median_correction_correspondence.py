"""Compare the median-subset pipeline against the best five-view model on matched scan-mapped vertices."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from score_realdenseface_anchor_corrected_shape import corrected_target, ratio
from score_realdenseface_dense_uv_correction import measurements
from score_realdenseface_shape_correction_surface import similarity_transform

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
CANDIDATE = DATA / "realdenseface-median-dense-correction-predictions.json"
BASELINE = DATA / "realdenseface-anchor-corrected-dense-shape-cues-predictions.json"
OUT = DATA / "realdenseface-median-correction-correspondence-score.json"
ANCHORS = np.asarray([129, 358, 133, 362], dtype=np.int64)
NOSE = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327], dtype=np.int64)


def ci(values: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, (50_000, len(values)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(samples, [0.025, 0.975])]


def score_prediction(pred_cm: np.ndarray, ref: dict, target_row: dict) -> dict:
    source_mm = np.asarray(target_row["positionsCm"], dtype=np.float64).reshape(468, 3) * 10
    truth_local_mm = corrected_target(target_row).reshape(468, 3) * 10
    scan_anchors = np.asarray(target_row["referencePointsWorld"], dtype=np.float64)
    truth_r, truth_s, truth_t = similarity_transform(source_mm[ANCHORS], scan_anchors)
    truth_world = truth_s * truth_local_mm @ truth_r + truth_t

    pred_local_mm = np.asarray(pred_cm, dtype=np.float64).reshape(468, 3) * 10
    pred_r, pred_s, pred_t = similarity_transform(pred_local_mm[ANCHORS], scan_anchors)
    pred_world = pred_s * pred_local_mm @ pred_r + pred_t
    vertex_error = np.linalg.norm(pred_world - truth_world, axis=1)
    pred_measure = measurements(pred_world / 10)
    truth_measure = measurements(truth_world / 10)
    return {
        "wholeVertexMeanMm": float(vertex_error.mean()),
        "nose12VertexMeanMm": float(vertex_error[NOSE].mean()),
        "ratioApePercent": float(abs(ratio(pred_local_mm / 10) / float(ref["referenceRatio"]) - 1) * 100),
        "measurementMaeMm": {key: abs(pred_measure[key] - truth_measure[key]) * 10
                             for key in ("alarWidthCm", "noseLengthCm", "nasalHeightCm", "noseDepthCm")},
    }


def main() -> None:
    target_data = json.loads(TARGETS.read_text(encoding="utf-8"))
    candidate_data = json.loads(CANDIDATE.read_text(encoding="utf-8"))
    baseline_data = json.loads(BASELINE.read_text(encoding="utf-8"))
    targets = {int(r["subject"]): r for r in target_data["datasets"]["validation"]["rows"]}
    candidates = {int(r["subject"]): r for r in candidate_data["rows"]}
    baselines = {int(r["subject"]): r for r in baseline_data["rows"]}
    subjects = sorted(set(targets) & set(candidates) & set(baselines))
    rows = []
    for sid in subjects:
        target = targets[sid]
        ref = target
        rows.append({"subject": sid,
                     "medianSubsetCorrection": score_prediction(candidates[sid]["blendedPositionsCm"], ref, target),
                     "fiveViewDenseCorrection": score_prediction(baselines[sid]["blendedPositionsCm"], ref, target)})

    metrics = ["wholeVertexMeanMm", "nose12VertexMeanMm", "ratioApePercent"]
    summary = {}
    for metric_index, metric in enumerate(metrics):
        new = np.asarray([r["medianSubsetCorrection"][metric] for r in rows])
        old = np.asarray([r["fiveViewDenseCorrection"][metric] for r in rows])
        delta = new - old
        summary[metric] = {"medianSubsetMean": float(new.mean()), "fiveViewDenseCorrectionMean": float(old.mean()),
                           "pairedDifferenceCandidateMinusBaseline": float(delta.mean()),
                           "pairedSubjectBootstrap95": ci(delta, 20261231 + metric_index),
                           "candidateBetterCount": int(np.sum(delta < 0)), "candidateWorseCount": int(np.sum(delta > 0))}
    names = ("alarWidthCm", "noseLengthCm", "nasalHeightCm", "noseDepthCm")
    summary["measurementMaeMm"] = {}
    for metric_index, name in enumerate(names):
        new = np.asarray([r["medianSubsetCorrection"]["measurementMaeMm"][name] for r in rows])
        old = np.asarray([r["fiveViewDenseCorrection"]["measurementMaeMm"][name] for r in rows])
        delta = new - old
        summary["measurementMaeMm"][name] = {"medianSubsetMeanMm": float(new.mean()),
            "fiveViewDenseCorrectionMeanMm": float(old.mean()), "pairedDifferenceMm": float(delta.mean()),
            "pairedSubjectBootstrap95Mm": ci(delta, 20261241 + metric_index)}
    result = {"dataset": "RealDenseFace-Ava256 held-out validation", "subjects": subjects,
              "protocol": "Both reconstructed meshes are independently similarity-aligned using the same four scan-derived alar/inner-eye anchors, then compared at the same 468 scan-mapped target vertices. No target-derived fitting beyond the four fixed alignment anchors. Nose group is the 12-vertex set in the view-subset scan evaluator. Ratio and measurements are derived from the aligned output mesh. This is a correspondence-based scan-mapped metric, not raw-scan point-to-surface distance.",
              "comparison": "Median of all 26 two-or-more-view Face Studio subsets plus scan-supervised dense correction versus the strongest existing five-view scan-supervised dense correction.",
              "summary": summary, "perSubject": rows}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
