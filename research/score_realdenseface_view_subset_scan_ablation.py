"""Training-selected view subsets scored on scan-mapped RealDenseFace geometry."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from score_realdenseface_anchor_corrected_shape import corrected_target, ratio
from score_realdenseface_dense_uv_correction import measurements, write_ply
from score_realdenseface_shape_correction_surface import similarity_transform
from benchmark_uv_surface_projection import canonical_fs

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
PRED = DATA / "realdenseface-view-subset-scan-ablation.json"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
TWO_VIEW = DATA / "realdenseface-two-view-shape-inputs.json"
NOSE = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327], dtype=np.int64)
ANCHORS = np.asarray([129, 358, 133, 362], dtype=np.int64)


def bootstrap(values: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    sample = values[rng.integers(0, len(values), (50_000, len(values)))].mean(axis=1)
    return [float(x) for x in np.quantile(sample, [.025, .975])]


def summarize(predictions: dict[int, np.ndarray], targets: dict[int, dict]) -> dict:
    ids = sorted(predictions)
    rows = []
    for sid in ids:
        pred = predictions[sid].reshape(468, 3)
        target_row = targets[sid]
        source = np.asarray(target_row["positionsCm"], dtype=np.float64).reshape(468, 3) * 10.
        truth_local = corrected_target(target_row).reshape(468, 3) * 10.
        scan_anchors = np.asarray(target_row["referencePointsWorld"], dtype=np.float64)
        base_rotation, base_scale, base_translation = similarity_transform(source[ANCHORS], scan_anchors)
        truth_world = base_scale * truth_local @ base_rotation + base_translation
        pred_mm = pred * 10.
        pred_rotation, pred_scale, pred_translation = similarity_transform(pred_mm[ANCHORS], scan_anchors)
        pred_world = pred_scale * pred_mm @ pred_rotation + pred_translation
        error = np.linalg.norm(pred_world - truth_world, axis=1)
        pred_measure = measurements(pred_world / 10.)
        true_measure = measurements(truth_world / 10.)
        ref_ratio = float(target_row["referenceRatio"])
        rows.append({
            "subject": sid,
            "wholeVertexMeanMm": float(error.mean()),
            "nose12VertexMeanMm": float(error[NOSE].mean()),
            "alarRatioApePercent": abs(ratio(pred) / ref_ratio - 1.) * 100.,
            "measurementMaeMm": {k: abs(pred_measure[k] - true_measure[k]) * 10.
                                 for k in ("alarWidthCm", "noseLengthCm", "nasalHeightCm", "noseDepthCm")},
        })
    result = {"subjects": ids, "count": len(rows)}
    for key in ("wholeVertexMeanMm", "nose12VertexMeanMm", "alarRatioApePercent"):
        values = np.asarray([r[key] for r in rows])
        result[key] = {"mean": float(values.mean()), "median": float(np.median(values)),
                       "subjectBootstrap95": bootstrap(values, 26012 + len(key))}
    result["measurementMaeMm"] = {name: float(np.mean([r["measurementMaeMm"][name] for r in rows]))
                                   for name in rows[0]["measurementMaeMm"]}
    result["rows"] = rows
    return result


def main() -> None:
    source = json.loads(PRED.read_text(encoding="utf-8"))
    target_data = json.loads(TARGETS.read_text(encoding="utf-8"))
    target_sets = {split: {int(r["subject"]): r for r in target_data["datasets"][split]["rows"]}
                   for split in ("train", "validation")}
    candidates = source["candidateCount"]
    split_summaries = {}
    aggregation_summaries = {}
    score_rows = []
    for split in ("train", "validation"):
        output = []
        aggregation_output = []
        for candidate_index in range(candidates):
            items = source["datasets"][split]["rows"]
            config = items[0]["predictions"][candidate_index]
            prediction_by_id = {int(row["subject"]): np.asarray(row["predictions"][candidate_index]["positionsCm"], dtype=float)
                                for row in items}
            summary = summarize(prediction_by_id, target_sets[split])
            output.append({"id": config["id"], "views": config["views"], "viewCount": len(config["views"]), **summary})
        for label, keep in (
            ("median-all-subsets", lambda x: True),
            ("median-two-view-subsets", lambda x: len(x["views"]) == 2),
            ("median-three-view-subsets", lambda x: len(x["views"]) == 3),
            ("median-four-view-subsets", lambda x: len(x["views"]) == 4),
        ):
            prediction_by_id = {}
            for row in source["datasets"][split]["rows"]:
                selected_rows = [x for x in row["predictions"] if keep(x)]
                points = np.asarray([x["positionsCm"] for x in selected_rows], dtype=np.float64).reshape(-1, 468, 3)
                prediction_by_id[int(row["subject"])] = np.median(points, axis=0)
            aggregation_output.append({"id": label, "views": [], "viewCount": 0,
                                       **summarize(prediction_by_id, target_sets[split])})
        split_summaries[split] = output
        aggregation_summaries[split] = aggregation_output
        for row in output:
            score_rows.append({"split": split, "id": row["id"], "views": row["views"],
                               "viewCount": row["viewCount"],
                               "wholeVertexMeanMm": row["wholeVertexMeanMm"]["mean"],
                               "nose12VertexMeanMm": row["nose12VertexMeanMm"]["mean"],
                               "alarRatioApePercent": row["alarRatioApePercent"]["mean"],
                               "measurementMaeMm": row["measurementMaeMm"]})
    train_scores = split_summaries["train"]
    selected = {}
    for metric in ("wholeVertexMeanMm", "nose12VertexMeanMm", "alarRatioApePercent"):
        best = min(train_scores, key=lambda r: r[metric]["mean"])
        selected[metric] = {"id": best["id"], "views": best["views"],
                            "trainingMean": best[metric]["mean"]}
    val_by_id = {r["id"]: r for r in split_summaries["validation"]}
    selected_validation = {metric: val_by_id[choice["id"]]
                           for metric, choice in selected.items()}
    def paired(candidate_id: str, baseline_id: str, metric: str, seed: int) -> dict:
        left = next(x for x in split_summaries["validation"] if x["id"] == candidate_id)
        right = next(x for x in split_summaries["validation"] if x["id"] == baseline_id)
        left_by_id = {int(r["subject"]): float(r[metric]) for r in left["rows"]}
        right_by_id = {int(r["subject"]): float(r[metric]) for r in right["rows"]}
        ids = sorted(left_by_id.keys() & right_by_id.keys())
        delta = np.asarray([left_by_id[i] - right_by_id[i] for i in ids])
        return {"candidate": candidate_id, "baseline": baseline_id, "metric": metric,
                "subjects": len(ids), "candidateMean": float(np.mean([left_by_id[i] for i in ids])),
                "baselineMean": float(np.mean([right_by_id[i] for i in ids])),
                "candidateMinusBaseline": float(delta.mean()),
                "pairedBootstrap95": bootstrap(delta, seed),
                "candidateBetterCount": int(np.sum(delta < 0)), "candidateWorseCount": int(np.sum(delta > 0))}
    full_id = "0-1-2-3-4"
    ratio_id = selected["alarRatioApePercent"]["id"]
    geometry_id = selected["wholeVertexMeanMm"]["id"]
    paired_comparisons = {
        "trainSelectedGeometryVsFullFive": {
            metric: paired(geometry_id, full_id, metric, 26031 + len(metric))
            for metric in ("wholeVertexMeanMm", "nose12VertexMeanMm", "alarRatioApePercent")},
        "trainSelectedRatioVsFullFive": {
            metric: paired(ratio_id, full_id, metric, 26041 + len(metric))
            for metric in ("wholeVertexMeanMm", "nose12VertexMeanMm", "alarRatioApePercent")},
    }
    def paired_aggregation(method_id: str, baseline_id: str, metric: str, seed: int) -> dict:
        left = next(x for x in aggregation_summaries["validation"] if x["id"] == method_id)
        right = next(x for x in split_summaries["validation"] if x["id"] == baseline_id)
        def value(row: dict) -> float:
            if metric.startswith("measurement:"):
                return float(row["measurementMaeMm"][metric.split(":", 1)[1]])
            return float(row[metric])
        left_by_id = {int(r["subject"]): value(r) for r in left["rows"]}
        right_by_id = {int(r["subject"]): value(r) for r in right["rows"]}
        delta = np.asarray([left_by_id[i] - right_by_id[i] for i in sorted(left_by_id.keys() & right_by_id.keys())])
        return {"candidate": method_id, "baseline": baseline_id, "metric": metric,
                "candidateMean": float(np.mean(list(left_by_id.values()))),
                "baselineMean": float(np.mean(list(right_by_id.values()))),
                "candidateMinusBaseline": float(delta.mean()), "pairedBootstrap95": bootstrap(delta, seed),
                "candidateBetterCount": int(np.sum(delta < 0)), "candidateWorseCount": int(np.sum(delta > 0))}
    aggregation_comparisons = {
        method["id"]: {metric: paired_aggregation(method["id"], full_id, metric, 26051 + len(metric))
                       for metric in ("wholeVertexMeanMm", "nose12VertexMeanMm", "alarRatioApePercent",
                                      "measurement:alarWidthCm", "measurement:noseLengthCm",
                                      "measurement:nasalHeightCm", "measurement:noseDepthCm")}
        for method in aggregation_summaries["validation"]
    }
    _, fs_faces = canonical_fs()
    mesh_dir = DATA / "realdenseface-view-subset-scan-meshes"
    prediction_lookup = {int(r["subject"]): r for r in source["datasets"]["validation"]["rows"]}
    selected_predictions = {}
    for metric, choice in selected.items():
        candidate_id = choice["id"]
        if candidate_id in selected_predictions:
            continue
        out_dir = mesh_dir / candidate_id
        out_dir.mkdir(parents=True, exist_ok=True)
        prediction_rows = []
        for sid, item in sorted(prediction_lookup.items()):
            candidate = next(x for x in item["predictions"] if x["id"] == candidate_id)
            points_cm = np.asarray(candidate["positionsCm"], dtype=np.float64).reshape(468, 3)
            path = out_dir / f"subject-{sid:03d}.ply"
            write_ply(path, points_cm, fs_faces)
            prediction_rows.append({"subject": sid, "views": candidate["views"],
                                    "predictedAlarWidthOverInnerCanthal": ratio(points_cm),
                                    "measurements": measurements(points_cm),
                                    "meshPly": str(path.relative_to(DATA))})
        selected_predictions[candidate_id] = prediction_rows
    aggregation_mesh_outputs = {}
    mesh_dir = DATA / "realdenseface-view-subset-scan-meshes"
    for method in aggregation_summaries["validation"]:
        method_id = method["id"]
        out_dir = mesh_dir / method_id
        out_dir.mkdir(parents=True, exist_ok=True)
        outputs = []
        for item in source["datasets"]["validation"]["rows"]:
            selected_rows = [x for x in item["predictions"]
                             if method_id == "median-all-subsets" or
                             (method_id == "median-two-view-subsets" and len(x["views"]) == 2) or
                             (method_id == "median-three-view-subsets" and len(x["views"]) == 3) or
                             (method_id == "median-four-view-subsets" and len(x["views"]) == 4)]
            points_cm = np.median(np.asarray([x["positionsCm"] for x in selected_rows], dtype=float)
                                  .reshape(-1, 468, 3), axis=0)
            sid = int(item["subject"])
            path = out_dir / f"subject-{sid:03d}.ply"
            write_ply(path, points_cm, fs_faces)
            outputs.append({"subject": sid, "aggregation": method_id,
                            "predictedAlarWidthOverInnerCanthal": ratio(points_cm),
                            "measurements": measurements(points_cm),
                            "meshPly": str(path.relative_to(DATA))})
        aggregation_mesh_outputs[method_id] = outputs
    result = {
        "dataset": "RealDenseFace-Ava256 registered scan target mapped to Face Studio topology",
        "candidateSelection": "Select minimum training mean on the named metric over 26 fixed >=2-view subsets; validation identities are untouched. No joint scalar score is used.",
        "metricProtocol": "Mean corresponding-vertex Euclidean error after correcting target anchor coordinates to exact scan anchor positions; 12-vertex nasal group; mesh-derived alar-width/inner-canthal-distance APE against the four direct scan anchors. Measurement MAEs use mapped registered scan targets and are secondary diagnostics.",
        "trainingSubjects": len(target_sets["train"]), "validationSubjects": len(target_sets["validation"]),
        "selectedOnTraining": selected,
        "selectedCandidateValidation": selected_validation,
        "pairedComparisons": paired_comparisons,
        "scanFreeSubsetMedianAggregations": {"train": aggregation_summaries["train"],
                                             "validation": aggregation_summaries["validation"],
                                             "validationPairedVsFullFive": aggregation_comparisons,
                                             "validationMeshAndMeasurementOutputs": aggregation_mesh_outputs},
        "selectedValidationMeshAndMeasurementOutputs": selected_predictions,
        "allCandidateScores": {"train": split_summaries["train"], "validation": split_summaries["validation"]},
        "flatRows": score_rows,
    }
    out = DATA / "realdenseface-view-subset-scan-ablation-scores.json"
    out.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "train": result["trainingSubjects"],
                      "validation": result["validationSubjects"], "selected": selected,
                      "validation": {k: {"view": v["id"], "wholeMm": v["wholeVertexMeanMm"]["mean"],
                                         "noseMm": v["nose12VertexMeanMm"]["mean"],
                                         "ratioApe": v["alarRatioApePercent"]["mean"]}
                                     for k, v in selected_validation.items()}}, indent=2))


if __name__ == "__main__":
    main()
