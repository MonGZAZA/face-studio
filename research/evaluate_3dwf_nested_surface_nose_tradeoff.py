"""Nested subject-held-out ablation for scan-surface versus nasal-tip weighting.

3DWF references are low-resolution Kinect 2K point clouds, so this is a
sensor-supervised diagnostic, not a Faro scan or high-resolution scan claim.
All alpha and objective-weight selection occurs in the inner subject split.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from evaluate_3dwf_nested_sensor_shape_correction import (
    ALPHAS, ARCHIVE, DATA, FACE_TOPOLOGY, MESH_FILE, anchors, estimate_template_residual,
    fold_for, score, similarity, transform,
)
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks

OUT = DATA / "3dwf-nested-surface-nose-tradeoff.json"
NOSE_WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0)
SELECTION_SURFACE_SAMPLES = 16000


def selection_score(vertices: np.ndarray, faces: np.ndarray, cloud: np.ndarray,
                    marks: np.ndarray, sid: int) -> dict:
    """Fast deterministic sampled-surface proxy for inner-fold model selection."""
    sim = similarity(anchors(vertices), marks[[0, 1, 3]])
    aligned = transform(vertices, sim)
    mesh = trimesh.Trimesh(vertices=aligned, faces=faces, process=False)
    samples, _ = trimesh.sample.sample_surface(mesh, SELECTION_SURFACE_SAMPLES, seed=20261222 + sid)
    scan_to_mesh = cKDTree(samples).query(cloud, workers=-1)[0]
    mesh_to_scan = cKDTree(cloud).query(samples, workers=-1)[0]
    iod = float(np.linalg.norm(marks[0] - marks[1]))
    return {
        "symmetricMeanPercentIod": float((scan_to_mesh.mean() + mesh_to_scan.mean()) / (2 * iod) * 100),
        "noseTipErrorPercentIod": float(np.linalg.norm(aligned[1] - marks[2]) / iod * 100),
    }


def main() -> None:
    mesh_data = json.loads(MESH_FILE.read_text(encoding="utf-8"))
    topology = json.loads(FACE_TOPOLOGY.read_text(encoding="utf-8"))
    faces = np.asarray(topology["rows"][0]["triangles"], dtype=np.int64).reshape(-1, 3)
    records = {int(r["subject"]): {"vertices": np.asarray(r["positionsCm"], dtype=np.float64).reshape(-1, 3)}
               for r in mesh_data["rows"]}
    clouds, landmarks = {}, {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for sid in records:
            clouds[sid] = parse_cloud(archive, sid)
            landmarks[sid] = parse_landmarks(archive, sid)
    folds = {k: sorted(sid for sid in records if fold_for(sid) == k) for k in range(5)}
    baseline_data = json.loads((DATA / "3dwf-nested-sensor-shape-correction.json").read_text(encoding="utf-8"))
    baseline = {int(sid): row for sid, row in baseline_data["baselinePerSubject"].items()}
    if set(baseline) != set(records):
        raise ValueError("Cached exact baseline does not match current 3DWF subjects")
    selected_rows = {weight: [] for weight in NOSE_WEIGHTS}
    fold_reports = []

    for outer in range(5):
        test_ids = folds[outer]
        validation_fold = (outer + 1) % 5
        validation_ids = folds[validation_fold]
        inner_train_ids = [sid for fold, ids in folds.items() if fold not in (outer, validation_fold) for sid in ids]
        inner_residual, _ = estimate_template_residual(inner_train_ids, records, clouds, landmarks)
        validation = {alpha: [selection_score(records[sid]["vertices"] + alpha * inner_residual,
                                               faces, clouds[sid], landmarks[sid], sid) for sid in validation_ids]
                      for alpha in ALPHAS}
        base_surface = float(np.mean([validation[0.0][i]["symmetricMeanPercentIod"]
                                      for i, _sid in enumerate(validation_ids)]))
        base_tip = float(np.mean([validation[0.0][i]["noseTipErrorPercentIod"]
                                  for i, _sid in enumerate(validation_ids)]))
        selected = {}
        objective_values = {}
        for weight in NOSE_WEIGHTS:
            scores = {}
            for alpha, rows in validation.items():
                surface = float(np.mean([r["symmetricMeanPercentIod"] for r in rows]))
                tip = float(np.mean([r["noseTipErrorPercentIod"] for r in rows]))
                scores[alpha] = surface / max(base_surface, 1e-9) + weight * tip / max(base_tip, 1e-9)
            selected[weight] = min(ALPHAS, key=lambda alpha: (scores[alpha], alpha))
            objective_values[weight] = {str(alpha): float(value) for alpha, value in scores.items()}

        outer_train_ids = [sid for fold, ids in folds.items() if fold != outer for sid in ids]
        residual, _ = estimate_template_residual(outer_train_ids, records, clouds, landmarks)
        outer_by_alpha = {}
        for alpha in sorted(set(selected.values())):
            outer_by_alpha[alpha] = {}
            for sid in test_ids:
                metric = score(records[sid]["vertices"] + alpha * residual,
                               faces, clouds[sid], landmarks[sid], sid)
                outer_by_alpha[alpha][sid] = metric
        for weight in NOSE_WEIGHTS:
            alpha = selected[weight]
            for sid in test_ids:
                selected_rows[weight].append({"subject": sid, "outerFold": outer,
                                              "selectedAlpha": alpha, **outer_by_alpha[alpha][sid]})
        fold_reports.append({"outerFold": outer, "testSubjects": test_ids,
                             "validationFold": validation_fold,
                             "innerTrainSubjects": len(inner_train_ids),
                             "selectedAlphaByNoseWeight": {str(k): v for k, v in selected.items()},
                             "innerRelativeObjectiveByNoseWeightAndAlpha": objective_values})

    rng = np.random.default_rng(20261223)
    summary = {}
    for weight, rows in selected_rows.items():
        by_id = {r["subject"]: r for r in rows}
        summary[str(weight)] = {"selectedAlphaCounts": {str(a): sum(r["selectedAlpha"] == a for r in rows)
                                                         for a in ALPHAS}}
        for metric in ("symmetricMeanPercentIod", "scanToMeshMeanPercentIod",
                       "meshToScanMeanPercentIod", "noseTipErrorPercentIod",
                       "oppositeMouthCornerErrorPercentIod"):
            deltas = np.asarray([by_id[sid][metric] - baseline[sid][metric] for sid in sorted(records)])
            boot = rng.choice(deltas, size=(20_000, len(deltas)), replace=True).mean(axis=1)
            summary[str(weight)][metric] = {
                "baselineMean": float(np.mean([baseline[sid][metric] for sid in sorted(records)])),
                "candidateMean": float(np.mean([by_id[sid][metric] for sid in sorted(records)])),
                "candidateMinusBaseline": float(deltas.mean()),
                "subjectBootstrap95": [float(x) for x in np.quantile(boot, [.025, .975])],
                "subjectsImproved": int(np.sum(deltas < 0)), "subjectsWorsened": int(np.sum(deltas > 0)),
            }

    result = {
        "dataset": "3DWF paired RGB and low-resolution Kinect 2K point clouds",
        "method": "Nested five-fold selection of median template-coordinate nearest-cloud residual amplitude using relative surface plus weighted held-out nose-tip objective",
        "noseTipObjectiveWeights": list(NOSE_WEIGHTS), "alphaGrid": list(ALPHAS),
        "selectionRule": "inner validation objective = mean symmetric surface error / baseline mean + weight * mean held-out nose-tip error / baseline mean; alpha selected per outer fold and weight",
        "innerSelectionMetric": f"Bidirectional cloud-to-mesh sampled surface proxy using {SELECTION_SURFACE_SAMPLES} deterministic area-uniform mesh samples per scan; same proxy baseline and candidates. Outer held-out scores use the exact triangle-distance scorer.",
        "baselineSource": "Cached exact per-subject baseline from 3dwf-nested-sensor-shape-correction.json, same dataset manifest and exact triangle-distance protocol.",
        "evaluation": "outer subject-held-out; same 3DWF sensor-cloud protocol; alignment uses two eye centers and one mouth corner; nose tip and opposite mouth corner remain evaluation-only",
        "folds": fold_reports, "summary": summary,
        "rowsByWeight": {str(k): v for k, v in selected_rows.items()},
        "limitations": [
            "The 2K Kinect point clouds are coarse sensor-derived reference geometry, not Faro scans.",
            "No 3DWF scan-defined alar-width labels exist, so this does not validate nose-width ratios.",
            "The nose-tip landmark is sensor-annotated and less precise than a high-quality scan landmark.",
            "Results support only the stated three-view 3DWF sensor setting, not arbitrary phone images.",
        ],
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    compact = {w: {m: v[m] for m in ("symmetricMeanPercentIod", "noseTipErrorPercentIod")}
               for w, v in summary.items()}
    print(json.dumps({"output": str(OUT), "summary": compact,
                      "selectedAlphaByFold": [r["selectedAlphaByNoseWeight"] for r in fold_reports]}, indent=2))


if __name__ == "__main__":
    main()
