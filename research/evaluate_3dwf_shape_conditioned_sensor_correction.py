"""Nested 3DWF evaluation of a shape-conditioned sensor residual field.

The reference is the low-resolution 2K Kinect cloud. Outer identities are not
used to fit residual maps or select ridge/strength settings. This is not Faro
scan validation.
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUTPUT = DATA / "3dwf-shape-conditioned-sensor-correction.json"
sys.path.insert(0, str(ROOT / "research"))

from evaluate_3dwf_nested_sensor_shape_correction import (  # noqa: E402
    ARCHIVE, FACE_TOPOLOGY, MESH_FILE, fold_for, similarity, transform, anchors,
)
from evaluate_3dwf_multiobjective_sensor_shape_correction import (  # noqa: E402
    score_fast, largest_topology_safe_alpha,
)
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks  # noqa: E402


def prepare(records: dict, clouds: dict, landmarks: dict) -> dict:
    examples = {}
    for sid, record in records.items():
        vertices = record["vertices"]
        marks = landmarks[sid]
        sim = similarity(anchors(vertices), marks[[0, 1, 3]])
        aligned = transform(vertices, sim)
        iod = float(np.linalg.norm(marks[0] - marks[1]))
        origin = (marks[0] + marks[1]) * 0.5
        feature = ((aligned - origin) / iod).reshape(-1)
        distance, nearest = cKDTree(clouds[sid]).query(aligned, k=1)
        target = (clouds[sid][nearest] - aligned) / iod
        valid = distance <= 0.08 * iod
        examples[sid] = {"vertices": vertices, "aligned": aligned, "sim": sim,
                         "iod": iod, "feature": feature, "target": target,
                         "valid": valid, "marks": marks}
    return examples


def fit_predictor(train_ids: list[int], examples: dict, ridge: float):
    x = np.stack([examples[sid]["feature"] for sid in train_ids])
    x_mean = x.mean(axis=0)
    x = x - x_mean
    gram = (x @ x.T) / x.shape[1]
    y = np.stack([examples[sid]["target"] for sid in train_ids])
    mask = np.stack([examples[sid]["valid"] for sid in train_ids])
    min_support = max(3, int(np.ceil(0.25 * len(train_ids))))
    count = mask.sum(axis=0)
    support = count >= min_support
    median = np.zeros((mask.shape[1], 3), dtype=np.float64)
    for vertex in np.flatnonzero(support):
        median[vertex] = np.median(y[mask[:, vertex], vertex], axis=0)
    # Missing per-subject vertex targets represent no evidence for a deviation
    # from the fold-local median field, so their centered target is exactly 0.
    centered = (y - median[None, :, :]) * mask[:, :, None]
    centered[:, ~support, :] = 0.0
    coefficients = np.linalg.solve(gram + ridge * np.eye(len(train_ids)), centered.reshape(len(train_ids), -1))

    def predict(feature: np.ndarray) -> np.ndarray:
        kernel = (x @ (feature - x_mean)) / x.shape[1]
        residual = median + (kernel @ coefficients).reshape(mask.shape[1], 3)
        residual[~support] = 0.0
        return residual

    return predict, support


def inverse_transform(points: np.ndarray, sim) -> np.ndarray:
    scale, rotation, translation = sim
    return (points - translation) @ rotation.T / scale


def paired_summary(base: list[float], candidate: list[float], seed: int) -> dict:
    delta = np.asarray(candidate) - np.asarray(base)
    rng = np.random.default_rng(seed)
    boot = rng.choice(delta, (30_000, len(delta)), replace=True).mean(axis=1)
    return {"baselineMean": float(np.mean(base)), "candidateMean": float(np.mean(candidate)),
            "delta": float(delta.mean()), "ci95": [float(x) for x in np.quantile(boot, [.025, .975])],
            "improved": int((delta < 0).sum()), "worsened": int((delta > 0).sum())}


def main() -> None:
    mesh_data = json.loads(MESH_FILE.read_text(encoding="utf-8"))
    topology_data = json.loads(FACE_TOPOLOGY.read_text(encoding="utf-8"))
    faces = np.asarray(topology_data["rows"][0]["triangles"], dtype=np.int64).reshape(-1, 3)
    records = {int(row["subject"]): {"vertices": np.asarray(row["positionsCm"], dtype=np.float64).reshape(-1, 3)}
               for row in mesh_data["rows"]}
    clouds, landmarks = {}, {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for sid in records:
            clouds[sid] = parse_cloud(archive, sid)
            landmarks[sid] = parse_landmarks(archive, sid)
    examples = prepare(records, clouds, landmarks)
    folds = {fold: sorted(sid for sid in records if fold_for(sid) == fold) for fold in range(5)}
    ridges = (0.01, 0.1, 1.0, 10.0)
    strengths = (0.5, 1.0)
    objective_weights = (0.5, 1.0, 2.0)
    metrics = ("symmetricMeanPercentIod", "noseTipErrorPercentIod",
               "oppositeMouthCornerErrorPercentIod", "meshToScanMeanPercentIod",
               "scanToMeshMeanPercentIod")
    baseline = {sid: score_fast(examples[sid]["vertices"], faces, clouds[sid], landmarks[sid], sid)
                for sid in records}
    selected = {weight: [] for weight in objective_weights}
    selected_by_subject = {weight: {} for weight in objective_weights}
    test_scores = {weight: {} for weight in objective_weights}
    safe_alpha = {weight: [] for weight in objective_weights}
    safe_alpha_by_subject = {weight: {} for weight in objective_weights}

    for outer in range(5):
        test_ids = folds[outer]
        validation_ids = folds[(outer + 1) % 5]
        inner_ids = [sid for fold, ids in folds.items()
                     if fold not in (outer, (outer + 1) % 5) for sid in ids]
        validation_scores = {}
        for ridge in ridges:
            predictor, _ = fit_predictor(inner_ids, examples, ridge)
            for strength in strengths:
                rows = {}
                for sid in validation_ids:
                    example = examples[sid]
                    predicted = predictor(example["feature"]) * example["iod"] * strength
                    correction_local = inverse_transform(example["aligned"] + predicted, example["sim"]) - example["vertices"]
                    alpha, _ = largest_topology_safe_alpha(example["vertices"], correction_local, 1.0, faces)
                    candidate = example["vertices"] + alpha * correction_local
                    rows[sid] = score_fast(candidate, faces, clouds[sid], landmarks[sid], sid)
                validation_scores[(ridge, strength)] = rows

        objective = {}
        for weight in objective_weights:
            objective[weight] = {
                setting: float(np.mean([
                    row["symmetricMeanPercentIod"] + weight * 0.5 * (
                        row["noseTipErrorPercentIod"] + row["oppositeMouthCornerErrorPercentIod"]
                    ) for row in rows.values()
                ])) for setting, rows in validation_scores.items()
            }
            chosen = min(objective[weight], key=lambda setting: (objective[weight][setting], setting))
            selected[weight].append({"ridge": chosen[0], "strength": chosen[1]})

        outer_train_ids = [sid for fold, ids in folds.items() if fold != outer for sid in ids]
        outer_models = {ridge: fit_predictor(outer_train_ids, examples, ridge)[0] for ridge in ridges}
        for weight in objective_weights:
            ridge, strength = selected[weight][-1]["ridge"], selected[weight][-1]["strength"]
            predictor = outer_models[ridge]
            for sid in test_ids:
                selected_by_subject[weight][sid] = {"ridge": ridge, "strength": strength}
                example = examples[sid]
                predicted = predictor(example["feature"]) * example["iod"] * strength
                correction_local = inverse_transform(example["aligned"] + predicted, example["sim"]) - example["vertices"]
                alpha, quality = largest_topology_safe_alpha(example["vertices"], correction_local, 1.0, faces)
                candidate = example["vertices"] + alpha * correction_local
                test_scores[weight][sid] = score_fast(candidate, faces, clouds[sid], landmarks[sid], sid)
                safe_alpha[weight].append(alpha)
                safe_alpha_by_subject[weight][sid] = alpha

    output = {
        "dataset": "3DWF paired RGB and low-resolution Kinect 2K point clouds",
        "n": len(records), "outerFolds": 5,
        "method": "Shape-conditioned linear kernel ridge prediction of supported per-vertex nearest-cloud residuals, with a fold-local median residual intercept and label-free topology gate.",
        "selection": "Inner-fold objective is symmetric surface distance plus weight times mean nose-tip/opposite-mouth-corner error; outer identity excluded from fitting and selection.",
        "limitations": [
            "The 2K Kinect point clouds are coarse references, not Faro scan surfaces.",
            "Per-identity alignment and feature normalization use two eye centers and one mouth-corner sensor landmark; this is not photo-only inference.",
            "No ground-truth alar-width ratio is available in this cohort.",
            "All subjects share the 3DWF capture system; cross-dataset transfer is not established.",
        ],
        "ridgeGrid": list(ridges), "strengthGrid": list(strengths), "objectiveWeights": list(objective_weights),
        "results": {},
    }
    for weight in objective_weights:
        output["results"][str(weight)] = {
            "selectedPerOuterFold": selected[weight],
            "topologySafeAlphaBySubject": {str(sid): safe_alpha_by_subject[weight][sid] for sid in sorted(records)},
            "topologySafeAlphaMean": float(np.mean(safe_alpha[weight])),
            "topologySafeAlphaMedian": float(np.median(safe_alpha[weight])),
            "metrics": {metric: paired_summary(
                [baseline[sid][metric] for sid in sorted(records)],
                [test_scores[weight][sid][metric] for sid in sorted(records)],
                20261260 + int(weight * 10) + index,
            ) for index, metric in enumerate(metrics)},
        }
    output["perSubject"] = {
        str(sid): {"baseline": baseline[sid], "results": {
            str(weight): {"selected": selected_by_subject[weight][sid],
                          "topologySafeAlpha": safe_alpha_by_subject[weight][sid],
                          "metrics": test_scores[weight][sid]}
            for weight in objective_weights
        }} for sid in sorted(records)
    }
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    output["output"] = str(OUTPUT.relative_to(ROOT))
    print(json.dumps({"output": str(OUTPUT.relative_to(ROOT)), "results": output["results"]}, indent=2))


if __name__ == "__main__":
    main()
