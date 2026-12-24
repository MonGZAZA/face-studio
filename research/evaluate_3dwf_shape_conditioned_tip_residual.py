"""Nested test of shape-conditioned residuals for both surface and nose tip."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUTPUT = DATA / "3dwf-shape-conditioned-tip-residual.json"
sys.path.insert(0, str(ROOT / "research"))
from evaluate_3dwf_nested_sensor_shape_correction import (  # noqa: E402
    ARCHIVE, FACE_TOPOLOGY, MESH_FILE, anchors, fold_for,
)
from evaluate_3dwf_shape_conditioned_sensor_correction import (  # noqa: E402
    fit_predictor, inverse_transform, paired_summary, prepare,
)
from evaluate_3dwf_multiobjective_sensor_shape_correction import (  # noqa: E402
    largest_topology_safe_alpha, score_fast,
)
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks  # noqa: E402

RIDGES = (0.01, 0.1, 1.0, 10.0)
STRENGTHS = (0.5, 1.0)
SIGMAS_IOD = (0.08, 0.16, 0.32)
TIP_AMPLITUDES = (0.25, 0.5, 1.0)
LAMBDA_TIP = 2.0
METRICS = ("symmetricMeanPercentIod", "noseTipErrorPercentIod",
           "oppositeMouthCornerErrorPercentIod", "meshToScanMeanPercentIod",
           "scanToMeshMeanPercentIod")


def fit_tip_predictor(train_ids: list[int], examples: dict, ridge: float):
    x = np.stack([examples[sid]["feature"] for sid in train_ids])
    x_mean = x.mean(axis=0)
    x = x - x_mean
    gram = (x @ x.T) / x.shape[1]
    targets = np.stack([
        (examples[sid]["marks"][2] - examples[sid]["aligned"][1]) / examples[sid]["iod"]
        for sid in train_ids
    ])
    prior = np.median(targets, axis=0)
    coefficients = np.linalg.solve(gram + ridge * np.eye(len(train_ids)), targets - prior)

    def predict(feature: np.ndarray) -> np.ndarray:
        kernel = (x @ (feature - x_mean)) / x.shape[1]
        return prior + kernel @ coefficients

    return predict


def tip_field(vertices: np.ndarray, sigma: float) -> np.ndarray:
    iod = float(np.linalg.norm(anchors(vertices)[0] - anchors(vertices)[1]))
    distance = np.linalg.norm(vertices - vertices[1], axis=1)
    return np.exp(-0.5 * (distance / max(sigma * iod, 1e-12)) ** 2)


def apply_candidate(example: dict, surface_prediction: np.ndarray, tip_prediction_norm: np.ndarray,
                    strength: float, sigma: float, amplitude: float,
                    faces: np.ndarray, cloud: np.ndarray, marks: np.ndarray, sid: int):
    correction_world = surface_prediction * example["iod"]
    correction_local = inverse_transform(example["aligned"] + correction_world, example["sim"]) - example["vertices"]
    surface_alpha, surface_quality = largest_topology_safe_alpha(example["vertices"], correction_local, 1.0, faces)
    base = example["vertices"] + surface_alpha * strength * correction_local
    tip_delta_world = tip_prediction_norm * example["iod"]
    tip_delta_local = (tip_delta_world @ example["sim"][1].T) / max(example["sim"][0], 1e-12)
    field_delta = tip_field(base, sigma)[:, None] * tip_delta_local[None, :]
    tip_scale, quality = largest_topology_safe_alpha(base, field_delta, amplitude, faces)
    candidate = base + tip_scale * field_delta
    return score_fast(candidate, faces, cloud, marks, sid), surface_alpha, tip_scale, {
        "surfaceCorrection": surface_quality, "tipCorrection": quality,
    }


def main() -> None:
    mesh_data = json.loads(MESH_FILE.read_text(encoding="utf-8"))
    topology = json.loads(FACE_TOPOLOGY.read_text(encoding="utf-8"))
    faces = np.asarray(topology["rows"][0]["triangles"], dtype=np.int64).reshape(-1, 3)
    records = {int(row["subject"]): {"vertices": np.asarray(row["positionsCm"], dtype=np.float64).reshape(-1, 3)}
               for row in mesh_data["rows"]}
    clouds, landmarks = {}, {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for sid in records:
            clouds[sid] = parse_cloud(archive, sid)
            landmarks[sid] = parse_landmarks(archive, sid)
    examples = prepare(records, clouds, landmarks)
    folds = {fold: sorted(sid for sid in records if fold_for(sid) == fold) for fold in range(5)}
    baseline = {sid: score_fast(examples[sid]["vertices"], faces, clouds[sid], landmarks[sid], sid)
                for sid in records}
    configs = [(ridge, strength, sigma, amplitude) for ridge in RIDGES for strength in STRENGTHS
               for sigma in SIGMAS_IOD for amplitude in TIP_AMPLITUDES]
    per_subject = {}
    fold_summaries = []

    for outer in range(5):
        test_ids = folds[outer]
        validation_ids = folds[(outer + 1) % 5]
        train_ids = [sid for fold, ids in folds.items()
                     if fold not in (outer, (outer + 1) % 5) for sid in ids]
        raw_validation = {
            sid: score_fast(examples[sid]["vertices"], faces, clouds[sid], landmarks[sid], sid)
            for sid in validation_ids
        }
        validation_scores = {config: [] for config in configs}
        validation_predictors = {ridge: (fit_predictor(train_ids, examples, ridge)[0],
                                         fit_tip_predictor(train_ids, examples, ridge))
                                 for ridge in RIDGES}
        for sid in validation_ids:
            example = examples[sid]
            for ridge, (surface_model, tip_model) in validation_predictors.items():
                surface_pred = surface_model(example["feature"])
                tip_pred = tip_model(example["feature"])
                for strength in STRENGTHS:
                    for sigma in SIGMAS_IOD:
                        for amplitude in TIP_AMPLITUDES:
                            config = (ridge, strength, sigma, amplitude)
                            metric, _, _, _ = apply_candidate(
                                example, surface_pred, tip_pred, strength, sigma, amplitude,
                                faces, clouds[sid], landmarks[sid], sid,
                            )
                            validation_scores[config].append((sid, metric))

        objectives = {}
        for config, values in validation_scores.items():
            surface = float(np.mean([row["symmetricMeanPercentIod"] for _, row in values]))
            tip = float(np.mean([row["noseTipErrorPercentIod"] for _, row in values]))
            base_surface = float(np.mean([raw_validation[sid]["symmetricMeanPercentIod"] for sid, _ in values]))
            base_tip = float(np.mean([raw_validation[sid]["noseTipErrorPercentIod"] for sid, _ in values]))
            objectives[config] = surface / max(base_surface, 1e-9) + LAMBDA_TIP * tip / max(base_tip, 1e-9)
        selected = min(configs, key=lambda config: (objectives[config], config[3], config[2], config[0], config[1]))

        outer_train_ids = [sid for fold, ids in folds.items() if fold != outer for sid in ids]
        ridge, strength, sigma, amplitude = selected
        surface_model = fit_predictor(outer_train_ids, examples, ridge)[0]
        tip_model = fit_tip_predictor(outer_train_ids, examples, ridge)
        for sid in test_ids:
            example = examples[sid]
            metric, surface_alpha, tip_scale, topology = apply_candidate(
                example, surface_model(example["feature"]), tip_model(example["feature"]),
                strength, sigma, amplitude, faces, clouds[sid], landmarks[sid], sid,
            )
            per_subject[sid] = {
                "outerFold": outer,
                "selected": {"ridge": ridge, "strength": strength,
                             "tipSigmaIod": sigma, "tipAmplitude": amplitude},
                "surfaceSafeAlpha": surface_alpha, "tipSafeScale": tip_scale,
                "topology": topology, "baseline": baseline[sid], "candidate": metric,
            }
        fold_summaries.append({"outerFold": outer, "testSubjects": test_ids,
                               "validationFold": (outer + 1) % 5, "innerTrainingSubjects": len(train_ids),
                               "selected": {"ridge": ridge, "strength": strength,
                                            "tipSigmaIod": sigma, "tipAmplitude": amplitude},
                               "validationObjective": objectives[selected]})

    output = {
        "dataset": "3DWF paired RGB and low-resolution Kinect 2K point clouds",
        "n": len(per_subject), "outerFolds": fold_summaries,
        "method": "Shape-conditioned linear-kernel ridge models predict supported per-vertex cloud residuals and an identity-conditioned nose-tip residual; a local Gaussian field applies the tip update.",
        "selectionProtocol": "Nested five-fold subject split; inner-fold objective is relative symmetric surface error plus 2x relative nose-tip error. Ridge, surface strength, local tip support and tip amplitude are selected only inside each inner fold.",
        "limitations": [
            "The 2K Kinect point clouds and landmarks are coarse references, not Faro scans.",
            "Outer test alignment and feature normalization use two eye centers and one mouth-corner sensor landmark; this is not photo-only inference.",
            "No scan-defined alar-width ratio is available.",
            "All subjects share the 3DWF capture domain; external transfer is untested.",
        ],
        "summary": {metric: paired_summary(
            [baseline[sid][metric] for sid in sorted(records)],
            [per_subject[sid]["candidate"][metric] for sid in sorted(records)],
            20261280 + index,
        ) for index, metric in enumerate(METRICS)},
        "perSubject": {str(sid): per_subject[sid] for sid in sorted(records)},
    }
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT.relative_to(ROOT)), "n": len(per_subject),
                      "selected": [row["selected"] for row in fold_summaries],
                      "summary": output["summary"]}, indent=2))


if __name__ == "__main__":
    main()
