"""Nested 3DWF sensor-supervised correction using only the input mesh at test time.

The test mesh is canonicalized from its own eye and mouth landmarks. 3DWF
sensor marks/clouds are used only to create training residual targets and to
score held-out outputs, not to align or normalize test features.
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUTPUT = DATA / "3dwf-input-mesh-only-shape-conditioned-correction.json"
sys.path.insert(0, str(ROOT / "research"))
from evaluate_3dwf_nested_sensor_shape_correction import (  # noqa: E402
    ARCHIVE, FACE_TOPOLOGY, MESH_FILE, anchors, fold_for, similarity, transform,
)
from evaluate_3dwf_shape_conditioned_sensor_correction import (  # noqa: E402
    fit_predictor, paired_summary,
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


def canonical_frame(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    eye_left, eye_right, mouth = anchors(vertices)
    origin = 0.5 * (eye_left + eye_right)
    iod = float(np.linalg.norm(eye_right - eye_left))
    x_axis = (eye_right - eye_left) / max(iod, 1e-12)
    y_raw = mouth - origin
    y_axis = y_raw - np.dot(y_raw, x_axis) * x_axis
    y_axis /= max(np.linalg.norm(y_axis), 1e-12)
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= max(np.linalg.norm(z_axis), 1e-12)
    y_axis = np.cross(z_axis, x_axis)
    basis = np.column_stack((x_axis, y_axis, z_axis))
    feature = ((vertices - origin) @ basis) / iod
    return feature.reshape(-1), basis, iod


def prepare_photo_only(records: dict, clouds: dict, landmarks: dict) -> dict:
    examples = {}
    for sid, record in records.items():
        vertices = record["vertices"]
        marks = landmarks[sid]
        feature, basis, iod = canonical_frame(vertices)

        # Sensor-derived alignment is used only to form training targets.
        sim = similarity(anchors(vertices), marks[[0, 1, 3]])
        aligned = transform(vertices, sim)
        distance, nearest = cKDTree(clouds[sid]).query(aligned, k=1)
        world_delta = clouds[sid][nearest] - aligned
        local_delta = (world_delta @ sim[1].T) / max(sim[0], 1e-12)
        target = (local_delta @ basis) / iod
        valid = distance <= 0.08 * float(np.linalg.norm(marks[0] - marks[1]))
        tip_world = marks[2] - aligned[1]
        tip_local = (tip_world @ sim[1].T) / max(sim[0], 1e-12)
        tip_target = (tip_local @ basis) / iod
        examples[sid] = {"vertices": vertices, "feature": feature, "basis": basis,
                         "iod": iod, "target": target, "valid": valid,
                         "tipTarget": tip_target, "marks": marks}
    return examples


def fit_tip_predictor(train_ids: list[int], examples: dict, ridge: float):
    x = np.stack([examples[sid]["feature"] for sid in train_ids])
    x_mean = x.mean(axis=0)
    x_centered = x - x_mean
    gram = (x_centered @ x_centered.T) / x_centered.shape[1]
    y = np.stack([examples[sid]["tipTarget"] for sid in train_ids])
    prior = np.median(y, axis=0)
    coef = np.linalg.solve(gram + ridge * np.eye(len(train_ids)), y - prior)

    def predict(feature: np.ndarray) -> np.ndarray:
        kernel = (x_centered @ (feature - x_mean)) / x_centered.shape[1]
        return prior + kernel @ coef

    return predict


def tip_field(vertices: np.ndarray, sigma: float) -> np.ndarray:
    _, _, iod = canonical_frame(vertices)
    distance = np.linalg.norm(vertices - vertices[1], axis=1)
    return np.exp(-0.5 * (distance / max(sigma * iod, 1e-12)) ** 2)


def apply_candidate(example: dict, surface_prediction: np.ndarray, tip_prediction: np.ndarray,
                    strength: float, sigma: float, amplitude: float,
                    faces: np.ndarray, cloud: np.ndarray, marks: np.ndarray, sid: int):
    vertices, basis, iod = example["vertices"], example["basis"], example["iod"]
    surface_delta = (surface_prediction * iod) @ basis.T
    surface_alpha, surface_quality = largest_topology_safe_alpha(vertices, surface_delta, 1.0, faces)
    surface_base = vertices + surface_alpha * strength * surface_delta
    tip_delta = (tip_prediction * iod) @ basis.T
    tip_delta_field = tip_field(surface_base, sigma)[:, None] * tip_delta[None, :]
    tip_alpha, tip_quality = largest_topology_safe_alpha(surface_base, tip_delta_field, amplitude, faces)
    candidate = surface_base + tip_alpha * tip_delta_field
    metric = score_fast(candidate, faces, cloud, marks, sid)
    return metric, surface_alpha, tip_alpha, {"surface": surface_quality, "tip": tip_quality}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh-file", type=Path, default=MESH_FILE,
                        help="Face Studio mesh cohort to use as model inputs")
    parser.add_argument("--output", type=Path, default=OUTPUT,
                        help="JSON output path")
    args = parser.parse_args()
    mesh_data = json.loads(args.mesh_file.read_text(encoding="utf-8"))
    topology = json.loads(FACE_TOPOLOGY.read_text(encoding="utf-8"))
    faces = np.asarray(topology["rows"][0]["triangles"], dtype=np.int64).reshape(-1, 3)
    records = {int(row["subject"]): {"vertices": np.asarray(row["positionsCm"], dtype=np.float64).reshape(-1, 3)}
               for row in mesh_data["rows"]}
    clouds, landmarks = {}, {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for sid in records:
            clouds[sid] = parse_cloud(archive, sid)
            landmarks[sid] = parse_landmarks(archive, sid)
    examples = prepare_photo_only(records, clouds, landmarks)
    folds = {fold: sorted(sid for sid in records if fold_for(sid) == fold) for fold in range(5)}
    baseline = {sid: score_fast(examples[sid]["vertices"], faces, clouds[sid], landmarks[sid], sid)
                for sid in records}
    configs = [(ridge, strength, sigma, amplitude) for ridge in RIDGES for strength in STRENGTHS
               for sigma in SIGMAS_IOD for amplitude in TIP_AMPLITUDES]
    per_subject, folds_output = {}, []

    for outer in range(5):
        test_ids = folds[outer]
        validation_ids = folds[(outer + 1) % 5]
        train_ids = [sid for fold, ids in folds.items()
                     if fold not in (outer, (outer + 1) % 5) for sid in ids]
        raw_validation = {
            sid: score_fast(examples[sid]["vertices"], faces, clouds[sid], landmarks[sid], sid)
            for sid in validation_ids
        }
        models = {ridge: (fit_predictor(train_ids, examples, ridge)[0],
                          fit_tip_predictor(train_ids, examples, ridge)) for ridge in RIDGES}
        val_scores = {config: [] for config in configs}
        for sid in validation_ids:
            example = examples[sid]
            for ridge, (surface_model, tip_model) in models.items():
                surface_pred, tip_pred = surface_model(example["feature"]), tip_model(example["feature"])
                for strength in STRENGTHS:
                    for sigma in SIGMAS_IOD:
                        for amplitude in TIP_AMPLITUDES:
                            config = (ridge, strength, sigma, amplitude)
                            metric, _, _, _ = apply_candidate(example, surface_pred, tip_pred,
                                strength, sigma, amplitude, faces, clouds[sid], landmarks[sid], sid)
                            val_scores[config].append((sid, metric))
        objective = {}
        for config, results in val_scores.items():
            surface = float(np.mean([row["symmetricMeanPercentIod"] for _, row in results]))
            tip = float(np.mean([row["noseTipErrorPercentIod"] for _, row in results]))
            raw_surface = float(np.mean([raw_validation[sid]["symmetricMeanPercentIod"] for sid, _ in results]))
            raw_tip = float(np.mean([raw_validation[sid]["noseTipErrorPercentIod"] for sid, _ in results]))
            objective[config] = surface / max(raw_surface, 1e-9) + LAMBDA_TIP * tip / max(raw_tip, 1e-9)
        selected = min(configs, key=lambda cfg: (objective[cfg], cfg[3], cfg[2], cfg[0], cfg[1]))
        ridge, strength, sigma, amplitude = selected
        outer_train = [sid for fold, ids in folds.items() if fold != outer for sid in ids]
        surface_model = fit_predictor(outer_train, examples, ridge)[0]
        tip_model = fit_tip_predictor(outer_train, examples, ridge)
        for sid in test_ids:
            example = examples[sid]
            metric, surface_alpha, tip_alpha, quality = apply_candidate(
                example, surface_model(example["feature"]), tip_model(example["feature"]),
                strength, sigma, amplitude, faces, clouds[sid], landmarks[sid], sid,
            )
            per_subject[sid] = {"outerFold": outer,
                "selected": {"ridge": ridge, "strength": strength,
                             "tipSigmaIod": sigma, "tipAmplitude": amplitude},
                "surfaceSafeAlpha": surface_alpha, "tipSafeScale": tip_alpha,
                "topology": quality, "baseline": baseline[sid], "candidate": metric}
        folds_output.append({"outerFold": outer, "testSubjects": test_ids,
                             "validationFold": (outer + 1) % 5,
                             "innerTrainingSubjects": len(train_ids),
                             "selected": {"ridge": ridge, "strength": strength,
                                          "tipSigmaIod": sigma, "tipAmplitude": amplitude},
                             "validationObjective": objective[selected]})

    output = {"dataset": "3DWF paired RGB and low-resolution Kinect 2K point clouds",
        "n": len(per_subject), "outerFolds": folds_output,
        "method": "Input-mesh-only canonical shape features predict fold-trained per-vertex and nose-tip residuals; local Gaussian nose update and topology gates are applied.",
        "selectionProtocol": "Nested five-fold subject split; inner-fold objective is relative symmetric surface error plus twice relative nose-tip error. Hyperparameters selected only on the inner validation fold.",
        "limitations": [
            "At test time, correction features and mesh deformation use only the Face Studio input mesh; no scan landmarks enter correction inference.",
            "Training residual targets and evaluation alignment use the coarse 2K Kinect clouds and sensor landmarks, not Faro scans.",
            "This is same-capture-domain evidence; no cross-dataset or phone-photo validation is included.",
            "No scan-defined alar-width ratio is available.",
        ],
        "summary": {metric: paired_summary(
            [baseline[sid][metric] for sid in sorted(records)],
            [per_subject[sid]["candidate"][metric] for sid in sorted(records)],
            20261310 + index,
        ) for index, metric in enumerate(METRICS)},
        "perSubject": {str(sid): per_subject[sid] for sid in sorted(records)}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "inputMeshFile": str(args.mesh_file), "n": len(per_subject),
                      "selected": [row["selected"] for row in folds_output],
                      "summary": output["summary"]}, indent=2))


if __name__ == "__main__":
    main()
