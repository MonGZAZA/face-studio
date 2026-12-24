"""Nested 3DWF test combining shape-conditioned surface and local tip correction."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUTPUT = DATA / "3dwf-shape-conditioned-with-tip-correction.json"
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
LAMBDA_TIP_WEIGHTS = (0.5, 1.0, 2.0, 4.0)
METRICS = ("symmetricMeanPercentIod", "noseTipErrorPercentIod",
           "oppositeMouthCornerErrorPercentIod", "meshToScanMeanPercentIod",
           "scanToMeshMeanPercentIod")


def direct_tip_residual(train_ids: list[int], examples: dict) -> np.ndarray:
    residuals = []
    for sid in train_ids:
        example = examples[sid]
        _, rotation, _ = example["sim"]
        scale = example["sim"][0]
        world_delta = example["marks"][2] - example["aligned"][1]
        residuals.append(world_delta @ rotation.T / max(scale, 1e-12))
    return np.median(np.stack(residuals), axis=0)


def local_tip_field(vertices: np.ndarray, sigma_iod: float) -> np.ndarray:
    eye_centers = anchors(vertices)
    iod = float(np.linalg.norm(eye_centers[0] - eye_centers[1]))
    distance = np.linalg.norm(vertices - vertices[1], axis=1)
    return np.exp(-0.5 * (distance / max(sigma_iod * iod, 1e-12)) ** 2)


def score_candidate(base: np.ndarray, tip_delta: np.ndarray, sigma: float,
                    amplitude: float, faces: np.ndarray, cloud: np.ndarray,
                    marks: np.ndarray, sid: int) -> tuple[dict, float]:
    field = local_tip_field(base, sigma)[:, None] * tip_delta[None, :]
    safe_scale, _ = largest_topology_safe_alpha(base, field, amplitude, faces)
    candidate = base + safe_scale * field
    return score_fast(candidate, faces, cloud, marks, sid), safe_scale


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
    baseline = {sid: score_fast(examples[sid]["vertices"], faces, clouds[sid], landmarks[sid], sid)
                for sid in records}
    rows_by_lambda = {weight: {} for weight in LAMBDA_TIP_WEIGHTS}
    selected_by_lambda = {weight: [] for weight in LAMBDA_TIP_WEIGHTS}
    folds_summary = []
    configs = [(ridge, strength, sigma, amp) for ridge in RIDGES for strength in STRENGTHS
               for sigma in SIGMAS_IOD for amp in TIP_AMPLITUDES]

    for outer in range(5):
        test_ids = folds[outer]
        validation_ids = folds[(outer + 1) % 5]
        inner_train_ids = [sid for fold, ids in folds.items()
                           if fold not in (outer, (outer + 1) % 5) for sid in ids]
        raw_validation = {
            sid: score_fast(examples[sid]["vertices"], faces, clouds[sid], landmarks[sid], sid)
            for sid in validation_ids
        }
        validation_metrics = {config: [] for config in configs}
        for ridge in RIDGES:
            predictor, _ = fit_predictor(inner_train_ids, examples, ridge)
            tip_delta = direct_tip_residual(inner_train_ids, examples)
            for sid in validation_ids:
                example = examples[sid]
                predicted = predictor(example["feature"]) * example["iod"]
                correction_local = inverse_transform(example["aligned"] + predicted, example["sim"]) - example["vertices"]
                surface_alpha, _ = largest_topology_safe_alpha(example["vertices"], correction_local, 1.0, faces)
                surface_base = example["vertices"] + surface_alpha * correction_local
                for strength in STRENGTHS:
                    base = example["vertices"] + surface_alpha * strength * correction_local
                    for sigma in SIGMAS_IOD:
                        for amp in TIP_AMPLITUDES:
                            metric, _ = score_candidate(base, tip_delta, sigma, amp, faces,
                                                        clouds[sid], landmarks[sid], sid)
                            validation_metrics[(ridge, strength, sigma, amp)].append((sid, metric))

        objectives = {weight: {} for weight in LAMBDA_TIP_WEIGHTS}
        for config, results in validation_metrics.items():
            surface = float(np.mean([metric["symmetricMeanPercentIod"] for _, metric in results]))
            tip = float(np.mean([metric["noseTipErrorPercentIod"] for _, metric in results]))
            base_surface = float(np.mean([raw_validation[sid]["symmetricMeanPercentIod"] for sid, _ in results]))
            base_tip = float(np.mean([raw_validation[sid]["noseTipErrorPercentIod"] for sid, _ in results]))
            for weight in LAMBDA_TIP_WEIGHTS:
                objectives[weight][config] = surface / max(base_surface, 1e-9) + weight * tip / max(base_tip, 1e-9)
        selected = {
            weight: min(configs, key=lambda config: (objectives[weight][config], config[3], config[2], config[0], config[1]))
            for weight in LAMBDA_TIP_WEIGHTS
        }

        outer_train_ids = [sid for fold, ids in folds.items() if fold != outer for sid in ids]
        outer_models = {ridge: fit_predictor(outer_train_ids, examples, ridge)[0] for ridge in RIDGES}
        tip_delta = direct_tip_residual(outer_train_ids, examples)
        selected_summary = {}
        for weight, config in selected.items():
            ridge, strength, sigma, amp = config
            selected_by_lambda[weight].append({"ridge": ridge, "strength": strength,
                                               "tipSigmaIod": sigma, "tipAmplitude": amp})
            predictor = outer_models[ridge]
            for sid in test_ids:
                example = examples[sid]
                predicted = predictor(example["feature"]) * example["iod"]
                correction_local = inverse_transform(example["aligned"] + predicted, example["sim"]) - example["vertices"]
                surface_alpha, _ = largest_topology_safe_alpha(example["vertices"], correction_local, 1.0, faces)
                surface_base = example["vertices"] + surface_alpha * strength * correction_local
                metric, tip_alpha = score_candidate(surface_base, tip_delta, sigma, amp,
                                                    faces, clouds[sid], landmarks[sid], sid)
                rows_by_lambda[weight][sid] = {"outerFold": outer,
                    "selected": selected_by_lambda[weight][-1], "surfaceSafeAlpha": surface_alpha,
                    "tipSafeScale": tip_alpha, "baseline": baseline[sid], "candidate": metric}
            selected_summary[str(weight)] = {"selected": selected_by_lambda[weight][-1],
                                             "validationObjective": objectives[weight][config]}
        folds_summary.append({"outerFold": outer, "testSubjects": test_ids,
                              "validationFold": (outer + 1) % 5,
                              "innerTrainingSubjects": len(inner_train_ids),
                              "selectedByTipWeight": selected_summary})

    output = {
        "dataset": "3DWF paired RGB and low-resolution Kinect 2K point clouds",
        "n": len(records), "outerFolds": folds_summary,
        "method": "Nested shape-conditioned linear kernel ridge surface residual plus a fold-trained local Gaussian nose-tip residual; both components pass separate topology gates.",
        "selectionProtocol": "Five-fold subject-held-out evaluation; inner-fold objective is relative symmetric surface error plus each listed tip weight times relative nose-tip error; ridge, surface strength, tip support and tip amplitude selected only inside the inner fold.",
        "limitations": [
            "The point clouds and landmarks are coarse Kinect references, not Faro scans.",
            "Training residuals use sensor clouds/landmarks; outer test alignment uses two eye centers and one mouth-corner sensor landmark.",
            "No scan-defined alar-width ratio is available.",
            "This is same-capture-domain evidence and not photo-only external validation.",
        ],
        "lambdaTipGrid": list(LAMBDA_TIP_WEIGHTS),
        "results": {str(weight): {
            "selectedPerOuterFold": selected_by_lambda[weight],
            "summary": {metric: paired_summary(
                [baseline[sid][metric] for sid in sorted(records)],
                [rows_by_lambda[weight][sid]["candidate"][metric] for sid in sorted(records)],
                20261270 + int(weight * 10) + index,
            ) for index, metric in enumerate(METRICS)},
            "perSubject": {str(sid): rows_by_lambda[weight][sid] for sid in sorted(records)},
        } for weight in LAMBDA_TIP_WEIGHTS},
    }
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT.relative_to(ROOT)), "n": len(records),
                      "selected": [row["selectedByTipWeight"] for row in folds_summary],
                      "summary": {weight: row["summary"] for weight, row in output["results"].items()}}, indent=2))


if __name__ == "__main__":
    main()
