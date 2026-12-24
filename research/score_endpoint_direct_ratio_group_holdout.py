"""Leave one Multiface capture cohort out when fitting the direct ratio head."""
import json
from pathlib import Path

import numpy as np

import score_endpoint_offset_head as endpoint
import score_endpoint_yaw_ordered as yaw
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors


def fit(features, targets, lam):
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    design = np.c_[np.ones(len(features)), (features - mean) / scale]
    penalty = np.diag([0.0] + [lam] * features.shape[1])
    return mean, scale, np.linalg.solve(design.T @ design + penalty, design.T @ targets)


def predict(model, features):
    mean, scale, beta = model
    return np.c_[np.ones(len(features)), (features - mean) / scale] @ beta


def mape(prediction, truth):
    return float(np.mean(np.abs(np.asarray(prediction) / np.asarray(truth) - 1.0) * 100.0))


def main(root=Path("research-data")):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy")
    anchors = reference_anchors(template, faces, uvs)
    endpoint.base_case = lambda *args: yaw.yaw_base(*args)
    rows = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    features = np.asarray([row["feature"] for row in rows])
    targets = np.log(np.asarray([row["truth_ratio"] / row["raw"] for row in rows]))
    groups = np.asarray([row["dataset"] for row in rows])
    lambdas = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
    predictions = {}
    selected_lambdas = {}
    models = {}

    for held_out in sorted(set(groups)):
        outer_test = np.flatnonzero(groups == held_out)
        outer_train = np.flatnonzero(groups != held_out)
        inner_groups = sorted(set(groups[outer_train]))
        scores = {}
        for lam in lambdas:
            errors = []
            for inner_held in inner_groups:
                inner_test = outer_train[groups[outer_train] == inner_held]
                inner_train = outer_train[groups[outer_train] != inner_held]
                model = fit(features[inner_train], targets[inner_train], lam)
                guess = np.asarray([rows[i]["raw"] for i in inner_test]) * np.exp(predict(model, features[inner_test]))
                truth = np.asarray([rows[i]["truth_ratio"] for i in inner_test])
                errors.extend((np.abs(guess / truth - 1.0) * 100.0).tolist())
            scores[lam] = float(np.mean(errors))
        chosen = min(lambdas, key=lambda lam: scores[lam])
        selected_lambdas[held_out] = {"lambda": float(chosen), "inner_group_mape_percent": scores[chosen],
                                     "all_inner_scores": {str(k): v for k, v in scores.items()}}
        model = fit(features[outer_train], targets[outer_train], chosen)
        models[held_out] = model
        guess = np.asarray([rows[i]["raw"] for i in outer_test]) * np.exp(predict(model, features[outer_test]))
        for i, value in zip(outer_test, guess, strict=True):
            predictions[(rows[i]["dataset"], rows[i]["subject"])] = float(value)

    output_rows = []
    for row in rows:
        prediction = predictions[(row["dataset"], row["subject"])]
        output_rows.append({"cohort": row["dataset"], "subject": row["subject"],
                            "truth": float(row["truth_ratio"]), "uvfacefusion": float(row["raw"]),
                            "prediction": prediction})
    raw = np.asarray([row["uvfacefusion"] for row in output_rows])
    corrected = np.asarray([row["prediction"] for row in output_rows])
    truth = np.asarray([row["truth"] for row in output_rows])
    delta = np.abs(corrected / truth - 1.0) * 100.0 - np.abs(raw / truth - 1.0) * 100.0
    rng = np.random.default_rng(20261222)
    draws = rng.choice(delta, size=(20000, len(delta)), replace=True).mean(axis=1)
    cohort_results = {}
    for group in sorted(set(groups)):
        mask = groups == group
        cohort_results[group] = {"subjects": int(mask.sum()), "uvfacefusion_mape_percent": mape(raw[mask], truth[mask]),
                                 "direct_head_mape_percent": mape(corrected[mask], truth[mask])}
    output = {
        "protocol": "leave one full Multiface capture cohort out; lambda selected by inner leave one cohort out",
        "subjects": len(rows), "cohorts": cohort_results,
        "pooled_uvfacefusion_mape_percent": mape(raw, truth),
        "pooled_direct_head_mape_percent": mape(corrected, truth),
        "pooled_change_pp": float(delta.mean()),
        "pooled_change_ci95_pp": [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))],
        "selected_lambdas": selected_lambdas, "rows": output_rows,
    }

    pan_rows = endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)
    pan_references = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    phone = []
    for row in pan_rows:
        entry = pan_references[row["subject"]]
        phone.append((row, float(entry["reference"]["ratio"]),
                      entry["reference"]["ratio_interval"],
                      float(entry["predictions"]["Original Face Studio"])))
    fresh_refs = json.loads((data / "pan-shot-fresh/reference-results.json").read_text())["subjects"]
    fresh_replay = json.loads((data / "pan-shot-fresh/face-studio-replay.json").read_text())["rows"]
    fresh_original = {str(row["subject"]): float(row["ratio"]) for row in fresh_replay}
    for subject, reference in fresh_refs.items():
        if reference.get("ratio") is None or subject not in fresh_original:
            continue
        row = yaw.yaw_base(data, "pan-shot-fresh", subject, detector, template, faces, uvs, anchors)
        phone.append((row, float(reference["ratio"]), reference["ratio_interval"], fresh_original[subject]))
    phone_x = np.asarray([row["feature"] for row, _, _, _ in phone])
    phone_raw = np.asarray([row["raw"] for row, _, _, _ in phone])
    phone_truth = np.asarray([truth for _, truth, _, _ in phone])
    phone_app = np.asarray([app for _, _, _, app in phone])
    phone_intervals = np.asarray([interval for _, _, interval, _ in phone])
    fold_corrections = np.asarray([predict(model, phone_x) for model in models.values()])
    ensemble = phone_raw * np.exp(fold_corrections.mean(axis=0))
    full_model = fit(features, targets, 0.1)
    full_prediction = phone_raw * np.exp(predict(full_model, phone_x))
    sampled = np.random.default_rng(20261222).uniform(
        phone_intervals[:, 0], phone_intervals[:, 1], size=(20000, len(phone)))
    ensemble_error = np.abs(ensemble[None, :] / sampled - 1.0) * 100.0
    full_error = np.abs(full_prediction[None, :] / sampled - 1.0) * 100.0
    app_error = np.abs(phone_app[None, :] / sampled - 1.0) * 100.0
    ensemble_minus_app = ensemble_error.mean(axis=1) - app_error.mean(axis=1)
    ensemble_minus_full = ensemble_error.mean(axis=1) - full_error.mean(axis=1)
    output["pan_shot_phone_transfer"] = {
        "subjects": len(phone), "face_studio_mape_percent": mape(phone_app, phone_truth),
        "full_direct_head_mape_percent": mape(full_prediction, phone_truth),
        "leave_one_cohort_out_ensemble_mape_percent": mape(ensemble, phone_truth),
        "reference_interval_ensemble_minus_face_studio_mean_pp": float(ensemble_minus_app.mean()),
        "reference_interval_ensemble_minus_face_studio_ci95_pp": [float(np.quantile(ensemble_minus_app, .025)),
                                                                   float(np.quantile(ensemble_minus_app, .975))],
        "reference_interval_ensemble_minus_full_head_mean_pp": float(ensemble_minus_full.mean()),
        "reference_interval_ensemble_minus_full_head_ci95_pp": [float(np.quantile(ensemble_minus_full, .025)),
                                                                  float(np.quantile(ensemble_minus_full, .975))],
    }
    destination = data / "endpoint-direct-ratio-group-holdout.json"
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: value for key, value in output.items() if key not in ("rows", "selected_lambdas")}, indent=2))


if __name__ == "__main__":
    main()
