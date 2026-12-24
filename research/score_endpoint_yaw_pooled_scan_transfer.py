"""Test whether pooling scan cohorts helps the yaw-ordered direct ratio head."""
import json
from pathlib import Path

import cv2
import numpy as np

import score_endpoint_direct_ratio_head as direct
import score_endpoint_offset_head as endpoint
import score_endpoint_yaw_ordered as yaw
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors


def weighted_fit(x, y, domains, mass, lam):
    counts = {domain: domains.count(domain) for domain in set(domains)}
    masses = {"multiface": mass, "realdenseface": 1.0 - mass}
    weights = np.asarray([masses[domain] / counts[domain] for domain in domains], dtype=float)
    weights /= weights.sum()
    mean = np.sum(x * weights[:, None], axis=0)
    scale = np.sqrt(np.sum((x - mean) ** 2 * weights[:, None], axis=0))
    scale[scale < 1e-8] = 1.0
    design = np.c_[np.ones(len(x)), (x - mean) / scale]
    root = np.sqrt(weights)[:, None]
    penalty = np.diag(np.r_[0.0, np.full(x.shape[1], lam)])
    beta = np.linalg.solve((design * root).T @ (design * root) + penalty,
                           (design * root).T @ (y * root[:, 0]))
    return mean, scale, beta


def weighted_predict(model, x):
    mean, scale, beta = model
    return np.c_[np.ones(len(x)), (x - mean) / scale] @ beta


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
    multiface = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)

    sample = data / "realdenseface-av256-validation"
    references = json.loads((sample / "reference-ratios.json").read_text())["subjects"]
    realdense = []
    for subject, record in references.items():
        frames = [cv2.imread(str(sample / "captures" / subject / f"{view}.png")) for view in range(5)]
        folder = data / "dense-benchmark/uvfacefusion/realdenseface-av256-validation-all/subjects" / subject
        row = yaw.yaw_feature_case(frames, folder, detector, template, faces, uvs, anchors,
                                   "realdenseface-av256-validation", subject)
        row["truth_ratio"] = float(record["ratio"])
        realdense.append(row)
    sources = multiface + realdense
    features = np.asarray([row["feature"] for row in sources])
    targets = np.log(np.asarray([row["truth_ratio"] / row["raw"] for row in sources]))
    domains = ["multiface"] * len(multiface) + ["realdenseface"] * len(realdense)
    lambdas = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
    masses = (0.0, 0.25, 0.5, 0.75, 1.0)
    candidates = {}
    for mass in masses:
        for lam in lambdas:
            fold_errors = []
            for held in range(len(sources)):
                train = [i for i in range(len(sources)) if i != held]
                active_domains = [domains[i] for i in train]
                # If a leave-one-out fold contains only one domain, give it full mass.
                fold_mass = 1.0 if set(active_domains) == {"multiface"} else (
                    0.0 if set(active_domains) == {"realdenseface"} else mass)
                model = weighted_fit(features[train], targets[train], active_domains, fold_mass, lam)
                prediction = sources[held]["raw"] * np.exp(
                    weighted_predict(model, features[held:held + 1])[0])
                fold_errors.append(abs(prediction / sources[held]["truth_ratio"] - 1.0) * 100.0)
            candidates[(mass, lam)] = float(np.mean(fold_errors))
    chosen_mass, chosen_lambda = min(candidates, key=lambda key: candidates[key])
    final_model = weighted_fit(features, targets, domains, chosen_mass, chosen_lambda)

    phone = []
    pan = endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)
    pan_refs = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    for row in pan:
        ref = pan_refs[row["subject"]]
        phone.append((row, float(ref["reference"]["ratio"]), ref["reference"]["ratio_interval"],
                      float(ref["predictions"]["Original Face Studio"])))
    fresh_refs = json.loads((data / "pan-shot-fresh/reference-results.json").read_text())["subjects"]
    fresh_app = {str(row["subject"]): float(row["ratio"]) for row in
                 json.loads((data / "pan-shot-fresh/face-studio-replay.json").read_text())["rows"]}
    for subject, ref in fresh_refs.items():
        if ref.get("ratio") is None or subject not in fresh_app:
            continue
        row = yaw.yaw_base(data, "pan-shot-fresh", subject, detector, template, faces, uvs, anchors)
        phone.append((row, float(ref["ratio"]), ref["ratio_interval"], fresh_app[subject]))
    phone_x = np.asarray([row["feature"] for row, _, _, _ in phone])
    phone_raw = np.asarray([row["raw"] for row, _, _, _ in phone])
    phone_truth = np.asarray([truth for _, truth, _, _ in phone])
    phone_app = np.asarray([app for _, _, _, app in phone])
    phone_intervals = np.asarray([interval for _, _, interval, _ in phone])
    prediction = phone_raw * np.exp(weighted_predict(final_model, phone_x))
    sampled = np.random.default_rng(20261222).uniform(
        phone_intervals[:, 0], phone_intervals[:, 1], size=(20000, len(phone)))
    model_error = np.abs(prediction[None, :] / sampled - 1.0) * 100.0
    app_error = np.abs(phone_app[None, :] / sampled - 1.0) * 100.0
    difference = model_error.mean(axis=1) - app_error.mean(axis=1)
    output = {
        "features": "61 yaw-ordered UVFaceFusion/RTMPose residual and ratio features",
        "source_subjects": {"multiface": len(multiface), "realdenseface": len(realdense)},
        "selection": "subject leave-one-out across both source cohorts; choose domain mass and ridge lambda without Pan Shot labels",
        "chosen_multiface_mass": float(chosen_mass), "chosen_lambda": float(chosen_lambda),
        "source_loso_mape_percent": candidates[(chosen_mass, chosen_lambda)],
        "candidate_grid": {f"mass={mass:.2f},lambda={lam:g}": value
                           for (mass, lam), value in candidates.items()},
        "phone_subjects": len(phone), "phone_mape_percent": mape(prediction, phone_truth),
        "face_studio_mape_percent": mape(phone_app, phone_truth),
        "reference_interval_model_minus_face_studio_mean_pp": float(difference.mean()),
        "reference_interval_model_minus_face_studio_ci95_pp": [float(np.quantile(difference, .025)),
                                                               float(np.quantile(difference, .975))],
        "phone_rows": [{"cohort": row["dataset"], "subject": row["subject"],
                        "truth": float(truth), "raw": float(row["raw"]),
                        "prediction": float(prediction[i]), "face_studio": float(app)}
                       for i, (row, truth, _, app) in enumerate(phone)],
    }
    destination = data / "endpoint-yaw-pooled-scan-transfer.json"
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: value for key, value in output.items()
                      if key not in ("candidate_grid", "phone_rows")}, indent=2))


if __name__ == "__main__":
    main()
