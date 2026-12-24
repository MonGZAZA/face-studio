"""Test direct ratio correction trained on RealDenseFace and held out on Pan Shot."""
import json
from pathlib import Path

import numpy as np

import score_endpoint_set_invariant as feature_builder
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors


def main(root=Path("research-data")):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    anchors = reference_anchors(template, faces, uvs)
    feature_builder.endpoint.base_case = lambda *args: feature_builder.set_invariant_base(*args)

    reference = json.loads((data / "realdenseface-av256-validation/reference-ratios.json").read_text())['subjects']
    real = []
    for subject, record in reference.items():
        row = feature_builder.set_invariant_base(data, "realdenseface-av256-validation", subject,
                                                  detector, template, faces, uvs, anchors)
        row["truth_ratio"] = float(record["ratio"])
        real.append(row)
    pan = feature_builder.endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)

    x = np.asarray([row["feature"] for row in real])
    y = np.log(np.asarray([row["truth_ratio"] for row in real]) / np.asarray([row["raw"] for row in real]))
    pan_x = np.asarray([row["feature"] for row in pan])
    lambdas = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
    cv = {}
    for lam in lambdas:
        predictions = np.zeros(len(real))
        for held in range(len(real)):
            train = np.arange(len(real)) != held
            model = feature_builder.endpoint.ridge_fit(x[train], y[train], lam)
            predictions[held] = real[held]["raw"] * np.exp(
                feature_builder.endpoint.ridge_predict(model, x[held:held + 1])[0])
        truth = np.asarray([row["truth_ratio"] for row in real])
        cv[lam] = float(np.mean(np.abs(predictions / truth - 1) * 100))
    chosen = min(lambdas, key=lambda lam: cv[lam])
    model = feature_builder.endpoint.ridge_fit(x, y, chosen)
    pan_raw = np.asarray([row["raw"] for row in pan])
    prediction = pan_raw * np.exp(feature_builder.endpoint.ridge_predict(model, pan_x))
    truth = np.asarray([row["truth_ratio"] for row in pan])
    error = np.abs(prediction / truth - 1) * 100

    saved = json.loads((data / "ratio-aware-endpoint-mlp-checkpoint.json").read_text())
    mlp = np.asarray(saved["pan_mean_prediction"])
    mlp_error = np.abs(mlp / truth - 1) * 100
    results = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    original = np.asarray([results[row["subject"]]["predictions"]["Original Face Studio"] for row in pan])
    raw = np.asarray([results[row["subject"]]["predictions"]["UVFaceFusion"] for row in pan])
    intervals = np.asarray([results[row["subject"]]["reference"]["ratio_interval"] for row in pan])
    rng = np.random.default_rng(20261230)
    sampled = rng.uniform(intervals[:, 0], intervals[:, 1], size=(20000, len(pan)))
    err_model = np.abs(prediction[None, :] / sampled - 1) * 100
    err_original = np.abs(original[None, :] / sampled - 1) * 100
    err_mlp = np.abs(mlp[None, :] / sampled - 1) * 100
    delta_original = (err_model - err_original).mean(axis=1)
    delta_mlp = (err_model - err_mlp).mean(axis=1)
    output = {
        "training_dataset": "RealDenseFace-Ava256; 13 scan-referenced five-photo subjects",
        "reference_protocol": "UVFaceFusion-to-RealDenseFace UV vertical-origin conversion v'=1-v; projection-order check passed all 65 selected views",
        "test_dataset": "Pan Shot; nine untouched five-photo subjects",
        "features": "same 53 permutation-invariant UVFaceFusion/RTMPose residual features as the Multiface endpoint head",
        "target": "log(scan ratio / raw UVFaceFusion ratio)",
        "regularization_selection": "minimum leave-one-subject-out MAPE on RealDenseFace only",
        "candidate_lambdas": list(lambdas), "real_loso_mape_percent": {str(k): v for k, v in cv.items()},
        "chosen_lambda": chosen,
        "pan_shot": {"mape_percent": float(error.mean()), "median_percent": float(np.median(error)),
                     "p90_percent": float(np.quantile(error, .9)), "predictions": prediction.tolist(),
                     "truth": truth.tolist(), "per_subject_error_percent": error.tolist()},
        "comparators": {
            "raw_uvfacefusion_mape_percent": float(np.mean(np.abs(raw / truth - 1) * 100)),
            "original_face_studio_mape_percent": float(np.mean(np.abs(original / truth - 1) * 100)),
            "multiface_ratio_aware_mlp_mape_percent": float(mlp_error.mean()),
            "model_minus_original_reference_interval_mean_pp": float(delta_original.mean()),
            "model_minus_original_reference_interval_ci95_pp": [float(np.quantile(delta_original, .025)), float(np.quantile(delta_original, .975))],
            "model_minus_multiface_mlp_reference_interval_mean_pp": float(delta_mlp.mean()),
            "model_minus_multiface_mlp_reference_interval_ci95_pp": [float(np.quantile(delta_mlp, .025)), float(np.quantile(delta_mlp, .975))],
        },
        "subjects": [row["subject"] for row in pan],
        "caveat": "The external cohort contains nine subjects; this is a transfer check, not a universal accuracy claim.",
    }
    path = data / "realdenseface-to-panshot.json"
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
