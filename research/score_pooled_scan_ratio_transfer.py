"""Test cohort-balanced ratio-only ridge trained on both available scan cohorts."""
import json
from pathlib import Path

import numpy as np

import score_endpoint_set_invariant as feature_builder
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors


def weighted_ridge_fit(x, y, sample_weight, lam):
    weight = np.asarray(sample_weight, dtype=np.float64)
    weight = weight / weight.sum()
    mean = np.sum(x * weight[:, None], axis=0)
    scale = np.sqrt(np.sum((x - mean) ** 2 * weight[:, None], axis=0))
    scale[scale < 1e-8] = 1.0
    design = np.c_[np.ones(len(x)), (x - mean) / scale]
    root = np.sqrt(weight)[:, None]
    weighted = design * root
    target = y * root[:, 0]
    penalty = np.diag(np.r_[0.0, np.full(x.shape[1], lam)])
    beta = np.linalg.solve(weighted.T @ weighted + penalty, weighted.T @ target)
    return mean, scale, beta


def weighted_ridge_predict(model, x):
    mean, scale, beta = model
    return np.c_[np.ones(len(x)), (x - mean) / scale] @ beta


def weights_for(domains, multiface_mass):
    counts = {name: domains.count(name) for name in set(domains)}
    masses = {"multiface": multiface_mass, "realdenseface": 1.0 - multiface_mass}
    return np.asarray([masses[domain] / counts[domain] for domain in domains], dtype=np.float64)


def main(root=Path("research-data")):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    anchors = reference_anchors(template, faces, uvs)
    feature_builder.endpoint.base_case = lambda *args: feature_builder.set_invariant_base(*args)

    multiface = feature_builder.endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    real_ref = json.loads((data / "realdenseface-av256-validation/reference-ratios.json").read_text())["subjects"]
    realdense = []
    for subject, record in real_ref.items():
        row = feature_builder.set_invariant_base(data, "realdenseface-av256-validation", subject,
                                                  detector, template, faces, uvs, anchors)
        row["truth_ratio"] = float(record["ratio"])
        realdense.append(row)
    pan = feature_builder.endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)
    rows = multiface + realdense
    domains = ["multiface"] * len(multiface) + ["realdenseface"] * len(realdense)
    x = np.asarray([row["feature"] for row in rows])
    raw = np.asarray([row["raw"] for row in rows])
    truth = np.asarray([row["truth_ratio"] for row in rows])
    y = np.log(truth / raw)
    pan_x = np.asarray([row["feature"] for row in pan])
    pan_raw = np.asarray([row["raw"] for row in pan])
    pan_truth = np.asarray([row["truth_ratio"] for row in pan])
    lambdas = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
    masses = (0.25, 0.5, 0.75)
    candidates = {}

    def consider(label, train_indices, train_domains, held_rows, held_truth, source_mass):
        xt = x[train_indices]
        yt = y[train_indices]
        domain_list = [train_domains[i] for i in range(len(train_domains))]
        weights = weights_for(domain_list, source_mass)
        best = None
        cv_scores = {}
        for lam in lambdas:
            error = []
            for local_held in range(len(train_indices)):
                train_local = np.arange(len(train_indices)) != local_held
                fold_domains = [domain_list[i] for i in range(len(domain_list)) if train_local[i]]
                fold_weights = weights_for(fold_domains, source_mass)
                model = weighted_ridge_fit(xt[train_local], yt[train_local], fold_weights, lam)
                predicted = held_rows[local_held]["raw"] * np.exp(
                    weighted_ridge_predict(model, xt[local_held:local_held + 1])[0])
                error.append(abs(predicted / held_truth[local_held] - 1) * 100)
            cv_scores[str(lam)] = float(np.mean(error))
        selected = min(lambdas, key=lambda lam: cv_scores[str(lam)])
        final_weights = weights_for(domain_list, source_mass)
        final_model = weighted_ridge_fit(xt, yt, final_weights, selected)
        pan_pred = pan_raw * np.exp(weighted_ridge_predict(final_model, pan_x))
        pan_err = np.abs(pan_pred / pan_truth - 1) * 100
        return {"selected_lambda": selected, "source_loso_mape_percent": cv_scores[str(selected)],
                "source_loso_grid": cv_scores, "pan_mape_percent": float(pan_err.mean()),
                "pan_median_percent": float(np.median(pan_err)), "pan_p90_percent": float(np.quantile(pan_err, .9)),
                "pan_predictions": pan_pred.tolist(), "pan_errors_percent": pan_err.tolist()}

    # Same-domain controls with lambda selected only on each source cohort.
    mi = np.arange(len(multiface))
    ri = np.arange(len(multiface), len(rows))
    candidates["multiface_only"] = consider("multiface_only", mi, ["multiface"] * len(mi),
                                               multiface, np.asarray([r["truth_ratio"] for r in multiface]), 1.0)
    candidates["realdenseface_only"] = consider("realdenseface_only", ri, ["realdenseface"] * len(ri),
                                                    realdense, np.asarray([r["truth_ratio"] for r in realdense]), 0.0)
    for mass in masses:
        candidates[f"pooled_multiface_mass_{mass:.2f}"] = consider(
            "pooled", np.arange(len(rows)), domains, rows, truth, mass)

    scores = {name: value["source_loso_mape_percent"] for name, value in candidates.items()}
    selected_name = min(scores, key=scores.get)
    selected_prediction = np.asarray(candidates[selected_name]["pan_predictions"])
    ratio_table = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    original = np.asarray([ratio_table[row["subject"]]["predictions"]["Original Face Studio"] for row in pan])
    mlp = np.asarray(json.loads((data / "ratio-aware-endpoint-mlp-checkpoint.json").read_text())["pan_mean_prediction"])
    intervals = np.asarray([ratio_table[row["subject"]]["reference"]["ratio_interval"] for row in pan])
    rng = np.random.default_rng(20261231)
    sampled = rng.uniform(intervals[:, 0], intervals[:, 1], size=(20000, len(pan)))
    selected_error = np.abs(selected_prediction[None, :] / sampled - 1) * 100
    original_error = np.abs(original[None, :] / sampled - 1) * 100
    mlp_error = np.abs(mlp[None, :] / sampled - 1) * 100
    delta_original = (selected_error - original_error).mean(axis=1)
    delta_mlp = (selected_error - mlp_error).mean(axis=1)
    output = {
        "realdenseface_reference_protocol": "UVFaceFusion-to-RealDenseFace UV vertical-origin conversion v'=1-v; projection-order check passed all 65 selected views",
        "training_subjects": {"multiface": len(multiface), "realdenseface": len(realdense)},
        "test_subjects": len(pan),
        "method": "53-feature direct log-ratio residual ridge; equalizable cohort mass; training-only LOSO selection",
        "mass_candidates": list(masses), "candidates": candidates,
        "selected_model_by_training_loso": selected_name,
        "selected_pan_mape_percent": float(candidates[selected_name]["pan_mape_percent"]),
        "selected_minus_original_reference_interval_mean_pp": float(delta_original.mean()),
        "selected_minus_original_reference_interval_ci95_pp": [float(np.quantile(delta_original, .025)), float(np.quantile(delta_original, .975))],
        "selected_minus_multiface_mlp_reference_interval_mean_pp": float(delta_mlp.mean()),
        "selected_minus_multiface_mlp_reference_interval_ci95_pp": [float(np.quantile(delta_mlp, .025)), float(np.quantile(delta_mlp, .975))],
        "comparators": {"original_face_studio_mape_percent": float(np.mean(np.abs(original / pan_truth - 1) * 100)),
                        "multiface_ratio_aware_mlp_mape_percent": float(np.mean(np.abs(mlp / pan_truth - 1) * 100))},
        "caveat": "Pan Shot labels are used only for final reporting, never model or hyperparameter selection.",
    }
    path = data / "pooled-scan-ratio-transfer.json"
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
