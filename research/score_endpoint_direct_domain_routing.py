"""Route a direct ratio correction to the nearer of two real-scan source domains."""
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


def fit(x, y, lam):
    return direct.fit_ratio_head(x, y, lam)


def predict(model, row):
    return float(row["raw"] * np.exp(direct.predict_ratio_head(model, np.asarray([row["feature"]]))[0]))


def domain_distance(feature, rows):
    x = np.asarray([row["feature"] for row in rows])
    return direct.feature_distance(feature, x)


def select_lambda(rows, lambdas):
    x = np.asarray([row["feature"] for row in rows])
    y = np.log(np.asarray([row["truth_ratio"] / row["raw"] for row in rows]))
    scores = {}
    for lam in lambdas:
        guesses, truth = [], []
        for held in range(len(rows)):
            train = [i for i in range(len(rows)) if i != held]
            model = fit(x[train], y[train], lam)
            guesses.append(rows[held]["raw"] * np.exp(direct.predict_ratio_head(model, x[held:held + 1])[0]))
            truth.append(rows[held]["truth_ratio"])
        scores[lam] = float(np.mean(np.abs(np.asarray(guesses) / truth - 1.0) * 100.0))
    return min(lambdas, key=lambda lam: scores[lam]), scores


def build_realdense_rows(data, detector, template, faces, uvs, anchors):
    sample = data / "realdenseface-av256-validation"
    refs = json.loads((sample / "reference-ratios.json").read_text())["subjects"]
    rows = []
    for subject, ref in refs.items():
        frames = [cv2.imread(str(sample / "captures" / subject / f"{view}.png")) for view in range(5)]
        folder = data / "dense-benchmark/uvfacefusion/realdenseface-av256-validation-all/subjects" / subject
        row = yaw.yaw_feature_case(frames, folder, detector, template, faces, uvs, anchors,
                                   "realdenseface-av256-validation", subject)
        row["truth_ratio"] = float(ref["ratio"])
        rows.append(row)
    return rows


def main(root=Path("research-data")):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy")
    anchors = reference_anchors(template, faces, uvs)
    endpoint.base_case = lambda *args: yaw.yaw_base(*args)
    multiface = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    realdense = build_realdense_rows(data, detector, template, faces, uvs, anchors)
    lambdas = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
    lambda_m, cv_m = select_lambda(multiface, lambdas)
    lambda_r, cv_r = select_lambda(realdense, lambdas)
    x_m = np.asarray([row["feature"] for row in multiface])
    y_m = np.log(np.asarray([row["truth_ratio"] / row["raw"] for row in multiface]))
    x_r = np.asarray([row["feature"] for row in realdense])
    y_r = np.log(np.asarray([row["truth_ratio"] / row["raw"] for row in realdense]))
    model_m = fit(x_m, y_m, lambda_m)
    model_r = fit(x_r, y_r, lambda_r)

    # Source-domain routing evaluation: exclude a source subject from its own expert.
    source_results = []
    for held_domain, held_rows in (("multiface", multiface), ("realdenseface", realdense)):
        for held_index, target in enumerate(held_rows):
            train_rows = held_rows[:held_index] + held_rows[held_index + 1:]
            if held_domain == "multiface":
                train_x = np.asarray([row["feature"] for row in train_rows])
                train_y = np.log(np.asarray([row["truth_ratio"] / row["raw"] for row in train_rows]))
                held_model = fit(train_x, train_y, lambda_m)
                other_model = model_r
                held_train, other_train = train_rows, realdense
            else:
                train_x = np.asarray([row["feature"] for row in train_rows])
                train_y = np.log(np.asarray([row["truth_ratio"] / row["raw"] for row in train_rows]))
                held_model = fit(train_x, train_y, lambda_r)
                other_model = model_m
                held_train, other_train = train_rows, multiface
            distance_held = domain_distance(target["feature"], held_train)
            distance_other = domain_distance(target["feature"], other_train)
            route = held_domain if distance_held <= distance_other else (
                "realdenseface" if held_domain == "multiface" else "multiface")
            selected_model = held_model if route == held_domain else other_model
            source_results.append({"domain": held_domain, "subject": target["subject"], "truth": target["truth_ratio"],
                                   "raw": target["raw"], "distance_to_own": distance_held,
                                   "distance_to_other": distance_other, "routed_domain": route,
                                   "prediction": predict(selected_model, target)})

    phone = []
    pan = endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)
    refs = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    for row in pan:
        ref = refs[row["subject"]]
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
    routed, mfc_only, rdc_only, routes = [], [], [], []
    phone_raw = np.asarray([row["raw"] for row, _, _, _ in phone])
    phone_truth = np.asarray([truth for _, truth, _, _ in phone])
    phone_app = np.asarray([app for _, _, _, app in phone])
    for row, _, _, _ in phone:
        dm, dr = domain_distance(row["feature"], multiface), domain_distance(row["feature"], realdense)
        route = "multiface" if dm <= dr else "realdenseface"
        routes.append({"subject": row["subject"], "multiface_distance": dm,
                       "realdenseface_distance": dr, "routed_domain": route})
        mfc_only.append(predict(model_m, row))
        rdc_only.append(predict(model_r, row))
        routed.append(predict(model_m if route == "multiface" else model_r, row))
    mfc_only, rdc_only, routed = map(np.asarray, (mfc_only, rdc_only, routed))
    intervals = np.asarray([interval for _, _, interval, _ in phone])
    sampled = np.random.default_rng(20261222).uniform(intervals[:, 0], intervals[:, 1], size=(20000, len(phone)))
    routed_err = np.abs(routed[None, :] / sampled - 1.0) * 100.0
    app_err = np.abs(phone_app[None, :] / sampled - 1.0) * 100.0
    difference = routed_err.mean(axis=1) - app_err.mean(axis=1)
    output = {
        "source_subjects": {"multiface": len(multiface), "realdenseface": len(realdense)},
        "selected_lambdas": {"multiface": float(lambda_m), "realdenseface": float(lambda_r)},
        "source_loso_mape_percent": {"multiface": cv_m[lambda_m], "realdenseface": cv_r[lambda_r]},
        "source_routing": {"subjects": len(source_results),
                           "accuracy": float(np.mean([row["domain"] == row["routed_domain"] for row in source_results])),
                           "rows": source_results},
        "phone_subjects": len(phone), "routed_domain_counts": {
            "multiface": sum(row["routed_domain"] == "multiface" for row in routes),
            "realdenseface": sum(row["routed_domain"] == "realdenseface" for row in routes)},
        "phone_mape_percent": {"routed": direct.errors(routed, phone_truth),
                               "multiface_expert": direct.errors(mfc_only, phone_truth),
                               "realdenseface_expert": direct.errors(rdc_only, phone_truth),
                               "face_studio": direct.errors(phone_app, phone_truth)},
        "reference_interval_routed_minus_face_studio_mean_pp": float(difference.mean()),
        "reference_interval_routed_minus_face_studio_ci95_pp": [float(np.quantile(difference, .025)),
                                                                  float(np.quantile(difference, .975))],
        "phone_routes": routes,
    }
    destination = data / "endpoint-direct-domain-routing.json"
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: value for key, value in output.items() if key not in ("source_routing", "phone_routes")}, indent=2))


if __name__ == "__main__":
    main()
