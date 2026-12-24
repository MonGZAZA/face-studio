"""Measure few-shot target-domain intercept calibration on held-out phone subjects."""
import itertools
import json
from pathlib import Path

import numpy as np

import score_endpoint_direct_ratio_head as direct
import score_endpoint_offset_head as endpoint
import score_endpoint_yaw_ordered as yaw
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors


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

    source = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    source_x = np.asarray([row["feature"] for row in source])
    source_y = np.log(np.asarray([row["truth_ratio"] / row["raw"] for row in source]))
    lambdas = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
    cv = {}
    for lam in lambdas:
        predictions = []
        truth = []
        for held in range(len(source)):
            train = [i for i in range(len(source)) if i != held]
            model = direct.fit_ratio_head(source_x[train], source_y[train], lam)
            predictions.append(source[held]["raw"] * np.exp(
                direct.predict_ratio_head(model, source_x[held:held + 1])[0]))
            truth.append(source[held]["truth_ratio"])
        cv[lam] = mape(predictions, truth)
    chosen = min(lambdas, key=lambda lam: cv[lam])
    model = direct.fit_ratio_head(source_x, source_y, chosen)

    phone = []
    pan = endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)
    pan_refs = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    for row in pan:
        entry = pan_refs[row["subject"]]
        phone.append({"cohort": "pan-shot-final", "subject": row["subject"], "feature": row["feature"],
                      "raw": row["raw"], "prediction": float(row["raw"] * np.exp(
                          direct.predict_ratio_head(model, np.asarray([row["feature"]]))[0])),
                      "truth": float(entry["reference"]["ratio"]),
                      "face_studio": float(entry["predictions"]["Original Face Studio"]),
                      "interval": entry["reference"]["ratio_interval"]})
    fresh_refs = json.loads((data / "pan-shot-fresh/reference-results.json").read_text())["subjects"]
    fresh_app = {str(row["subject"]): float(row["ratio"]) for row in
                 json.loads((data / "pan-shot-fresh/face-studio-replay.json").read_text())["rows"]}
    for subject, reference in fresh_refs.items():
        if reference.get("ratio") is None or subject not in fresh_app:
            continue
        row = yaw.yaw_base(data, "pan-shot-fresh", subject, detector, template, faces, uvs, anchors)
        phone.append({"cohort": "pan-shot-fresh", "subject": subject, "feature": row["feature"],
                      "raw": row["raw"], "prediction": float(row["raw"] * np.exp(
                          direct.predict_ratio_head(model, np.asarray([row["feature"]]))[0])),
                      "truth": float(reference["ratio"]), "face_studio": fresh_app[subject],
                      "interval": reference["ratio_interval"]})

    base = np.asarray([row["prediction"] for row in phone])
    truth = np.asarray([row["truth"] for row in phone])
    raw = np.asarray([row["raw"] for row in phone])
    app = np.asarray([row["face_studio"] for row in phone])
    results = {}
    for count in (0, 1, 2, 4, 8):
        scores, app_scores, raw_scores = [], [], []
        subsets = [()] if count == 0 else itertools.combinations(range(len(phone)), count)
        for calibration in subsets:
            calibration = np.asarray(calibration, dtype=int)
            held = np.asarray([i for i in range(len(phone)) if i not in set(calibration)], dtype=int)
            if count == 0:
                prediction = base[held]
            else:
                offset = float(np.median(np.log(truth[calibration] / base[calibration])))
                prediction = base[held] * np.exp(offset)
            scores.append(mape(prediction, truth[held]))
            app_scores.append(mape(app[held], truth[held]))
            raw_scores.append(mape(raw[held], truth[held]))
        results[str(count)] = {
            "calibration_subsets": len(scores),
            "test_subjects_per_subset": len(phone) - count,
            "direct_head_then_intercept_mean_mape_percent": float(np.mean(scores)),
            "direct_head_then_intercept_subset_p05_p95_percent": [float(np.quantile(scores, .05)),
                                                                    float(np.quantile(scores, .95))],
            "face_studio_same_test_mean_mape_percent": float(np.mean(app_scores)),
            "raw_uvfacefusion_same_test_mean_mape_percent": float(np.mean(raw_scores)),
        }
    output = {
        "protocol": "one frozen Multiface-trained direct ratio head; target calibration uses median log residual from k Pan Shot scan references",
        "training_subjects": len(source), "selected_lambda": float(chosen),
        "source_loso_mape_by_lambda": {str(key): value for key, value in cv.items()},
        "phone_subjects": len(phone), "unadapted_direct_mape_percent": mape(base, truth),
        "unadapted_face_studio_mape_percent": mape(app, truth),
        "unadapted_uvfacefusion_mape_percent": mape(raw, truth),
        "few_shot": results,
        "rows": [{key: value for key, value in row.items() if key != "feature"} for row in phone],
        "caveat": "Target calibration uses scan-derived reference ratios; it is not a label-free consumer workflow.",
    }
    destination = data / "endpoint-target-calibration-panshot.json"
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: value for key, value in output.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
