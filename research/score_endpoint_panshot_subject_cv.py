"""Subject-held-out and cross-capture evaluation of phone-domain ratio correction."""
import json
from pathlib import Path

import numpy as np

import score_endpoint_direct_ratio_head as direct
import score_endpoint_offset_head as endpoint
import score_endpoint_yaw_ordered as yaw
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors


LAMBDAS = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


def predict(train, target, lam):
    x = np.asarray([row["feature"] for row in train])
    y = np.log(np.asarray([row["truth_ratio"] / row["raw"] for row in train]))
    model = direct.fit_ratio_head(x, y, lam)
    return np.asarray([row["raw"] for row in target]) * np.exp(
        direct.predict_ratio_head(model, np.asarray([row["feature"] for row in target])))


def select_lambda(rows):
    scores = {}
    for lam in LAMBDAS:
        guesses = []
        for held in range(len(rows)):
            train = [row for i, row in enumerate(rows) if i != held]
            guesses.append(predict(train, [rows[held]], lam)[0])
        truth = np.asarray([row["truth_ratio"] for row in rows])
        scores[lam] = direct.errors(guesses, truth)
    return min(LAMBDAS, key=lambda lam: scores[lam]), {str(k): v for k, v in scores.items()}


def nested(rows):
    predictions, settings = [], []
    for held, target in enumerate(rows):
        train = [row for i, row in enumerate(rows) if i != held]
        lam, _ = select_lambda(train)
        predictions.append(predict(train, [target], lam)[0])
        settings.append({"subject": target["subject"], "lambda": float(lam)})
    return np.asarray(predictions), settings


def attach_truth(rows, refs, app):
    result = []
    for row in rows:
        item = refs[str(row["subject"])]
        row["truth_ratio"] = float(item["reference"]["ratio"] if "reference" in item else item["ratio"])
        row["interval"] = item["reference"]["ratio_interval"] if "reference" in item else item["ratio_interval"]
        row["app_ratio"] = float(app[str(row["subject"])])
        result.append(row)
    return result


def main(root=Path("research-data")):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy")
    anchors = reference_anchors(template, faces, uvs)
    endpoint.base_case = lambda *args: yaw.yaw_base(*args)
    final = endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)
    final_refs = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    final_app = {key: value["predictions"]["Original Face Studio"] for key, value in final_refs.items()}
    final = attach_truth(final, final_refs, final_app)

    fresh_refs = json.loads((data / "pan-shot-fresh/reference-results.json").read_text())["subjects"]
    fresh_app = {str(row["subject"]): float(row["ratio"]) for row in
                 json.loads((data / "pan-shot-fresh/face-studio-replay.json").read_text())["rows"]}
    fresh = []
    for subject, ref in fresh_refs.items():
        if ref.get("ratio") is None or subject not in fresh_app:
            continue
        fresh.append(yaw.yaw_base(data, "pan-shot-fresh", subject, detector,
                                  template, faces, uvs, anchors))
    fresh = attach_truth(fresh, fresh_refs, fresh_app)

    combined = final + fresh
    oof, settings = nested(combined)
    fold_calibrated = np.zeros(len(combined))
    for held, target in enumerate(combined):
        train = [row for i, row in enumerate(combined) if i != held]
        fold_calibrated[held] = target["raw"] * np.median(
            [row["truth_ratio"] / row["raw"] for row in train])
    truth = np.asarray([row["truth_ratio"] for row in combined])
    app = np.asarray([row["app_ratio"] for row in combined])
    raw = np.asarray([row["raw"] for row in combined])
    intervals = np.asarray([row["interval"] for row in combined])
    sampled = np.random.default_rng(20261222).uniform(intervals[:, 0], intervals[:, 1], (100000, len(combined)))
    model_errors = np.abs(oof[None, :] / sampled - 1) * 100
    app_errors = np.abs(app[None, :] / sampled - 1) * 100
    raw_errors = np.abs(raw[None, :] / sampled - 1) * 100
    model_minus_app = (model_errors - app_errors).mean(axis=1)
    model_minus_raw = (model_errors - raw_errors).mean(axis=1)

    cross = {}
    for train_name, train, test_name, test in (("final", final, "fresh", fresh), ("fresh", fresh, "final", final)):
        lam, scores = select_lambda(train)
        pred = predict(train, test, lam)
        test_truth = np.asarray([row["truth_ratio"] for row in test])
        test_app = np.asarray([row["app_ratio"] for row in test])
        test_intervals = np.asarray([row["interval"] for row in test])
        sampled = np.random.default_rng(20261222 + len(test)).uniform(
            test_intervals[:, 0], test_intervals[:, 1], (50000, len(test)))
        paired = (np.abs(pred[None, :] / sampled - 1) -
                  np.abs(test_app[None, :] / sampled - 1)).mean(axis=1) * 100
        cross[f"{train_name}_to_{test_name}"] = {
            "train_subjects": len(train), "test_subjects": len(test), "selected_lambda": float(lam),
            "training_loso_scores_percent": scores,
            "mape_percent": direct.errors(pred, test_truth),
            "face_studio_mape_percent": direct.errors(test_app, test_truth),
            "reference_interval_direct_minus_face_studio_mean_pp": float(paired.mean()),
            "reference_interval_direct_minus_face_studio_ci95_pp": [float(np.quantile(paired, .025)), float(np.quantile(paired, .975))],
            "rows": [{"subject": row["subject"], "prediction": float(value), "truth": row["truth_ratio"]}
                     for row, value in zip(test, pred, strict=True)],
        }

    output = {
        "protocol": "Direct log-ratio correction; nested leave-one-subject-out lambda selection on all 15 scan-referenced phone subjects; five views kept within each subject; separate final-to-fresh and fresh-to-final transfer.",
        "subjects": {"final": len(final), "fresh": len(fresh), "combined": len(combined)},
        "combined_nested_mape_percent": {"direct_head": direct.errors(oof, truth),
                                          "fold_median_calibration": direct.errors(fold_calibrated, truth),
                                          "uvfacefusion": direct.errors(raw, truth), "face_studio": direct.errors(app, truth)},
        "nested_lambdas": settings,
        "reference_interval_direct_minus_face_studio_mean_pp": float(model_minus_app.mean()),
        "reference_interval_direct_minus_face_studio_ci95_pp": [float(np.quantile(model_minus_app, .025)), float(np.quantile(model_minus_app, .975))],
        "reference_interval_direct_minus_uvfacefusion_mean_pp": float(model_minus_raw.mean()),
        "reference_interval_direct_minus_uvfacefusion_ci95_pp": [float(np.quantile(model_minus_raw, .025)), float(np.quantile(model_minus_raw, .975))],
        "cross_capture_transfer": cross,
        "rows": [{"dataset": row["dataset"], "subject": row["subject"], "direct_oof": float(oof[i]),
                  "truth": row["truth_ratio"], "interval": row["interval"], "app": row["app_ratio"], "raw": row["raw"]}
                 for i, row in enumerate(combined)],
    }
    destination = data / "endpoint-panshot-subject-cv.json"
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({k: v for k, v in output.items() if k not in ("nested_lambdas", "rows", "cross_capture_transfer")}, indent=2))
    print(json.dumps({"cross_capture_transfer": {k: {a: b for a, b in v.items() if a != "rows"} for k, v in cross.items()}}, indent=2))


if __name__ == "__main__":
    main()
