"""Transfer the Multiface-trained direct ratio head to the RealDenseFace scan cohort."""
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


def mape(prediction, truth):
    return float(np.mean(np.abs(np.asarray(prediction) / np.asarray(truth) - 1.0) * 100.0))


def bootstrap_delta(first, second, reference, seed=20261222):
    truth = np.asarray(reference)
    delta = np.abs(np.asarray(first) / truth - 1.0) * 100.0 - np.abs(np.asarray(second) / truth - 1.0) * 100.0
    draws = np.random.default_rng(seed).choice(delta, size=(20000, len(delta)), replace=True).mean(axis=1)
    return float(delta.mean()), [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]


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
    source_cv = {}
    for lam in lambdas:
        guesses, truths = [], []
        for held in range(len(source)):
            train = [i for i in range(len(source)) if i != held]
            model = direct.fit_ratio_head(source_x[train], source_y[train], lam)
            guesses.append(source[held]["raw"] * np.exp(
                direct.predict_ratio_head(model, source_x[held:held + 1])[0]))
            truths.append(source[held]["truth_ratio"])
        source_cv[lam] = mape(guesses, truths)
    chosen = min(lambdas, key=lambda lam: source_cv[lam])
    model = direct.fit_ratio_head(source_x, source_y, chosen)

    sample = data / "realdenseface-av256-validation"
    references = json.loads((sample / "reference-ratios.json").read_text())["subjects"]
    app_replay = {str(row["subject"]): float(row["ratio"]) for row in
                  json.loads((sample / "face-studio-replay.json").read_text())["rows"] if "ratio" in row}
    comparator_rows = json.loads((data / "realdenseface-av256-validation-comparison.json").read_text())["rows"]
    comparators = {str(row["subject"]): row for row in comparator_rows}
    rows = []
    for subject, reference in references.items():
        frames = [cv2.imread(str(sample / "captures" / subject / f"{view}.png")) for view in range(5)]
        folder = data / "dense-benchmark/uvfacefusion/realdenseface-av256-validation-all/subjects" / subject
        case = yaw.yaw_feature_case(frames, folder, detector, template, faces, uvs, anchors,
                                    "realdenseface-av256-validation", subject)
        prediction = float(case["raw"] * np.exp(direct.predict_ratio_head(
            model, np.asarray([case["feature"]]))[0]))
        other = comparators[subject]
        rows.append({"subject": int(subject), "truth": float(reference["ratio"]),
                     "uvfacefusion": float(case["raw"]), "direct_ratio_head": prediction,
                     "vggtface": float(other["vggtface"]),
                     "face_studio": app_replay.get(subject)})
    truth = np.asarray([row["truth"] for row in rows])
    direct_pred = np.asarray([row["direct_ratio_head"] for row in rows])
    uv = np.asarray([row["uvfacefusion"] for row in rows])
    vgg = np.asarray([row["vggtface"] for row in rows])
    app_mask = np.asarray([row["face_studio"] is not None for row in rows])
    app = np.asarray([row["face_studio"] for row in rows if row["face_studio"] is not None])
    app_truth = truth[app_mask]
    output = {
        "dataset": "RealDenseFace-Ava256 validation; five views and registered mesh ratio references",
        "training_dataset": "Multiface; nine real-scan subjects",
        "subjects": len(rows), "selected_lambda": float(chosen),
        "source_loso_mape_by_lambda": {str(key): value for key, value in source_cv.items()},
        "mape_percent": {"direct_ratio_head": mape(direct_pred, truth),
                         "uvfacefusion": mape(uv, truth), "vggtface": mape(vgg, truth),
                         "face_studio_matched": mape(app, app_truth)},
        "direct_minus_uvfacefusion_pp": bootstrap_delta(direct_pred, uv, truth),
        "direct_minus_vggtface_pp": bootstrap_delta(direct_pred, vgg, truth),
        "direct_minus_face_studio_matched_pp": bootstrap_delta(direct_pred[app_mask], app, app_truth),
        "rows": rows,
    }
    destination = data / "endpoint-direct-ratio-realdenseface.json"
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: value for key, value in output.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
