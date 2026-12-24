"""Add the locally available five-view Multiface pilot to endpoint-head training."""
import json
from pathlib import Path

import numpy as np

import score_endpoint_offset_head as endpoint
from score_endpoint_set_invariant import set_invariant_base
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_multiface_pilot import camera_blocks


def main(root=Path("research-data")):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy")
    anchors = reference_anchors(template, faces, uvs)
    endpoint.base_case = lambda data_, dataset, subject, detector_, template_, faces_, uvs_, anchors_: set_invariant_base(
        data_, dataset, subject, detector_, template_, faces_, uvs_, anchors_)
    real = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)

    pilot = data / "multiface-pilot"
    provenance = json.loads((pilot / "capture-provenance.json").read_text())
    report = json.loads((pilot / "pilot-results.json").read_text())
    cameras = camera_blocks(pilot / "metadata.tar")
    photos = []
    for photo in provenance["photos"]:
        intrinsics, extrinsics = cameras[photo["camera"]]
        photos.append({"intrinsics": intrinsics.tolist(), "extrinsics": extrinsics.tolist()})
    row = endpoint.base_case(data, "multiface-pilot", "0", detector, template, faces, uvs, anchors)
    pilot_item = {"dataset": "multiface-pilot", "subject": "0", "photos": photos, "uvs": uvs}
    target = endpoint.registered_reference(data, pilot_item, row,
                                           np.asarray(report["reference"]["landmarks_mm"]), template)
    scale = np.linalg.norm(row["points"][2] - row["points"][3])
    row["target_delta"] = ((target - row["points"]) / scale).ravel()
    row["truth_ratio"] = float(report["reference"]["ratio"])
    real.append(row)

    lambdas = (0.01, 0.1, 1.0, 10.0, 100.0)
    cv = {}
    for lam in lambdas:
        errors = []
        for index, target_row in enumerate(real):
            train = [r for i, r in enumerate(real) if i != index]
            model = endpoint.ridge_fit(np.asarray([r["feature"] for r in train]), np.asarray([r["target_delta"] for r in train]), lam)
            prediction = endpoint.corrected_ratios(model, [target_row])[0]
            errors.append(abs(prediction / target_row["truth_ratio"] - 1) * 100)
        cv[str(lam)] = {"mean_mape_percent": float(np.mean(errors)), "subject_errors_percent": [float(x) for x in errors]}
    chosen = min(lambdas, key=lambda lam: cv[str(lam)]["mean_mape_percent"])
    model = endpoint.ridge_fit(np.asarray([r["feature"] for r in real]), np.asarray([r["target_delta"] for r in real]), chosen)
    pan = endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)
    predicted = endpoint.corrected_ratios(model, pan)
    truth = np.asarray([r["truth_ratio"] for r in pan])
    ratio_table = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    original_values = np.asarray([ratio_table[r["subject"]]["predictions"]["Original Face Studio"] for r in pan])
    intervals = np.asarray([ratio_table[r["subject"]]["reference"]["ratio_interval"] for r in pan])
    rng = np.random.default_rng(20261221)
    sampled = rng.uniform(intervals[:, 0], intervals[:, 1], size=(20000, len(pan)))
    endpoint_err = np.abs(predicted[None, :] / sampled - 1).mean(axis=1) * 100
    original_err = np.abs(original_values[None, :] / sampled - 1).mean(axis=1) * 100
    output = {"real_subjects": len(real), "pilot_reference_method": report["reference"]["method"],
              "chosen_lambda": float(chosen), "cv": cv,
              "pan_shot_mape_percent": float(np.mean(np.abs(predicted / truth - 1) * 100)),
              "original_mape_percent": float(np.mean(np.abs(original_values / truth - 1) * 100)),
              "reference_interval_endpoint_minus_original_mean_pp": float(np.mean(endpoint_err - original_err)),
              "reference_interval_endpoint_minus_original_ci95_pp": [float(np.quantile(endpoint_err - original_err, .025)), float(np.quantile(endpoint_err - original_err, .975))],
              "subjects": [{"subject": r["subject"], "prediction": float(predicted[i]), "truth": float(truth[i])} for i, r in enumerate(pan)]}
    for dataset, subject in (("4dmaja-real", "0"),):
        row = endpoint.base_case(data, dataset, subject, detector, template, faces, uvs, anchors)
        pred = float(endpoint.corrected_ratios(model, [row])[0])
        ref = json.loads((data / dataset / "ratio-results.json").read_text())["subjects"][subject]
        true = float(ref["reference"]["ratio"])
        output[dataset] = {"prediction": pred, "truth_ratio": true, "error_percent": abs(pred / true - 1) * 100}
    cross = json.loads((data / "cross-dataset-ratios.json").read_text())
    for dataset, key in (("stirling-public", "stirling_public"), ("cafca-sample", "cafca_synthetic")):
        rows = []
        for subject, entry in cross[key].items():
            try:
                row = endpoint.base_case(data, dataset, subject, detector, template, faces, uvs, anchors)
            except (ValueError, FileNotFoundError):
                continue
            pred = float(endpoint.corrected_ratios(model, [row])[0]); true = float(entry["reference"]["measurements"][2])
            rows.append({"subject": subject, "prediction": pred, "truth_ratio": true, "error_percent": abs(pred / true - 1) * 100})
        output[dataset] = {"subjects": len(rows), "mape_percent": float(np.mean([r["error_percent"] for r in rows])) if rows else None, "rows": rows}
    (data / "endpoint-set-invariant-plus-pilot.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
