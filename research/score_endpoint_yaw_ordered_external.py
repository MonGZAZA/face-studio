"""Evaluate the frozen yaw-ordered endpoint head on external cohorts."""
import json
from pathlib import Path

import numpy as np

import score_endpoint_offset_head as endpoint
from score_endpoint_yaw_ordered import yaw_base
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors


def main(root=Path("research-data")):
    data = Path(root); detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"; template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy"); anchors = reference_anchors(template, faces, uvs)
    endpoint.base_case = lambda data_, dataset, subject, detector_, template_, faces_, uvs_, anchors_: yaw_base(data_, dataset, subject, detector_, template_, faces_, uvs_, anchors_)
    real = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    model = endpoint.ridge_fit(np.asarray([r["feature"] for r in real]), np.asarray([r["target_delta"] for r in real]), 0.01)
    output = {"training_real_subjects": len(real), "chosen_lambda": 0.01, "cohorts": {}}
    pan = endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors); pred = endpoint.corrected_ratios(model, pan)
    table = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    truth = np.asarray([r["truth_ratio"] for r in pan]); original = np.asarray([table[r["subject"]]["predictions"]["Original Face Studio"] for r in pan])
    intervals = np.asarray([table[r["subject"]]["reference"]["ratio_interval"] for r in pan]); rng = np.random.default_rng(20261221); sample = rng.uniform(intervals[:, 0], intervals[:, 1], size=(20000, len(pan)))
    ep_err = np.abs(pred[None] / sample - 1).mean(1) * 100; orig_err = np.abs(original[None] / sample - 1).mean(1) * 100
    output["cohorts"]["pan-shot-final"] = {"subjects": len(pan), "mape_percent": float(np.mean(np.abs(pred / truth - 1) * 100)),
        "face_studio_mape_percent": float(np.mean(np.abs(original / truth - 1) * 100)),
        "reference_interval_minus_original_mean_pp": float(np.mean(ep_err - orig_err)),
        "reference_interval_minus_original_ci95_pp": [float(np.quantile(ep_err - orig_err, .025)), float(np.quantile(ep_err - orig_err, .975))]}

    # Separate fresh phone cohort, scored without using its references for fit or selection.
    fresh_refs = json.loads((data / "pan-shot-fresh/reference-results.json").read_text())["subjects"]
    fresh_replay = json.loads((data / "pan-shot-fresh/face-studio-replay.json").read_text())["rows"]
    fresh_original = {str(row["subject"]): float(row["ratio"]) for row in fresh_replay}
    fresh_rows = []
    for subject, reference in fresh_refs.items():
        if reference.get("ratio") is None or subject not in fresh_original:
            continue
        try:
            row = endpoint.base_case(data, "pan-shot-fresh", subject, detector, template, faces, uvs, anchors)
        except (ValueError, FileNotFoundError):
            continue
        fresh_rows.append((row, float(reference["ratio"]), reference["ratio_interval"], fresh_original[subject]))
    fresh_pred = endpoint.corrected_ratios(model, [row for row, _, _, _ in fresh_rows])
    fresh_uv = np.asarray([row["raw"] for row, _, _, _ in fresh_rows])
    fresh_truth = np.asarray([truth for _, truth, _, _ in fresh_rows])
    fresh_app = np.asarray([baseline for _, _, _, baseline in fresh_rows])
    fresh_intervals = np.asarray([interval for _, _, interval, _ in fresh_rows])
    fresh_samples = rng.uniform(fresh_intervals[:, 0], fresh_intervals[:, 1], size=(20000, len(fresh_rows)))
    fresh_ep_err = np.abs(fresh_pred[None, :] / fresh_samples - 1) * 100
    fresh_uv_err = np.abs(fresh_uv[None, :] / fresh_samples - 1) * 100
    fresh_app_err = np.abs(fresh_app[None, :] / fresh_samples - 1) * 100
    fresh_delta = fresh_ep_err.mean(axis=1) - fresh_app_err.mean(axis=1)
    fresh_uv_delta = fresh_uv_err.mean(axis=1) - fresh_app_err.mean(axis=1)
    output["cohorts"]["pan-shot-fresh"] = {
        "subjects": len(fresh_rows),
        "yaw_head_mape_percent": float(np.mean(np.abs(fresh_pred / fresh_truth - 1) * 100)),
        "uvfacefusion_mape_percent": float(np.mean(np.abs(fresh_uv / fresh_truth - 1) * 100)),
        "face_studio_mape_percent": float(np.mean(np.abs(fresh_app / fresh_truth - 1) * 100)),
        "reference_interval_yaw_minus_face_studio_mean_pp": float(np.mean(fresh_delta)),
        "reference_interval_yaw_minus_face_studio_ci95_pp": [float(np.quantile(fresh_delta, .025)), float(np.quantile(fresh_delta, .975))],
        "reference_interval_uv_minus_face_studio_mean_pp": float(np.mean(fresh_uv_delta)),
        "reference_interval_uv_minus_face_studio_ci95_pp": [float(np.quantile(fresh_uv_delta, .025)), float(np.quantile(fresh_uv_delta, .975))],
    }
    row4 = endpoint.base_case(data, "4dmaja-real", "0", detector, template, faces, uvs, anchors); p4 = endpoint.corrected_ratios(model, [row4])[0]; ref4 = json.loads((data / "4dmaja-real/ratio-results.json").read_text())["subjects"]["0"]; t4 = ref4["reference"]["ratio"]
    output["cohorts"]["4dmaja-real"] = {"yaw_head_error_percent": float(abs(p4 / t4 - 1) * 100),
        "uvfacefusion_error_percent": float(abs(row4["raw"] / t4 - 1) * 100), "prediction": float(p4), "uvfacefusion_prediction": float(row4["raw"])}
    cross = json.loads((data / "cross-dataset-ratios.json").read_text())
    for dataset, key in (("stirling-public", "stirling_public"), ("cafca-sample", "cafca_synthetic")):
        errors = []; raw_errors = []
        for subject, entry in cross[key].items():
            try: row = endpoint.base_case(data, dataset, subject, detector, template, faces, uvs, anchors)
            except (ValueError, FileNotFoundError): continue
            p = endpoint.corrected_ratios(model, [row])[0]; t = entry["reference"]["measurements"][2]
            errors.append(float(abs(p / t - 1) * 100)); raw_errors.append(float(abs(row["raw"] / t - 1) * 100))
        output["cohorts"][dataset] = {"subjects": len(errors), "yaw_head_mape_percent": float(np.mean(errors)) if errors else None,
            "uvfacefusion_mape_percent": float(np.mean(raw_errors)) if raw_errors else None}
    (data / "endpoint-yaw-ordered-external.json").write_text(json.dumps(output, indent=2) + "\n"); print(json.dumps(output, indent=2))


if __name__ == "__main__": main()
