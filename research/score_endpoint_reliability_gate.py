"""Gate the face-span endpoint correction using out-of-fold reliability signals."""
import json
from pathlib import Path

import numpy as np

import score_endpoint_offset_head as endpoint
from score_endpoint_face_normalized import face_normalized_base
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors


def replay_ratios(data, dataset):
    path = data / dataset / "face-studio-replay.json"
    if not path.exists():
        return {}
    return {str(row["subject"]): float(row["ratio"]) for row in json.loads(path.read_text())["rows"] if "ratio" in row}


def main(root=Path("research-data")):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy")
    anchors = reference_anchors(template, faces, uvs)
    endpoint.base_case = lambda data_, dataset, subject, detector_, template_, faces_, uvs_, anchors_: face_normalized_base(
        data_, dataset, subject, detector_, template_, faces_, uvs_, anchors_)
    real = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    original = {}
    for dataset in ("multiface-holdout", "multiface-expansion", "multiface-fresh-v1", "multiface-fresh-v2"):
        original.update({(dataset, subject): value for subject, value in replay_ratios(data, dataset).items()})
    real = [row for row in real if (row["dataset"], row["subject"]) in original]

    oof = []
    for index, target in enumerate(real):
        train = [row for i, row in enumerate(real) if i != index]
        model = endpoint.ridge_fit(np.asarray([r["feature"] for r in train]), np.asarray([r["target_delta"] for r in train]), .01)
        offset = endpoint.ridge_predict(model, np.asarray([target["feature"]]))[0]
        endpoint_ratio = endpoint.corrected_ratios(model, [target])[0]
        oof.append({"endpoint": endpoint_ratio, "original": original[(target["dataset"], target["subject"])],
                    "truth": target["truth_ratio"], "offset_norm": float(np.linalg.norm(offset)),
                    "offset_max": float(np.max(np.abs(offset))), "residual_rms": float(np.std(target["feature"][1:]))})
    # Select one simple reliability signal and threshold from OOF only.
    signals = {name: np.asarray([row[name] for row in oof]) for name in ("offset_norm", "offset_max", "residual_rms")}
    thresholds = {name: np.unique(np.r_[0.0, values, np.quantile(values, np.linspace(.1, .9, 17))]) for name, values in signals.items()}
    candidates = {}
    for name, values in signals.items():
        for threshold in thresholds[name]:
            use = values <= threshold
            prediction = np.asarray([row["endpoint"] if take else row["original"] for row, take in zip(oof, use, strict=True)])
            candidates[f"{name}<={threshold:.8g}"] = {"signal": name, "threshold": float(threshold), "used_endpoint": int(use.sum()),
                                                        "mape_percent": None}
    truth = np.asarray([row["truth"] for row in oof])
    for item in candidates.values():
        values = signals[item["signal"]]
        use = values <= item["threshold"]
        prediction = np.asarray([row["endpoint"] if take else row["original"] for row, take in zip(oof, use, strict=True)])
        item["mape_percent"] = float(np.mean(np.abs(prediction / truth - 1) * 100))
    chosen_key = min(candidates, key=lambda key: candidates[key]["mape_percent"])
    chosen = candidates[chosen_key]

    model = endpoint.ridge_fit(np.asarray([r["feature"] for r in real]), np.asarray([r["target_delta"] for r in real]), .01)
    pan = endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)
    offsets = endpoint.ridge_predict(model, np.asarray([row["feature"] for row in pan]))
    endpoint_pred = endpoint.corrected_ratios(model, pan)
    ratios = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    truth_pan = np.asarray([row["truth_ratio"] for row in pan])
    original_pan = np.asarray([ratios[row["subject"]]["predictions"]["Original Face Studio"] for row in pan])
    uv_pan = np.asarray([ratios[row["subject"]]["predictions"]["UVFaceFusion + AST-Face calibration"] for row in pan])
    pan_signal = {"offset_norm": np.linalg.norm(offsets, axis=1), "offset_max": np.max(np.abs(offsets), axis=1),
                  "residual_rms": np.std(np.asarray([row["feature"][1:] for row in pan]), axis=1)}[chosen["signal"]]
    use = pan_signal <= chosen["threshold"]
    gated = np.where(use, endpoint_pred, original_pan)
    output = {
        "real_subjects": len(real), "oof_subjects": len(oof), "chosen_gate": chosen, "candidate_gates": candidates,
        "pan_subjects": len(pan), "pan_endpoint_used": int(use.sum()),
        "gated_mape_percent": float(np.mean(np.abs(gated / truth_pan - 1) * 100)),
        "endpoint_mape_percent": float(np.mean(np.abs(endpoint_pred / truth_pan - 1) * 100)),
        "original_mape_percent": float(np.mean(np.abs(original_pan / truth_pan - 1) * 100)),
        "calibrated_uvfacefusion_mape_percent": float(np.mean(np.abs(uv_pan / truth_pan - 1) * 100)),
    }
    (data / "endpoint-reliability-gate.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
