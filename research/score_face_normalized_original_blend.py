"""Leakage-safe blend using the face-span-normalized endpoint head."""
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


def blend(a, b, weight):
    return np.exp((1 - weight) * np.log(np.maximum(a, 1e-8)) + weight * np.log(np.maximum(b, 1e-8)))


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
    oof_endpoint, oof_original, truth = [], [], []
    for index, target in enumerate(real):
        train = [row for i, row in enumerate(real) if i != index]
        model = endpoint.ridge_fit(np.asarray([r["feature"] for r in train]), np.asarray([r["target_delta"] for r in train]), .01)
        oof_endpoint.append(endpoint.corrected_ratios(model, [target])[0])
        oof_original.append(original[(target["dataset"], target["subject"])])
        truth.append(target["truth_ratio"])
    oof_endpoint, oof_original, truth = map(np.asarray, (oof_endpoint, oof_original, truth))
    weights = np.linspace(0, 1, 21)
    cv = {f"{w:.2f}": float(np.mean(np.abs(blend(oof_original, oof_endpoint, w) / truth - 1) * 100)) for w in weights}
    chosen = min(weights, key=lambda w: cv[f"{w:.2f}"])
    model = endpoint.ridge_fit(np.asarray([r["feature"] for r in real]), np.asarray([r["target_delta"] for r in real]), .01)
    pan = endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)
    endpoint_pred = endpoint.corrected_ratios(model, pan)
    ratios = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    truth_pan = np.asarray([row["truth_ratio"] for row in pan])
    original_pan = np.asarray([ratios[row["subject"]]["predictions"]["Original Face Studio"] for row in pan])
    uv_pan = np.asarray([ratios[row["subject"]]["predictions"]["UVFaceFusion + AST-Face calibration"] for row in pan])
    mixed = blend(original_pan, endpoint_pred, chosen)
    intervals = np.asarray([ratios[row["subject"]]["reference"]["ratio_interval"] for row in pan])
    rng = np.random.default_rng(20261221)
    sampled = rng.uniform(intervals[:, 0], intervals[:, 1], size=(20000, len(pan)))
    diff_orig = (np.abs(mixed[None] / sampled - 1) - np.abs(original_pan[None] / sampled - 1)).mean(1) * 100
    diff_uv = (np.abs(mixed[None] / sampled - 1) - np.abs(uv_pan[None] / sampled - 1)).mean(1) * 100
    output = {
        "real_subjects_for_selection": len(real), "chosen_endpoint_weight": float(chosen), "oof_mape_by_weight": cv,
        "pan_subjects": len(pan), "blend_mape_percent": float(np.mean(np.abs(mixed / truth_pan - 1) * 100)),
        "endpoint_mape_percent": float(np.mean(np.abs(endpoint_pred / truth_pan - 1) * 100)),
        "original_mape_percent": float(np.mean(np.abs(original_pan / truth_pan - 1) * 100)),
        "calibrated_uvfacefusion_mape_percent": float(np.mean(np.abs(uv_pan / truth_pan - 1) * 100)),
        "reference_interval_blend_minus_original_mean_pp": float(diff_orig.mean()),
        "reference_interval_blend_minus_original_ci95_pp": [float(np.quantile(diff_orig, .025)), float(np.quantile(diff_orig, .975))],
        "reference_interval_blend_minus_uv_mean_pp": float(diff_uv.mean()),
        "reference_interval_blend_minus_uv_ci95_pp": [float(np.quantile(diff_uv, .025)), float(np.quantile(diff_uv, .975))],
    }
    (data / "endpoint-face-normalized-original-blend.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
