"""Apply the frozen permutation-invariant endpoint head to the independent 4DMaja case."""
import json
from pathlib import Path

import numpy as np

import score_endpoint_offset_head as endpoint
from score_endpoint_set_invariant import set_invariant_base
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors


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
    # Frozen from subject-level CV on the nine real Multiface subjects.
    chosen_lambda = 100.0
    model = endpoint.ridge_fit(np.asarray([r["feature"] for r in real]),
                               np.asarray([r["target_delta"] for r in real]), chosen_lambda)
    row = endpoint.base_case(data, "4dmaja-real", "0", detector, template, faces, uvs, anchors)
    prediction = endpoint.corrected_ratios(model, [row])[0]
    reference = json.loads((data / "4dmaja-real/ratio-results.json").read_text())["subjects"]["0"]
    truth = float(reference["reference"]["ratio"])
    original = float(reference["predictions"]["Original Face Studio"])
    uv = float(reference["predictions"]["UVFaceFusion + AST-Face calibration"])
    low, high = reference["reference"]["ratio_interval"]
    rng = np.random.default_rng(20261221)
    sampled = rng.uniform(low, high, size=200000)
    endpoint_error = np.abs(prediction / sampled - 1) * 100
    original_error = np.abs(original / sampled - 1) * 100
    uv_error = np.abs(uv / sampled - 1) * 100
    output = {
        "training_real_subjects": len(real), "chosen_lambda": chosen_lambda,
        "truth_ratio": truth, "endpoint_ratio": float(prediction),
        "original_ratio": original, "calibrated_uv_ratio": uv,
        "endpoint_error_percent": float(abs(prediction / truth - 1) * 100),
        "original_error_percent": float(abs(original / truth - 1) * 100),
        "calibrated_uv_error_percent": float(abs(uv / truth - 1) * 100),
        "reference_interval_endpoint_minus_original_mean_pp": float(np.mean(endpoint_error - original_error)),
        "reference_interval_endpoint_minus_original_ci95_pp": [float(np.quantile(endpoint_error - original_error, .025)), float(np.quantile(endpoint_error - original_error, .975))],
        "reference_interval_endpoint_minus_uv_mean_pp": float(np.mean(endpoint_error - uv_error)),
        "reference_interval_endpoint_minus_uv_ci95_pp": [float(np.quantile(endpoint_error - uv_error, .025)), float(np.quantile(endpoint_error - uv_error, .975))],
        "reference_ratio_interval": reference["reference"]["ratio_interval"],
    }
    (data / "endpoint-set-invariant-4dmaja-transfer.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
