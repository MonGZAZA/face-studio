"""Leakage-safe geometric blend of endpoint and calibrated UV ratios.

Unlike the existing arithmetic blend, this combines positive ratios in log
space. The blend weight is selected by leave-one-real-subject-out validation;
Pan Shot and other external labels are used only for final scoring.
"""
import json
from pathlib import Path

import numpy as np

import score_endpoint_offset_head as endpoint
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_endpoint_set_invariant import set_invariant_base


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
    pan = endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)
    ratio_results = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    calibration = float(next(iter(ratio_results.values()))["predictions"]["UVFaceFusion + AST-Face calibration"] /
                       next(iter(ratio_results.values()))["predictions"]["UVFaceFusion"])
    weights = np.linspace(0.0, 1.0, 21)
    cv = {}
    for weight in weights:
        errors = []
        for index, target in enumerate(real):
            train = [row for i, row in enumerate(real) if i != index]
            model = endpoint.ridge_fit(np.asarray([r["feature"] for r in train]),
                                       np.asarray([r["target_delta"] for r in train]), 100.0)
            endpoint_ratio = endpoint.corrected_ratios(model, [target])[0]
            uv_ratio = target["raw"] * calibration
            prediction = np.exp(weight * np.log(endpoint_ratio) + (1.0 - weight) * np.log(uv_ratio))
            errors.append(abs(prediction / target["truth_ratio"] - 1.0) * 100.0)
        cv[f"{weight:.2f}"] = float(np.mean(errors))
    chosen = float(weights[np.argmin([cv[f"{w:.2f}"] for w in weights])])
    model = endpoint.ridge_fit(np.asarray([r["feature"] for r in real]),
                               np.asarray([r["target_delta"] for r in real]), 100.0)

    def score(rows, uv_values, truth):
        endpoint_values = endpoint.corrected_ratios(model, rows)
        predictions = np.exp(chosen * np.log(endpoint_values) + (1.0 - chosen) * np.log(uv_values))
        return {
            "subjects": len(rows),
            "endpoint_mape_percent": float(np.mean(abs(endpoint_values / truth - 1.0)) * 100.0),
            "uv_mape_percent": float(np.mean(abs(uv_values / truth - 1.0)) * 100.0),
            "log_blend_mape_percent": float(np.mean(abs(predictions / truth - 1.0)) * 100.0),
        }

    pan_truth = np.asarray([row["truth_ratio"] for row in pan])
    pan_uv = np.asarray([ratio_results[row["subject"]]["predictions"]["UVFaceFusion + AST-Face calibration"] for row in pan])
    output = {"method": "log-space endpoint/UV blend", "training_real_subjects": len(real),
              "chosen_endpoint_weight": chosen, "cv_mape_percent": cv,
              "pan_shot": score(pan, pan_uv, pan_truth)}
    destination = data / "endpoint-log-blend.json"
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
