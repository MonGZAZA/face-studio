"""Cross-view endpoint head with explicit mirrored-view drift features.

The existing set-invariant head pools views; this ablation retains yaw-ordered
left/right pair sums and differences.  The pairwise terms are intended to
separate stable anatomy from view-dependent detector drift.
"""
import json
from pathlib import Path

import cv2
import numpy as np

import score_endpoint_offset_head as endpoint
from dense_ply_io import read_ply
from ratio_geometry import project
from ratio_multiview_refinement import photo_correspondences
from ratio_rtmpose import FaceLandmarks
from ratio_uv_anchors import estimate_uv_cameras
from score_dense_benchmark import measure, reference_anchors
from score_eye_width import face_bounds


def pairwise_base(data, dataset, subject, detector, template, faces, uvs, anchors):
    root = data / dataset
    frames = [cv2.imread(str(root / "captures" / str(subject) / f"{i}.png")) for i in range(5)]
    folder = data / "dense-benchmark/uvfacefusion" / f"{dataset}-all" / "subjects" / str(subject)
    vertices, returned = read_ply(folder / "result.ply")
    if not np.array_equal(returned, faces):
        raise ValueError("unexpected UVFaceFusion topology")
    sizes = [frame.shape[1::-1] for frame in frames]
    ids, pixels = photo_correspondences(folder, template, uvs, frames)
    projections = estimate_uv_cameras(vertices[ids], pixels, sizes)[0]
    raw, points = measure(vertices, anchors)
    bounds = face_bounds(folder, sizes)
    detected = np.asarray([detector.detect(frame, np.asarray(bound)) for frame, bound in zip(frames, bounds, strict=True)])
    residual = detected - project(projections, points)
    spans = np.asarray([max(float(bound[1][0] - bound[0][0]), float(bound[1][1] - bound[0][1])) for bound in bounds])
    residual = residual / spans[:, None, None] * 100.0
    yaws = []
    for camera in projections:
        _, _, center, *_ = cv2.decomposeProjectionMatrix(camera)
        center = center[:3, 0] / center[3, 0]
        yaws.append(float(np.arctan2(center[0], center[2])))
    ordered = residual[np.argsort(yaws)]
    # Keep full view identity, then append pairwise statistics. For five views,
    # pair the two extremes, the next two, and retain the middle view.
    pair_features = []
    for left, right in ((0, 4), (1, 3)):
        pair_features.extend(((ordered[left] + ordered[right]) / 2).ravel())
        pair_features.extend((ordered[left] - ordered[right]).ravel())
    feature = np.r_[np.log(max(raw, 1e-8)), ordered.ravel(), pair_features]
    return {"dataset": dataset, "subject": str(subject), "raw": raw, "feature": feature,
            "vertices": vertices, "points": points, "yaws": np.asarray(yaws)}


def evaluate(real, pan, lambdas=(.01, .1, 1., 10., 100.)):
    cv = {}
    for lam in lambdas:
        errors = []
        for index, target in enumerate(real):
            train = [r for i, r in enumerate(real) if i != index]
            model = endpoint.ridge_fit(np.asarray([r["feature"] for r in train]),
                                       np.asarray([r["target_delta"] for r in train]), lam)
            prediction = endpoint.corrected_ratios(model, [target])[0]
            errors.append(abs(prediction / target["truth_ratio"] - 1) * 100)
        cv[str(lam)] = {"mean_mape_percent": float(np.mean(errors)),
                        "subject_errors_percent": [float(error) for error in errors]}
    chosen = min(lambdas, key=lambda lam: cv[str(lam)]["mean_mape_percent"])
    model = endpoint.ridge_fit(np.asarray([r["feature"] for r in real]),
                               np.asarray([r["target_delta"] for r in real]), chosen)
    predictions = endpoint.corrected_ratios(model, pan)
    truth = np.asarray([r["truth_ratio"] for r in pan])
    return chosen, cv, predictions, truth


def main(root=Path("research-data")):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy")
    anchors = reference_anchors(template, faces, uvs)
    endpoint.base_case = lambda *args: pairwise_base(*args)
    real = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    pan = endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)
    chosen, cv, predictions, truth = evaluate(real, pan)
    raw = np.asarray([row["raw"] for row in pan])
    ratio_rows = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    original = np.asarray([ratio_rows[row["subject"]]["predictions"]["Original Face Studio"] for row in pan])
    calibrated_uv = np.asarray([ratio_rows[row["subject"]]["predictions"]["UVFaceFusion + AST-Face calibration"] for row in pan])
    intervals = np.asarray([ratio_rows[row["subject"]]["reference"]["ratio_interval"] for row in pan])
    rng = np.random.default_rng(20261223)
    sampled = rng.uniform(intervals[:, 0], intervals[:, 1], size=(20000, len(pan)))
    pair_error = np.abs(predictions[None] / sampled - 1).mean(1) * 100
    original_error = np.abs(original[None] / sampled - 1).mean(1) * 100
    uv_error = np.abs(calibrated_uv[None] / sampled - 1).mean(1) * 100
    output = {
        "real_subjects": len(real), "pan_subjects": len(pan),
        "feature_dimension": int(len(real[0]["feature"])), "chosen_lambda": float(chosen), "cv": cv,
        "pan_shot_mape_percent": float(np.mean(np.abs(predictions / truth - 1) * 100)),
        "pan_raw_uvfacefusion_mape_percent": float(np.mean(np.abs(raw / truth - 1) * 100)),
        "pan_minus_original_pp": float(np.mean(np.abs(predictions / truth - 1) * 100) - np.mean(np.abs(original / truth - 1) * 100)),
        "reference_interval_minus_original_mean_pp": float(np.mean(pair_error - original_error)),
        "reference_interval_minus_original_ci95_pp": [float(np.quantile(pair_error - original_error, .025)),
                                                        float(np.quantile(pair_error - original_error, .975))],
        "reference_interval_minus_calibrated_uv_mean_pp": float(np.mean(pair_error - uv_error)),
        "reference_interval_minus_calibrated_uv_ci95_pp": [float(np.quantile(pair_error - uv_error, .025)),
                                                            float(np.quantile(pair_error - uv_error, .975))],
        "subjects": [{"subject": row["subject"], "prediction": float(predictions[i]),
                      "truth": float(truth[i])} for i, row in enumerate(pan)],
    }
    (data / "endpoint-pairwise-head.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
