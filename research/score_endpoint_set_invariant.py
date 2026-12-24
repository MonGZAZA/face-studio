"""Endpoint-offset head with permutation-invariant five-view features."""
import json
from pathlib import Path

import numpy as np
import cv2

import score_endpoint_offset_head as endpoint
from dense_ply_io import read_ply
from ratio_geometry import project
from ratio_multiview_refinement import photo_correspondences
from ratio_uv_anchors import estimate_uv_cameras
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import measure, reference_anchors
from score_eye_width import face_bounds


def set_invariant_base(data, dataset, subject, detector, template, faces, uvs, anchors,
                       allow_missing_views=False, view_count=5):
    root = data / dataset
    if type(view_count) is not int or view_count < 2:
        raise ValueError("Set-invariant correction requires at least two declared views")
    frames = [cv2.imread(str(root / "captures" / str(subject) / f"{i}.png")) for i in range(view_count)]
    if any(frame is None for frame in frames):
        raise ValueError(f"Missing one of the {view_count} declared capture views")
    folder = data / "dense-benchmark/uvfacefusion" / f"{dataset}-all" / "subjects" / str(subject)
    vertices, returned = read_ply(folder / "result.ply")
    if not np.array_equal(returned, faces):
        raise ValueError("unexpected UVFaceFusion topology")
    sizes = [frame.shape[1::-1] for frame in frames]
    ids, pixels = photo_correspondences(folder, template, uvs, frames)
    projections = estimate_uv_cameras(vertices[ids], pixels, sizes, allow_missing=allow_missing_views)[0]
    raw, points = measure(vertices, anchors)
    bounds = face_bounds(folder, sizes)
    detected = np.asarray([detector.detect(frame, np.asarray(bound)) for frame, bound in zip(frames, bounds, strict=True)])
    residual = detected - project(projections, points)
    spans = np.asarray([max(float(bound[1][0] - bound[0][0]), float(bound[1][1] - bound[0][1])) for bound in bounds])
    residual = residual / spans[:, None, None] * 100.0
    valid_views = np.isfinite(residual).all(axis=(1, 2))
    minimum_views = min(3, view_count)
    if valid_views.sum() < minimum_views:
        raise ValueError(f"Only {int(valid_views.sum())} usable view cameras; at least {minimum_views} are required")
    features = [np.log(max(raw, 1e-8))]
    for landmark in range(4):
        values = residual[valid_views, landmark, :]
        features.extend(values.mean(axis=0)); features.extend(np.median(values, axis=0))
        features.extend(values.std(axis=0)); features.extend(values.min(axis=0)); features.extend(values.max(axis=0))
        norms = np.linalg.norm(values, axis=1)
        features.extend([norms.mean(), norms.std(), np.median(norms)])
    if allow_missing_views:
        features.append(float(valid_views.mean()))
    return {"dataset": dataset, "subject": str(subject), "raw": raw,
            "feature": np.asarray(features), "view_features": residual.reshape(view_count, 8),
            "view_projections": projections, "view_detected": detected,
            "view_spans": spans, "valid_views": valid_views, "view_count": view_count,
            "vertices": vertices, "points": points}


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
    lambdas = (0.01, 0.1, 1.0, 10.0, 100.0)
    cv = {}
    for lam in lambdas:
        errors = []
        for index, target in enumerate(real):
            train = [row for i, row in enumerate(real) if i != index]
            model = endpoint.ridge_fit(np.asarray([r["feature"] for r in train]), np.asarray([r["target_delta"] for r in train]), lam)
            prediction = endpoint.corrected_ratios(model, [target])[0]
            errors.append(abs(prediction / target["truth_ratio"] - 1) * 100)
        cv[str(lam)] = {"mean_mape_percent": float(np.mean(errors)), "subject_errors_percent": [float(x) for x in errors]}
    chosen = min(lambdas, key=lambda lam: cv[str(lam)]["mean_mape_percent"])
    model = endpoint.ridge_fit(np.asarray([r["feature"] for r in real]), np.asarray([r["target_delta"] for r in real]), chosen)
    predicted = endpoint.corrected_ratios(model, pan)
    truth = np.asarray([row["truth_ratio"] for row in pan])
    ratios = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    original = np.asarray([ratios[row["subject"]]["predictions"]["Original Face Studio"] for row in pan])
    uv = np.asarray([ratios[row["subject"]]["predictions"]["UVFaceFusion + AST-Face calibration"] for row in pan])
    intervals = np.asarray([ratios[row["subject"]]["reference"]["ratio_interval"] for row in pan])
    rng = np.random.default_rng(20261221); sampled = rng.uniform(intervals[:, 0], intervals[:, 1], size=(20000, len(pan)))
    ep_err = np.abs(predicted[None] / sampled - 1).mean(1) * 100; orig_err = np.abs(original[None] / sampled - 1).mean(1) * 100; uv_err = np.abs(uv[None] / sampled - 1).mean(1) * 100
    output = {
        "real_subjects": len(real), "chosen_lambda": float(chosen), "cv": cv, "pan_subjects": len(pan),
        "set_invariant_endpoint_mape_percent": float(np.mean(np.abs(predicted / truth - 1) * 100)),
        "original_mape_percent": float(np.mean(np.abs(original / truth - 1) * 100)),
        "calibrated_uvfacefusion_mape_percent": float(np.mean(np.abs(uv / truth - 1) * 100)),
        "endpoint_minus_original_pp": float(np.mean(np.abs(predicted / truth - 1) * 100) - np.mean(np.abs(original / truth - 1) * 100)),
        "endpoint_minus_uv_pp": float(np.mean(np.abs(predicted / truth - 1) * 100) - np.mean(np.abs(uv / truth - 1) * 100)),
        "reference_interval_endpoint_minus_original_mean_pp": float(np.mean(ep_err - orig_err)),
        "reference_interval_endpoint_minus_original_ci95_pp": [float(np.quantile(ep_err - orig_err, .025)), float(np.quantile(ep_err - orig_err, .975))],
        "reference_interval_endpoint_minus_uv_mean_pp": float(np.mean(ep_err - uv_err)),
        "reference_interval_endpoint_minus_uv_ci95_pp": [float(np.quantile(ep_err - uv_err, .025)), float(np.quantile(ep_err - uv_err, .975))],
        "subjects": [{"subject": row["subject"], "prediction": float(predicted[i]), "truth": float(truth[i]),
                      "endpoint_error_percent": float(abs(predicted[i] / truth[i] - 1) * 100),
                      "original_error_percent": float(abs(original[i] / truth[i] - 1) * 100)} for i, row in enumerate(pan)],
    }
    (data / "endpoint-set-invariant.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
