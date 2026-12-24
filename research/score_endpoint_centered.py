"""Ablation: remove per-view 2-D translation drift before endpoint pooling.

The existing set-invariant head uses detector-minus-projection residuals.  This
variant subtracts the mean residual of the four measured endpoints in each
view, and centers the 3-D training target by the endpoint centroid.  A common
translation cannot change either width, so this is a geometric nuisance
normalization rather than a ratio calibration.  All model selection remains
leave-one-subject-out on the real-scan rows.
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


def centered_base(data, dataset, subject, detector, template, faces, uvs, anchors):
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
    residual -= residual.mean(axis=1, keepdims=True)
    features = [np.log(max(raw, 1e-8))]
    for landmark in range(4):
        values = residual[:, landmark, :]
        features.extend(values.mean(axis=0)); features.extend(np.median(values, axis=0))
        features.extend(values.std(axis=0)); features.extend(values.min(axis=0)); features.extend(values.max(axis=0))
        norms = np.linalg.norm(values, axis=1)
        features.extend([norms.mean(), norms.std(), np.median(norms)])
    return {"dataset": dataset, "subject": str(subject), "raw": raw,
            "feature": np.asarray(features), "vertices": vertices, "points": points}


def corrected_ratios(model, rows):
    offsets = endpoint.ridge_predict(model, np.asarray([row["feature"] for row in rows]))
    values = []
    for row, offset in zip(rows, offsets, strict=True):
        scale = np.linalg.norm(row["points"][2] - row["points"][3])
        correction = offset.reshape(4, 3)
        correction -= correction.mean(axis=0, keepdims=True)
        points = row["points"] + correction * scale
        values.append(np.linalg.norm(points[0] - points[1]) / np.linalg.norm(points[2] - points[3]))
    return np.asarray(values)


def main(root=Path("research-data")):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy")
    anchors = reference_anchors(template, faces, uvs)
    endpoint.base_case = lambda data_, dataset, subject, detector_, template_, faces_, uvs_, anchors_: centered_base(
        data_, dataset, subject, detector_, template_, faces_, uvs_, anchors_)
    real = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    pan = endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)
    lambdas = (0.01, 0.1, 1.0, 10.0, 100.0)
    cv = {}
    for lam in lambdas:
        errors = []
        for index, target in enumerate(real):
            train = [row for i, row in enumerate(real) if i != index]
            model = endpoint.ridge_fit(np.asarray([r["feature"] for r in train]),
                                       np.asarray([r["target_delta"] for r in train]), lam)
            prediction = corrected_ratios(model, [target])[0]
            errors.append(abs(prediction / target["truth_ratio"] - 1) * 100)
        cv[str(lam)] = {"mape_percent": float(np.mean(errors)), "subject_errors_percent": [float(x) for x in errors]}
    chosen = min(lambdas, key=lambda lam: cv[str(lam)]["mape_percent"])
    model = endpoint.ridge_fit(np.asarray([r["feature"] for r in real]),
                               np.asarray([r["target_delta"] for r in real]), chosen)
    predicted = corrected_ratios(model, pan)
    truth = np.asarray([row["truth_ratio"] for row in pan])
    raw = np.asarray([row["raw"] for row in pan])
    output = {
        "method": "per-view endpoint-centred residuals",
        "real_subjects": len(real), "pan_subjects": len(pan), "chosen_lambda": float(chosen),
        "cv": cv,
        "pan_mape_percent": float(np.mean(np.abs(predicted / truth - 1) * 100)),
        "pan_raw_uv_mape_percent": float(np.mean(np.abs(raw / truth - 1) * 100)),
        "pan_delta_pp": float(np.mean(np.abs(predicted / truth - 1) * 100) - np.mean(np.abs(raw / truth - 1) * 100)),
    }
    destination = data / "endpoint-centered.json"
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
