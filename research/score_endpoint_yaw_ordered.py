"""Endpoint head using camera-yaw ordering instead of arbitrary photo index."""
import json
from pathlib import Path

import cv2
import numpy as np

import score_endpoint_offset_head as endpoint
from dense_ply_io import read_ply
from ratio_geometry import project
from ratio_multiview_refinement import photo_correspondences
from ratio_uv_anchors import estimate_uv_cameras
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import measure, reference_anchors
from score_eye_width import face_bounds


def yaw_feature_case(frames, folder, detector, template, faces, uvs, anchors, dataset, subject):
    if len(frames) != 5 or any(frame is None for frame in frames):
        raise ValueError("five readable input frames are required")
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
    order = np.argsort(yaws)
    ordered = residual[order]
    feature = np.r_[np.log(max(raw, 1e-8)), ordered[:, :].ravel()]
    return {"dataset": dataset, "subject": str(subject), "raw": raw, "feature": feature,
            "vertices": vertices, "points": points, "yaws": np.asarray(yaws)}


def yaw_base(data, dataset, subject, detector, template, faces, uvs, anchors):
    root = data / dataset
    frames = [cv2.imread(str(root / "captures" / str(subject) / f"{i}.png")) for i in range(5)]
    folder = data / "dense-benchmark/uvfacefusion" / f"{dataset}-all" / "subjects" / str(subject)
    return yaw_feature_case(frames, folder, detector, template, faces, uvs, anchors, dataset, subject)


def main(root=Path("research-data")):
    data = Path(root); detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"; template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy"); anchors = reference_anchors(template, faces, uvs)
    endpoint.base_case = lambda data_, dataset, subject, detector_, template_, faces_, uvs_, anchors_: yaw_base(data_, dataset, subject, detector_, template_, faces_, uvs_, anchors_)
    real = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    lambdas = (0.01, 0.1, 1.0, 10.0, 100.0); cv = {}
    for lam in lambdas:
        errors = []
        for index, target in enumerate(real):
            train = [r for i, r in enumerate(real) if i != index]
            model = endpoint.ridge_fit(np.asarray([r["feature"] for r in train]), np.asarray([r["target_delta"] for r in train]), lam)
            pred = endpoint.corrected_ratios(model, [target])[0]
            errors.append(abs(pred / target["truth_ratio"] - 1) * 100)
        cv[str(lam)] = {"mean_mape_percent": float(np.mean(errors)), "subject_errors_percent": [float(x) for x in errors]}
    chosen = min(lambdas, key=lambda lam: cv[str(lam)]["mean_mape_percent"])
    model = endpoint.ridge_fit(np.asarray([r["feature"] for r in real]), np.asarray([r["target_delta"] for r in real]), chosen)
    pan = endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors); pred = endpoint.corrected_ratios(model, pan); truth = np.asarray([r["truth_ratio"] for r in pan])
    output = {"real_subjects": len(real), "chosen_lambda": float(chosen), "cv": cv,
              "pan_shot_mape_percent": float(np.mean(np.abs(pred / truth - 1) * 100)),
              "subjects": [{"subject": r["subject"], "prediction": float(pred[i]), "truth": float(truth[i])} for i, r in enumerate(pan)]}
    (data / "endpoint-yaw-ordered.json").write_text(json.dumps(output, indent=2) + "\n"); print(json.dumps(output, indent=2))


if __name__ == "__main__": main()
