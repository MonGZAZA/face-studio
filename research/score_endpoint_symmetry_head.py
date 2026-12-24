"""Evaluate a low-dimensional, yaw-symmetric endpoint correction head.

The existing endpoint head regresses 12 endpoint coordinates from all 40 raw
2-D residual values (five views x four endpoints x two coordinates).  With only
nine real training subjects, that is easy to overfit.  This variant keeps the
same target and same leave-one-subject-out protocol, but replaces the raw
residual vector with physically interpretable terms:

* per-endpoint residual mean;
* residual slope with signed camera yaw;
* frontal residual;
* outer-view symmetric and antisymmetric differences; and
* residual spread.

No Pan Shot labels are used for fitting or hyperparameter selection.
"""

import json
from pathlib import Path

import cv2
import numpy as np

import score_endpoint_offset_head as endpoint
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_endpoint_yaw_ordered import yaw_base


def compact_feature(row):
    """Return a fixed, low-dimensional feature vector from a yaw-ordered row."""
    raw = float(row["raw"])
    residual = np.asarray(row["feature"][1:], dtype=float).reshape(5, 4, 2)
    yaw = np.asarray(row["yaws"], dtype=float)
    order = np.argsort(yaw)
    yaw = yaw[order]
    residual = residual[order]
    # Work in degrees for a stable, interpretable slope.  The view nearest zero
    # is explicitly included because it is the least self-occluded observation.
    yaw_scale = max(float(np.max(np.abs(yaw))), 1e-6)
    centered_yaw = yaw / yaw_scale
    frontal = residual[np.argmin(np.abs(yaw))]
    mean = residual.mean(axis=0)
    slope = np.einsum("v,vpd->pd", centered_yaw, residual) / np.sum(centered_yaw ** 2)
    spread = residual.std(axis=0)
    # Ordered views are [-60,-35,0,+35,+60] approximately.  Use the two outer
    # pairs and preserve both even and odd components.
    outer_even = (residual[0] + residual[-1]) / 2
    outer_odd = (residual[-1] - residual[0]) / 2
    inner_even = (residual[1] + residual[-2]) / 2
    inner_odd = (residual[-2] - residual[1]) / 2
    return np.r_[np.log(max(raw, 1e-8)), mean.ravel(), slope.ravel(), frontal.ravel(),
                 spread.ravel(), outer_even.ravel(), outer_odd.ravel(),
                 inner_even.ravel(), inner_odd.ravel()]


def ridge_fit(x, y, lam):
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    z = (x - mean) / scale
    design = np.c_[np.ones(len(z)), z]
    penalty = np.diag([0.0] + [lam] * z.shape[1])
    beta = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return mean, scale, beta


def ridge_predict(model, x):
    mean, scale, beta = model
    return np.c_[np.ones(len(x)), (x - mean) / scale] @ beta


def corrected_ratios(model, rows):
    offsets = ridge_predict(model, np.asarray([compact_feature(row) for row in rows]))
    values = []
    for row, offset in zip(rows, offsets, strict=True):
        scale = np.linalg.norm(row["points"][2] - row["points"][3])
        points = row["points"] + offset.reshape(4, 3) * scale
        values.append(np.linalg.norm(points[0] - points[1]) /
                      np.linalg.norm(points[2] - points[3]))
    return np.asarray(values)


def main(root=Path("research-data")):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy")
    anchors = reference_anchors(template, faces, uvs)
    # Reuse the exact yaw ordering and training/transfer cohorts of the prior
    # endpoint experiment.
    endpoint.base_case = lambda data_, dataset, subject, detector_, template_, faces_, uvs_, anchors_: yaw_base(
        data_, dataset, subject, detector_, template_, faces_, uvs_, anchors_)
    real = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    pan = endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)
    x_all = np.asarray([compact_feature(row) for row in real])
    y_all = np.asarray([row["target_delta"] for row in real])
    lambdas = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
    cv = {}
    for lam in lambdas:
        errors = []
        for index, target in enumerate(real):
            train = [row for i, row in enumerate(real) if i != index]
            model = ridge_fit(np.asarray([compact_feature(row) for row in train]),
                              np.asarray([row["target_delta"] for row in train]), lam)
            prediction = corrected_ratios(model, [target])[0]
            errors.append(float(abs(prediction / target["truth_ratio"] - 1) * 100))
        cv[str(lam)] = {"mean_mape_percent": float(np.mean(errors)),
                        "subject_errors_percent": errors}
    chosen = min(lambdas, key=lambda lam: cv[str(lam)]["mean_mape_percent"])
    model = ridge_fit(x_all, y_all, chosen)
    pred = corrected_ratios(model, pan)
    truth = np.asarray([row["truth_ratio"] for row in pan])
    # The frozen comparison values come from the exact same Pan Shot rows.
    ratio_rows = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    original = np.asarray([ratio_rows[row["subject"]]["predictions"]["Original Face Studio"] for row in pan])
    output = {
        "method": "yaw-symmetric low-dimensional endpoint head",
        "real_subjects": len(real),
        "feature_dimension": int(x_all.shape[1]),
        "chosen_lambda": float(chosen),
        "cv": cv,
        "pan_subjects": len(pan),
        "original_face_studio_mape_percent": float(np.mean(np.abs(original / truth - 1) * 100)),
        "symmetry_head_mape_percent": float(np.mean(np.abs(pred / truth - 1) * 100)),
        "symmetry_head_minus_original_pp": float(np.mean(np.abs(pred / truth - 1) * 100) -
                                                   np.mean(np.abs(original / truth - 1) * 100)),
        "subjects": [{"subject": row["subject"], "prediction": float(pred[i]),
                      "truth": float(truth[i])} for i, row in enumerate(pan)],
    }
    (data / "endpoint-symmetry-head.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
