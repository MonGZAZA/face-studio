"""Tune a robust five-view endpoint optimizer on Multiface and test Pan Shot."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import score_endpoint_offset_head as endpoint
from dense_ply_io import read_ply
from ratio_geometry import project
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_endpoint_set_invariant import set_invariant_base


def optimize(row, lam, f_scale=.015):
    base = row["points"]
    span = float(np.linalg.norm(base[2] - base[3]))
    camera = row["view_projections"]
    observed = row["view_detected"]
    image_scale = row["view_spans"]
    conf = np.asarray(row["view_confidence"])

    def residual(delta):
        pts = base + delta.reshape(4, 3) * span
        pred = project(camera, pts)
        image_residual = (pred - observed) / image_scale[:, None, None]
        weighted = image_residual * np.sqrt(conf)[:, None, None]
        prior = np.sqrt(lam) * delta.reshape(4, 3)
        return np.r_[weighted.ravel(), prior.ravel()]

    fit = least_squares(residual, np.zeros(12), bounds=(-.5, .5), loss="huber",
                        f_scale=f_scale, max_nfev=40)
    points = base + fit.x.reshape(4, 3) * span
    ratio = np.linalg.norm(points[0] - points[1]) / np.linalg.norm(points[2] - points[3])
    return float(ratio)


def confidence(row):
    # Cross-view median landmark residual is a pre-fit, label-free quality signal.
    values = np.asarray(row["view_features"]).reshape(5, 4, 2)
    error = np.median(np.linalg.norm(values, axis=2), axis=1)
    # Smooth inverse-error weights prevent one unstable profile view dominating.
    weights = 1.0 / (1.0 + (error / 2.0) ** 2)
    return weights / max(weights.mean(), 1e-12)


def main(root=Path("research-data")):
    data = Path(root); detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"; template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    anchors = reference_anchors(template, faces, uvs)
    endpoint.base_case = lambda *args: set_invariant_base(*args)
    train = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    pan = endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)
    all_rows = train + pan
    for row in all_rows: row["view_confidence"] = confidence(row)
    lambdas = [0.0, .01, .1, 1., 10., 100.]
    cached = {str(lam): np.asarray([optimize(row, lam) for row in all_rows]) for lam in lambdas}
    ntrain = len(train); truth = np.asarray([r["truth_ratio"] for r in train])
    # Nested selection: each outer subject is excluded from lambda selection.
    selected, outer = [], np.zeros(ntrain)
    for held in range(ntrain):
        inner = [i for i in range(ntrain) if i != held]
        scores = {lam: float(np.mean(np.abs(cached[str(lam)][inner] / truth[inner] - 1) * 100))
                  for lam in lambdas}
        chosen = min(lambdas, key=lambda lam: scores[lam])
        selected.append({"held_out": train[held]["subject"], "lambda": chosen})
        outer[held] = cached[str(chosen)][held]
    errors = np.abs(outer / truth - 1) * 100
    ridge = np.asarray(json.loads((data / "endpoint-mlp-loso.json").read_text())["ridge_predictions"])
    ridge_error = np.abs(ridge / truth - 1) * 100
    rng = np.random.default_rng(20261226); idx = rng.integers(ntrain, size=(20000, ntrain))
    d = errors - ridge_error; boot = d[idx].mean(1)
    # Freeze one lambda by all Multiface leave-one-out scores, then transfer.
    global_scores = {str(lam): float(np.mean(np.abs(cached[str(lam)][:ntrain] / truth - 1) * 100)) for lam in lambdas}
    frozen = min(lambdas, key=lambda lam: global_scores[str(lam)])
    pan_truth = np.asarray([r["truth_ratio"] for r in pan]); pan_pred = cached[str(frozen)][ntrain:]
    table = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    original = np.asarray([table[r["subject"]]["predictions"]["Original Face Studio"] for r in pan])
    raw = np.asarray([r["raw"] for r in pan])
    pan_ridge = np.asarray(json.loads((data / "endpoint-mlp-pan-shot.json").read_text())["predictions"]["Ridge endpoint (Multiface-trained)"])
    pan_errors = {"robust_geometry": np.abs(pan_pred / pan_truth - 1) * 100,
                  "ridge_endpoint": np.abs(pan_ridge / pan_truth - 1) * 100,
                  "original_face_studio": np.abs(original / pan_truth - 1) * 100,
                  "raw_uvfacefusion": np.abs(raw / pan_truth - 1) * 100}
    out = {"method": "robust five-view reprojection endpoint optimizer with residual-based view weights",
           "training_subjects": ntrain, "pan_subjects": len(pan),
           "nested_multiface_mape_percent": float(errors.mean()),
           "ridge_multiface_mape_percent": float(ridge_error.mean()),
           "multiface_delta_vs_ridge_pp": float(d.mean()),
           "multiface_delta_ci95_pp": [float(np.quantile(boot,.025)), float(np.quantile(boot,.975))],
           "selected_outer_lambdas": selected, "global_loso_scores": global_scores,
           "frozen_lambda": frozen,
           "pan_shot_mape_percent": {k: float(v.mean()) for k,v in pan_errors.items()},
           "pan_shot_median_percent": {k: float(np.median(v)) for k,v in pan_errors.items()},
           "pan_shot_p90_percent": {k: float(np.quantile(v,.9)) for k,v in pan_errors.items()},
           "pan_predictions": pan_pred.tolist(), "pan_truth": pan_truth.tolist(),
           "caveat": "Nine training and nine external subjects; view weights are heuristic and require broader validation."}
    (data / "endpoint-robust-geometry.json").write_text(json.dumps(out, indent=2)+"\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__": main()
