"""Score online five-view 3-D endpoint bundle refinement.

For each subject, the method starts from the four UVFaceFusion endpoints and
optimizes a shared 3-D displacement for all four points.  The objective is a
robust reprojection loss over the five RTMPose observations plus a zero-mean
prior on the displacement.  The prior is expressed relative to the estimated
inner-eye width, so the method has no identity-specific learned correction.

The prior strength is selected on the frozen AST-Face subject folds and then
held fixed for Pan Shot transfer.  No Pan Shot references are used to tune it.
"""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from ast_label_sensitivity import reference_definitions
from dense_ply_io import read_ply
from ratio_geometry import project
from ratio_multiview_refinement import photo_correspondences
from ratio_rtmpose import FaceLandmarks
from ratio_uv_anchors import estimate_uv_cameras
from score_dense_benchmark import measure, reference_anchors
from score_eye_width import face_bounds


def optimize_endpoints(initial, cameras, observed, prior_sigma, reprojection_sigma=2.0):
    """Optimize four points with robust five-view reprojection and a prior."""
    initial = np.asarray(initial, dtype=float)
    scale = float(np.linalg.norm(initial[2] - initial[3]))
    if not np.isfinite(scale) or scale <= 1e-8:
        raise ValueError("invalid initial inner-eye scale")

    def residual(delta):
        points = initial + delta.reshape(4, 3) * scale
        reprojection = (project(cameras, points) - observed) / reprojection_sigma
        prior = delta.reshape(4, 3) / prior_sigma
        return np.r_[reprojection.ravel(), prior.ravel()]

    fit = least_squares(
        residual,
        np.zeros(12),
        loss="soft_l1",
        f_scale=1.0,
        max_nfev=120,
        xtol=1e-5,
        ftol=1e-5,
        gtol=1e-5,
    )
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"endpoint refinement failed: {fit.message}")
    return initial + fit.x.reshape(4, 3) * scale, {
        "success": bool(fit.success),
        "cost": float(fit.cost),
        "max_relative_displacement": float(np.max(np.linalg.norm(fit.x.reshape(4, 3), axis=1))),
    }


def case(data, dataset, subject, detector, template, faces, uvs, anchors):
    root = data / dataset
    frames = [cv2.imread(str(root / "captures" / str(subject) / f"{i}.png")) for i in range(5)]
    if any(frame is None for frame in frames):
        raise ValueError("missing capture")
    folder = data / "dense-benchmark/uvfacefusion" / f"{dataset}-all" / "subjects" / str(subject)
    vertices, returned = read_ply(folder / "result.ply")
    if not np.array_equal(returned, faces):
        raise ValueError("unexpected UVFaceFusion topology")
    sizes = [frame.shape[1::-1] for frame in frames]
    ids, pixels = photo_correspondences(folder, template, uvs, frames)
    cameras, camera_diagnostics = estimate_uv_cameras(vertices[ids], pixels, sizes)
    bounds = face_bounds(folder, sizes)
    observed = np.asarray([detector.detect(frame, np.asarray(bound))
                           for frame, bound in zip(frames, bounds, strict=True)])
    raw, initial = measure(vertices, anchors)
    return {
        "dataset": dataset,
        "subject": str(subject),
        "initial": initial,
        "raw": float(raw),
        "cameras": cameras,
        "observed": observed,
        "camera_diagnostics": camera_diagnostics,
    }


def ast_rows(data, detector, template, faces, uvs, anchors):
    manifest = json.loads((data / "ast-face-five-photo-ratio-baseline.json").read_text())
    labels, _, _, _ = reference_definitions(data)
    rows = []
    for item in manifest["rows"]:
        subject = item["subject"]
        # AST-Face's five render frames are the frozen inputs used by the
        # original ratio replay; the dense model uses the corresponding mesh.
        root = data / "ratio-original-frames"
        folder = data / "dense-benchmark/uvfacefusion" / "all" / "subjects" / str(subject)
        frames = [cv2.imread(str(root / str(subject) / f"{i}.png")) for i in range(5)]
        if any(frame is None for frame in frames):
            raise ValueError(f"missing AST frame for subject {subject}")
        vertices, returned = read_ply(folder / "result.ply")
        if not np.array_equal(returned, faces):
            raise ValueError("unexpected AST UVFaceFusion topology")
        sizes = [frame.shape[1::-1] for frame in frames]
        ids, pixels = photo_correspondences(folder, template, uvs, frames)
        cameras, diagnostics = estimate_uv_cameras(vertices[ids], pixels, sizes)
        bounds = face_bounds(folder, sizes)
        observed = np.asarray([detector.detect(frame, np.asarray(bound))
                               for frame, bound in zip(frames, bounds, strict=True)])
        raw, initial = measure(vertices, anchors)
        rows.append({"dataset": "ast-face", "subject": str(subject),
                     "initial": initial, "raw": float(raw),
                     "cameras": cameras, "observed": observed,
                     "camera_diagnostics": diagnostics,
                     "truth": float(labels[subject])})
    return rows


def pan_rows(data, detector, template, faces, uvs, anchors):
    capture = data / "pan-shot-final"
    refs = {str(row["subject"]): float(row["truth_ratio"])
            for row in json.loads((capture / "contour-results.json").read_text())["rows"]}
    manifest = json.loads((capture / "input-manifest.json").read_text())
    rows = []
    for item in manifest["rows"]:
        subject = str(item["subject"])
        if subject not in refs:
            continue
        row = case(data, "pan-shot-final", subject, detector, template, faces, uvs, anchors)
        row["truth"] = refs[subject]
        rows.append(row)
    return rows


def evaluate(rows, prior_sigma):
    predictions = []
    for row in rows:
        points, diagnostics = optimize_endpoints(row["initial"], row["cameras"],
                                                 row["observed"], prior_sigma)
        ratio = float(measure(points, None)[0]) if False else float(
            np.linalg.norm(points[0] - points[1]) /
            np.linalg.norm(points[2] - points[3]))
        predictions.append((ratio, diagnostics))
    truth = np.asarray([row["truth"] for row in rows])
    pred = np.asarray([item[0] for item in predictions])
    raw = np.asarray([row["raw"] for row in rows])
    return {
        "mape_percent": float(np.mean(np.abs(pred / truth - 1) * 100)),
        "raw_mape_percent": float(np.mean(np.abs(raw / truth - 1) * 100)),
        "predictions": pred,
        "raw": raw,
        "truth": truth,
        "diagnostics": [item[1] for item in predictions],
    }


def main(root=Path("research-data")):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy")
    anchors = reference_anchors(template, faces, uvs)
    ast = ast_rows(data, detector, template, faces, uvs, anchors)
    pan = pan_rows(data, detector, template, faces, uvs, anchors)
    folds = json.loads((data / "ratio-comparison-exact/results.json").read_text())["folds"]
    by_subject = {int(row["subject"]): row for row in ast}
    prior_grid = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
    cv = {}
    for prior in prior_grid:
        errors = []
        for fold in folds:
            for subject in fold:
                row = by_subject[int(subject)]
                points, _ = optimize_endpoints(row["initial"], row["cameras"],
                                               row["observed"], prior)
                pred = np.linalg.norm(points[0] - points[1]) / np.linalg.norm(points[2] - points[3])
                errors.append(abs(pred / row["truth"] - 1) * 100)
        cv[str(prior)] = {"mape_percent": float(np.mean(errors)), "n": len(errors)}
    chosen = min(prior_grid, key=lambda value: cv[str(value)]["mape_percent"])
    ast_result = evaluate(ast, chosen)
    pan_result = evaluate(pan, chosen)
    output = {
        "method": "online joint five-view endpoint bundle refinement",
        "prior_grid": list(prior_grid),
        "chosen_prior_sigma_relative_to_inner_eye": float(chosen),
        "ast_cv": cv,
        "ast_mape_percent": ast_result["mape_percent"],
        "ast_raw_mape_percent": ast_result["raw_mape_percent"],
        "pan_shot_mape_percent": pan_result["mape_percent"],
        "pan_shot_raw_uv_mape_percent": pan_result["raw_mape_percent"],
        "pan_shot_subjects": len(pan),
        "subjects": [{"subject": row["subject"], "prediction": float(pan_result["predictions"][i]),
                      "raw": float(pan_result["raw"][i]), "truth": float(pan_result["truth"][i])}
                     for i, row in enumerate(pan)],
    }
    (data / "joint-endpoint-bundle.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
