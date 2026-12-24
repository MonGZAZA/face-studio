"""Use SPIGA 2D semantics to refine UVFaceFusion 3D endpoints on the same five views."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from dense_ply_io import read_ply
from ratio_geometry import project
from ratio_multiview_refinement import photo_correspondences, register_to_cameras
from score_dense_benchmark import measure, reference_anchors
from score_spiga_ratio import reference


def ratio(points):
    nose = np.linalg.norm(points[0] - points[1])
    eye = np.linalg.norm(points[2] - points[3])
    return float(nose / eye), float(nose), float(eye)


def frozen_calibration(data):
    with (data / "ratio-comparison-exact/predictions.csv").open(newline="") as f:
        ast = {int(r["subject"]): float(r["reference_ratio"]) for r in csv.DictReader(f)}
    dense = json.loads((data / "dense-benchmark/all/results.json").read_text())["uvfacefusion"]
    predictions = dict(zip(dense["subjects"], dense["predictions"], strict=True))
    return float(np.exp(np.median([np.log(ast[s] / predictions[s]) for s in ast])))


def fit_endpoint(initial, projections, observations, regularizer_mm):
    valid = np.isfinite(observations).all(axis=1)
    projections = projections[valid]
    observations = observations[valid]
    if len(observations) < 2:
        return initial.copy(), {"success": False, "reason": "too_few_views"}

    def residual(delta):
        predicted = project(projections, (initial + delta)[None])[:, 0]
        reprojection = ((predicted - observations) / 5.0).ravel()
        prior = delta / regularizer_mm
        return np.r_[reprojection, prior]

    fit = least_squares(residual, np.zeros(3), bounds=(-8, 8), loss="soft_l1", f_scale=1.0,
                        max_nfev=120, xtol=1e-7, ftol=1e-7, gtol=1e-7)
    return initial + fit.x, {"success": bool(fit.success), "delta_mm": fit.x.tolist(),
                             "reprojection_cost": float(np.mean(residual(fit.x) ** 2)),
                             "n_views": int(len(observations))}


def fit_pair_axis(initial_pair, projections, observation_pair, regularizer_mm):
    axis = initial_pair[1] - initial_pair[0]
    axis /= max(np.linalg.norm(axis), 1e-8)
    valid = np.isfinite(observation_pair).all(axis=2).all(axis=1)
    projections = projections[valid]
    observations = observation_pair[valid]
    if len(observations) < 2:
        return initial_pair.copy(), {"success": False, "reason": "too_few_views"}

    def residual(delta):
        points = initial_pair + np.asarray([-delta[0], delta[1]])[:, None] * axis
        predicted = project(projections, points)
        reprojection = ((predicted - observations) / 5.0).ravel()
        prior = delta / regularizer_mm
        return np.r_[reprojection, prior]

    fit = least_squares(residual, np.zeros(2), bounds=(-5, 5), loss="soft_l1", f_scale=1.0,
                        max_nfev=120, xtol=1e-7, ftol=1e-7, gtol=1e-7)
    points = initial_pair + np.asarray([-fit.x[0], fit.x[1]])[:, None] * axis
    return points, {"success": bool(fit.success), "delta_mm": fit.x.tolist(),
                    "reprojection_cost": float(np.mean(residual(fit.x) ** 2)),
                    "n_views": int(len(observations))}


def main(root=Path("research-data"), dataset_name="multiface-fresh-v2", regularizer_mm=2.0):
    data = Path(root)
    dataset = data / dataset_name
    manifest = json.loads((dataset / "input-manifest.json").read_text())
    marks_by_identity = json.loads((dataset / "reference-marks.json").read_text())
    spiga = json.loads((dataset / "spiga-landmarks.json").read_text())
    spiga_rows = {r["subject"]: r for r in spiga["rows"]}
    template, faces = read_ply(data / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    uvs = np.load(data / "UVFaceFusion/assets/canonical_mesh_flame_uvs.npy", allow_pickle=False)
    anchors = reference_anchors(template, faces, uvs)
    scalar = frozen_calibration(data)
    results = []
    for item in manifest["rows"]:
        subject, identity = item["subject"], item["identity"]
        frames = [cv2.imread(str(dataset / "captures" / str(subject) / f"{i}.png")) for i in range(5)]
        intrinsics = np.stack([np.asarray(r["intrinsics"], float) for r in item["photos"]])
        extrinsics = np.stack([np.asarray(r["extrinsics"], float) for r in item["photos"]])
        projections = intrinsics @ extrinsics
        folder = data / "dense-benchmark/uvfacefusion" / f"{dataset_name}-all/subjects" / str(subject)
        vertices, returned_faces = read_ply(folder / "result.ply")
        if not np.array_equal(returned_faces, faces):
            raise ValueError(f"unexpected UVFaceFusion topology for {subject}")
        ids, pixels = photo_correspondences(folder, template, uvs, frames)
        mesh, registration = register_to_cameras(vertices, projections, ids, pixels)
        _, initial = measure(mesh, anchors)
        predicted = np.asarray(spiga_rows[subject]["landmarks_98"], float)[:, [55, 59, 64, 68], :]
        refined = initial.copy()
        diagnostics = []
        for endpoint in range(4):
            refined[endpoint], info = fit_endpoint(initial[endpoint], projections,
                                                   predicted[:, endpoint], regularizer_mm)
            diagnostics.append(info)
        axis_refined = initial.copy()
        axis_diagnostics = []
        for left, right in ((0, 1), (2, 3)):
            points, info = fit_pair_axis(initial[[left, right]], projections,
                                         predicted[:, [left, right]], regularizer_mm)
            axis_refined[[left, right]] = points
            axis_diagnostics.append(info)
        marks = [marks_by_identity[identity][r["camera"]] for r in item["annotation_photos"]]
        truth = ratio(reference(item["annotation_photos"], marks))
        base = ratio(initial)
        candidate = ratio(refined)
        axis_candidate = ratio(axis_refined)
        results.append({"subject": subject, "identity": identity,
                        "reference": {"ratio": truth[0], "nasal_width_mm": truth[1], "inner_eye_distance_mm": truth[2]},
                        "uvfacefusion": {"ratio": base[0], "nasal_width_mm": base[1], "inner_eye_distance_mm": base[2],
                                         "calibrated_error_percent": abs(base[0] * scalar / truth[0] - 1) * 100,
                                         "registration": registration},
                        "spiga_surface": {"ratio": candidate[0], "nasal_width_mm": candidate[1], "inner_eye_distance_mm": candidate[2],
                                          "calibrated_error_percent": abs(candidate[0] * scalar / truth[0] - 1) * 100,
                                          "diagnostics": diagnostics},
                        "spiga_axis": {"ratio": axis_candidate[0], "nasal_width_mm": axis_candidate[1],
                                       "inner_eye_distance_mm": axis_candidate[2],
                                       "calibrated_error_percent": abs(axis_candidate[0] * scalar / truth[0] - 1) * 100,
                                       "diagnostics": axis_diagnostics}})
        print(subject, "UV", f"{results[-1]['uvfacefusion']['calibrated_error_percent']:.3f}%", "SPIGA surface",
              f"{results[-1]['spiga_surface']['calibrated_error_percent']:.3f}%",
              "axis", f"{results[-1]['spiga_axis']['calibrated_error_percent']:.3f}%",
              "deltas", [np.round(x["delta_mm"], 2).tolist() for x in axis_diagnostics])
    output = {"dataset": dataset_name, "mapping": {"nose": [55, 59], "inner_eye": [64, 68]},
              "regularizer_mm": regularizer_mm, "calibration": scalar, "results": results}
    out = dataset / "spiga-surface-refinement-results.json"
    out.write_text(json.dumps(output, indent=2) + "\n")
    print("MAPE UV -> SPIGA surface -> axis", np.mean([r["uvfacefusion"]["calibrated_error_percent"] for r in results]),
          "->", np.mean([r["spiga_surface"]["calibrated_error_percent"] for r in results]),
          "->", np.mean([r["spiga_axis"]["calibrated_error_percent"] for r in results]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("research-data"))
    parser.add_argument("--dataset", default="multiface-fresh-v2")
    parser.add_argument("--regularizer-mm", type=float, default=2.0)
    args = parser.parse_args()
    main(args.data, args.dataset, args.regularizer_mm)
