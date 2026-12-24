"""Evaluate the nasal contour fit on the fresh Multiface v2 holdout subjects.

The five reconstruction views and the three reference views are disjoint. The
reference ratio is triangulated from the held-out camera marks, while the
UVFaceFusion mesh is registered only from the five reconstruction views.
"""
import csv
import json
import argparse
from pathlib import Path

import cv2
import numpy as np

from dense_ply_io import read_ply
from ratio_geometry import dlt
from ratio_multiview_refinement import photo_correspondences, refine_nose, register_to_cameras
from score_dense_benchmark import measure, reference_anchors


def ratio(points):
    nose = np.linalg.norm(points[0] - points[1])
    eyes = np.linalg.norm(points[2] - points[3])
    return float(nose / eyes), float(nose), float(eyes)


def triangulate(mark_rows, marks):
    points = []
    for landmark in range(4):
        observations = []
        for row, mark in zip(mark_rows, marks, strict=True):
            visible = mark.get("visible", [True] * 4)
            if visible[landmark] is False:
                continue
            k = np.asarray(row["intrinsics"], dtype=float)
            e = np.asarray(row["extrinsics"], dtype=float)
            observations.append((k @ e, np.asarray(mark["pixels"][landmark], dtype=float)))
        if len(observations) < 2:
            raise ValueError(f"landmark {landmark} has fewer than two reference views")
        points.append(dlt(np.stack([p for p, _ in observations]),
                          np.stack([x for _, x in observations])))
    return np.asarray(points)


def calibration(data):
    with (data / "ratio-comparison-exact/predictions.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    ast = {int(r["subject"]): float(r["reference_ratio"]) for r in rows}
    dense = json.loads((data / "dense-benchmark/all/results.json").read_text())["uvfacefusion"]
    predictions = dict(zip(dense["subjects"], dense["predictions"], strict=True))
    return float(np.exp(np.median([np.log(ast[s] / predictions[s]) for s in ast])))


def main(root=Path("research-data"), dataset_name="multiface-fresh-v2", directional=False):
    data = Path(root)
    dataset = data / dataset_name
    manifest = json.loads((dataset / "input-manifest.json").read_text())
    marks_by_identity = json.loads((dataset / "reference-marks.json").read_text())
    template, faces = read_ply(data / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    uvs = np.load(data / "UVFaceFusion/assets/canonical_mesh_flame_uvs.npy", allow_pickle=False)
    anchors = reference_anchors(template, faces, uvs)
    scalar = calibration(data)
    results = []
    for item in manifest["rows"]:
        subject = item["subject"]
        identity = item["identity"]
        frames = [cv2.imread(str(dataset / "captures" / str(subject) / f"{i}.png")) for i in range(5)]
        if any(frame is None for frame in frames):
            raise ValueError(f"missing input frame for subject {subject}")
        input_rows = item["photos"]
        intrinsics = np.stack([np.asarray(r["intrinsics"], dtype=float) for r in input_rows])
        extrinsics = np.stack([np.asarray(r["extrinsics"], dtype=float) for r in input_rows])
        projections = intrinsics @ extrinsics
        folder = data / "dense-benchmark/uvfacefusion" / f"{dataset_name}-all/subjects" / str(subject)
        vertices, returned_faces = read_ply(folder / "result.ply")
        if not np.array_equal(returned_faces, faces):
            raise ValueError(f"unexpected UVFaceFusion topology for subject {subject}")
        ids, pixels = photo_correspondences(folder, template, uvs, frames)
        mesh, registration = register_to_cameras(vertices, projections, ids, pixels)
        _, initial = measure(mesh, anchors)
        refined_nose, contour = refine_nose(mesh, faces, initial[:2], extrinsics, intrinsics, frames,
                                            directional=directional,
                                            step_schedule=(1., .25) if directional else (2., .5))

        reference_rows = item["annotation_photos"]
        marks = []
        for row in reference_rows:
            mark = marks_by_identity[identity][row["camera"]]
            marks.append(mark)
            expected = mark.get("photo_sha256")
            if expected and expected != row["sha256"]:
                raise ValueError(f"reference mark image mismatch for {identity}/{row['camera']}")
        reference = triangulate(reference_rows, marks)
        truth_ratio, truth_nose, truth_eyes = ratio(reference)
        raw_ratio, raw_nose, raw_eyes = ratio(initial)
        contour_points = np.vstack((refined_nose, initial[2:]))
        contour_ratio, contour_nose, contour_eyes = ratio(contour_points)
        results.append({
            "subject": subject, "identity": identity,
            "reference": {"ratio": truth_ratio, "nasal_width_mm": truth_nose, "inner_eye_distance_mm": truth_eyes},
            "uvfacefusion": {"ratio": raw_ratio, "nasal_width_mm": raw_nose, "inner_eye_distance_mm": raw_eyes,
                             "absolute_relative_error_percent": abs(raw_ratio / truth_ratio - 1) * 100,
                             "registration": registration},
            "contour": {"ratio": contour_ratio, "nasal_width_mm": contour_nose, "inner_eye_distance_mm": contour_eyes,
                        "absolute_relative_error_percent": abs(contour_ratio / truth_ratio - 1) * 100,
                        "delta_ratio_error_points": (abs(contour_ratio / truth_ratio - 1) - abs(raw_ratio / truth_ratio - 1)) * 100,
                        "diagnostics": contour},
            "calibration": scalar,
            "calibrated_ratio_error_percent": {
                "uvfacefusion": abs(raw_ratio * scalar / truth_ratio - 1) * 100,
                "contour": abs(contour_ratio * scalar / truth_ratio - 1) * 100,
            },
        })
    output = {"dataset": manifest["dataset"], "calibration": scalar, "results": results}
    out = dataset / ("contour-holdout-results-directional.json" if directional
                     else "contour-holdout-results-canny.json")
    out.write_text(json.dumps(output, indent=2) + "\n")
    for row in results:
        print(row["subject"], "truth", f"{row['reference']['ratio']:.4f}",
              "UV", f"{row['uvfacefusion']['absolute_relative_error_percent']:.2f}%",
              "contour", f"{row['contour']['absolute_relative_error_percent']:.2f}%",
              "calibrated", f"{row['calibrated_ratio_error_percent']['uvfacefusion']:.2f}% -> {row['calibrated_ratio_error_percent']['contour']:.2f}%")
    raw_uv = np.mean([r["uvfacefusion"]["absolute_relative_error_percent"] for r in results])
    raw_ct = np.mean([r["contour"]["absolute_relative_error_percent"] for r in results])
    cal_uv = np.mean([r["calibrated_ratio_error_percent"]["uvfacefusion"] for r in results])
    cal_ct = np.mean([r["calibrated_ratio_error_percent"]["contour"] for r in results])
    print(f"MAPE raw {raw_uv:.3f}% -> {raw_ct:.3f}% | calibrated {cal_uv:.3f}% -> {cal_ct:.3f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("research-data"))
    parser.add_argument("--dataset", default="multiface-fresh-v2")
    parser.add_argument("--directional", action="store_true")
    args = parser.parse_args()
    main(args.data, args.dataset, args.directional)
