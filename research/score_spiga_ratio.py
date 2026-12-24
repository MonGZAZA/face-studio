"""Score SPIGA's 98-point landmarks triangulated from the five input views."""
import argparse
import json
from pathlib import Path

import numpy as np

from ratio_geometry import dlt


def triangulate(rows, pixels):
    result = []
    reprojection = []
    for landmark in range(4):
        projection = np.stack([np.asarray(r["intrinsics"], float) @ np.asarray(r["extrinsics"], float) for r in rows])
        point = dlt(projection, pixels[:, landmark])
        projected = (projection @ np.r_[point, 1.0])
        projected = projected[:, :2] / projected[:, 2, None]
        reprojection.append(np.linalg.norm(projected - pixels[:, landmark], axis=1).tolist())
        result.append(point)
    return np.asarray(result), reprojection


def ratio(points):
    nose = np.linalg.norm(points[0] - points[1])
    eye = np.linalg.norm(points[2] - points[3])
    return float(nose / eye), float(nose), float(eye)


def reference(rows, marks):
    points = []
    for landmark in range(4):
        observations = []
        for row, mark in zip(rows, marks, strict=True):
            if mark.get("visible", [True] * 4)[landmark] is False:
                continue
            observations.append((np.asarray(row["intrinsics"], float) @ np.asarray(row["extrinsics"], float),
                                 np.asarray(mark["pixels"][landmark], float)))
        points.append(dlt(np.stack([x[0] for x in observations]), np.stack([x[1] for x in observations])))
    return np.asarray(points)


def main(root=Path("research-data"), dataset_name="multiface-fresh-v2"):
    data = Path(root)
    dataset = data / dataset_name
    manifest = json.loads((dataset / "input-manifest.json").read_text())
    marks_by_identity = json.loads((dataset / "reference-marks.json").read_text())
    spiga = json.loads((dataset / "spiga-landmarks.json").read_text())
    spiga_rows = {r["subject"]: r for r in spiga["rows"]}
    # WFLW order: 55 and 59 are the lateral nose-bottom points. In each
    # eight-point eye loop, 64 and 68 are the two medial canthi.
    output = {"dataset": dataset_name, "mapping": {"nose": [55, 59], "inner_eye": [64, 68]}, "results": []}
    for item in manifest["rows"]:
        subject, identity = item["subject"], item["identity"]
        predicted = np.asarray(spiga_rows[subject]["landmarks_98"], float)
        pixels = predicted[:, [55, 59, 64, 68], :]
        input_points, reprojection = triangulate(item["photos"], pixels)
        marks = [marks_by_identity[identity][r["camera"]] for r in item["annotation_photos"]]
        reference_points = reference(item["annotation_photos"], marks)
        truth_ratio, truth_nose, truth_eye = ratio(reference_points)
        estimate_ratio, estimate_nose, estimate_eye = ratio(input_points)
        output["results"].append({"subject": subject, "identity": identity,
            "reference": {"ratio": truth_ratio, "nasal_width_mm": truth_nose, "inner_eye_distance_mm": truth_eye},
            "spiga": {"ratio": estimate_ratio, "nasal_width_mm": estimate_nose, "inner_eye_distance_mm": estimate_eye,
                      "absolute_relative_error_percent": abs(estimate_ratio / truth_ratio - 1) * 100,
                      "reprojection_px": reprojection}})
        print(subject, "truth", f"{truth_ratio:.4f}", "SPIGA", f"{estimate_ratio:.4f}",
              "error", f"{abs(estimate_ratio / truth_ratio - 1) * 100:.2f}%",
              "median reprojection", f"{np.median(reprojection):.2f}px")
    out = dataset / "spiga-ratio-results.json"
    out.write_text(json.dumps(output, indent=2) + "\n")
    values = [r["spiga"]["absolute_relative_error_percent"] for r in output["results"]]
    print("MAPE", f"{np.mean(values):.3f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("research-data"))
    parser.add_argument("--dataset", default="multiface-fresh-v2")
    args = parser.parse_args()
    main(args.data, args.dataset)
