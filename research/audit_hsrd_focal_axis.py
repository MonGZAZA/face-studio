"""Compare HSRD XMP focal scaling under portrait/landscape image rotation.

This measures only internal 2D reprojection consistency. It does not score a
scan or validate the mesh-derived ratio as ground truth.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from triangulate_hsrd_landmarks import project_matrix, triangulate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("research-data/hsrd100-subset-v4"))
    parser.add_argument("--output", type=Path, default=Path("research-data/hsrd100-subset-v4/focal-axis-audit.json"))
    args = parser.parse_args()
    manifest = json.loads((args.input / "manifest.json").read_text(encoding="utf-8"))
    detector = json.loads((args.input / "detector.json").read_text(encoding="utf-8"))
    detected = {Path(row["file"]).name: row for row in detector["rows"] if row["detected"]}
    cameras = {view["tag"]: view for view in manifest["camera_views"]}
    observations = []
    for member in manifest["members"]:
        name = Path(member["path"]).name
        if not name.endswith(".jpg") or name not in detected:
            continue
        tag = re.search(r"_([A-Z]+\d+)\.jpg$", name).group(1)
        row, view = detected[name], cameras[tag]
        width, height = int(row["width"]), int(row["height"])
        observations.append((tag, row, view, width, height))

    variants = {}
    for axis in ("width", "height", "short", "long"):
        for transpose in (False, True):
            per_endpoint = {}
            depths = []
            for endpoint in ("129", "358", "133", "362"):
                projections, image_points, tags = [], [], []
                for tag, row, view, width, height in observations:
                    if endpoint not in row["endpoint_norm"]:
                        continue
                    focal_width = {
                        "width": width, "height": height,
                        "short": min(width, height), "long": max(width, height),
                    }[axis]
                    projection = project_matrix(view, width, height, focal_width, transpose)
                    point = row["endpoint_norm"][endpoint]
                    projections.append(projection)
                    image_points.append((point[0] * width, point[1] * height))
                    tags.append(tag)
                estimate = triangulate(projections, image_points)
                residuals, endpoint_depths = [], []
                for projection, observed in zip(projections, image_points, strict=True):
                    q = projection @ np.r_[estimate, 1.0]
                    endpoint_depths.append(float(q[2]))
                    predicted = q[:2] / q[2]
                    residuals.append(float(np.linalg.norm(predicted - observed)))
                depths.extend(endpoint_depths)
                per_endpoint[endpoint] = {
                    "triangulated_point": estimate.tolist(),
                    "mean_reprojection_px": float(np.mean(residuals)),
                    "median_reprojection_px": float(np.median(residuals)),
                    "positive_depth_views": int(sum(depth > 0 for depth in endpoint_depths)),
                    "view_count": len(tags),
                }
            key = f"{axis}_{'transpose' if transpose else 'as_stored'}"
            ratio = float(
                np.linalg.norm(np.asarray(per_endpoint["129"]["triangulated_point"]) - np.asarray(per_endpoint["358"]["triangulated_point"]))
                / np.linalg.norm(np.asarray(per_endpoint["133"]["triangulated_point"]) - np.asarray(per_endpoint["362"]["triangulated_point"]))
            )
            variants[key] = {
                "mean_endpoint_reprojection_px": float(np.mean([v["mean_reprojection_px"] for v in per_endpoint.values()])),
                "nose_width_over_inner_eye_ratio": ratio,
                "all_positive_depth": all(depth > 0 for depth in depths),
                "endpoints": per_endpoint,
            }
    output = {
        "protocol": "2D detector observations triangulated under XMP camera variants; not scan accuracy",
        "input_images": [item[0] for item in observations],
        "warning": "Lowest reprojection error is not sufficient evidence that XMP camera orientation is correct.",
        "variants": variants,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value["mean_endpoint_reprojection_px"] for key, value in variants.items()}, indent=2))


if __name__ == "__main__":
    main()
