"""Calibrated multi-view landmark-consensus diagnostic for an HSRD subset.

This is deliberately not a scan-ground-truth scorer. It triangulates the four
Face Studio ratio endpoints from the detector observations and reports
reprojection residuals. The result is useful for validating HSRD camera
metadata before attempting scan-defined endpoint annotation.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np


def project_matrix(view: dict, width: int, height: int, focal_width: int | None = None, transpose: bool = False) -> np.ndarray:
    focal35 = float(view["focal_length_35mm"])
    # XMP uses a 35-mm-equivalent focal length; square pixels give f_px =
    # focal35 / 36 mm * image width. Principal point is normalized about image
    # center in the RealityCapture XMP convention.
    f = focal35 / 36.0 * (focal_width or width)
    pp = view["principal_point"]
    cx, cy = width * (0.5 + pp[0]), height * (0.5 + pp[1])
    # The selected subset is portrait or landscape but the calibrated pixel
    # pitch is the same; use the image width for both focal axes.
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=float)
    R = np.asarray(view["rotation"], dtype=float).reshape(3, 3)
    if transpose:
        R = R.T
    C = np.asarray(view["position"], dtype=float)
    return K @ np.column_stack([R, -R @ C])


def triangulate(Ps: list[np.ndarray], points: list[tuple[float, float]]) -> np.ndarray:
    rows = []
    for P, (u, v) in zip(Ps, points, strict=True):
        rows.extend([u * P[2] - P[0], v * P[2] - P[1]])
    _, _, vh = np.linalg.svd(np.asarray(rows))
    x = vh[-1]
    return x[:3] / x[3]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("research-data/hsrd100-subset-v4"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--transpose-rotation", action="store_true")
    parser.add_argument("--use-short-side-focal", action="store_true")
    parser.add_argument("--silhouette", type=Path, help="optional per-view nuisance calibration from score_hsrd_silhouette.py")
    args = parser.parse_args()
    manifest = json.loads((args.input / "manifest.json").read_text(encoding="utf-8"))
    detector = json.loads((args.input / "detector.json").read_text(encoding="utf-8"))
    rows = {Path(row["file"]).name: row for row in detector["rows"] if row["detected"]}
    views = {view["tag"]: view for view in manifest["camera_views"]}
    silhouette = {}
    if args.silhouette:
        silhouette = {row["tag"]: row["best"] for row in json.loads(args.silhouette.read_text(encoding="utf-8"))["rows"]}
    camera_rows = []
    for member in manifest["members"]:
        name = Path(member["path"]).name
        if not name.endswith(".jpg") or name not in rows:
            continue
        tag = re.search(r"_([A-Z]+\d+)\.jpg$", name).group(1)
        camera_rows.append((tag, rows[name], views[tag]))
    output = {"protocol": "MediaPipe endpoint triangulation; not scan ground truth", "views": [tag for tag, _, _ in camera_rows], "endpoints": {}}
    for endpoint in ("129", "358", "133", "362"):
        ps, uv, tags = [], [], []
        for tag, row, view in camera_rows:
            if endpoint not in row["endpoint_norm"]:
                continue
            width, height = row["width"], row["height"]
            x, y = row["endpoint_norm"][endpoint]
            focal_width = min(row["width"], row["height"]) if args.use_short_side_focal else None
            nuisance = silhouette.get(tag, {})
            focal_width = focal_width * float(nuisance.get("focal_scale", 1.0)) if focal_width else None
            P = project_matrix(view, width, row["height"], focal_width, args.transpose_rotation)
            P[0, 2] += float(nuisance.get("dx", 0.0)) * width
            P[1, 2] += float(nuisance.get("dy", 0.0)) * height
            ps.append(P)
            uv.append((x * width, y * height))
            tags.append(tag)
        point = triangulate(ps, uv)
        residuals = []
        for P, observed in zip(ps, uv, strict=True):
            q = P @ np.r_[point, 1.0]
            predicted = q[:2] / q[2]
            residuals.append(float(np.linalg.norm(predicted - observed)))
        output["endpoints"][endpoint] = {
            "point": point.tolist(),
            "views": tags,
            "reprojection_px": residuals,
            "mean_reprojection_px": float(np.mean(residuals)),
        }
    output["ratio"] = float(
        np.linalg.norm(np.asarray(output["endpoints"]["129"]["point"]) - np.asarray(output["endpoints"]["358"]["point"]))
        / np.linalg.norm(np.asarray(output["endpoints"]["133"]["point"]) - np.asarray(output["endpoints"]["362"]["point"]))
    )
    text = json.dumps(output, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
