"""Check HSRD scan/camera registration against released silhouette masks.

This is a registration diagnostic only. It fits a per-view focal multiplier and
principal-point translation to the exported scan, then reports silhouette IoU.
It does not produce facial-ratio ground truth.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh

from triangulate_hsrd_landmarks import project_matrix


def render(vertices: np.ndarray, faces: np.ndarray, view: dict, width: int, height: int, f_scale: float, dx: float, dy: float, size: int, focal_axis: str) -> np.ndarray:
    focal_pixels = {
        "width": width, "height": height,
        "short": min(width, height), "long": max(width, height),
    }[focal_axis]
    P = project_matrix(view, width, height, focal_pixels * f_scale)
    # Translation is normalized in the image frame; modify principal point.
    P = P.copy()
    P[0, 2] += dx * width
    P[1, 2] += dy * height
    q = (P @ np.column_stack([vertices, np.ones(len(vertices))]).T).T
    uv = q[:, :2] / np.maximum(q[:, 2:3], 1e-9)
    scale_x, scale_y = size / width, size / height
    uv[:, 0] *= scale_x
    uv[:, 1] *= scale_y
    polygons = []
    for face in faces:
        points = uv[face]
        if np.all(q[face, 2] > 0):
            polygons.append(np.rint(points).astype(np.int32))
    canvas = np.zeros((size, size), dtype=np.uint8)
    if polygons:
        cv2.fillPoly(canvas, polygons, 1)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("research-data/hsrd100-subset-v5"))
    parser.add_argument("--mesh", type=Path, default=Path("research-data/hsrd100-sample/HSR0040-Body-004_LOD2.obj"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--focal-axis", choices=("width", "height", "short", "long"), default="short",
                        help="dimension used to convert the XMP 35-mm-equivalent focal length")
    args = parser.parse_args()
    mesh = trimesh.load(args.mesh, process=False)
    manifest = json.loads((args.input / "manifest.json").read_text(encoding="utf-8"))
    views = {view["tag"]: view for view in manifest["camera_views"]}
    rows = []
    for member in manifest["members"]:
        name = Path(member["path"]).name
        if not name.endswith(".mask.png"):
            continue
        tag = name.rsplit("_", 1)[-1].split(".")[0]
        # The corresponding JPEG may be portrait or landscape.
        image = cv2.imread(str(args.input / name), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        h, w = image.shape
        target = (image > 127).astype(np.uint8)
        size = 256
        target = cv2.resize(target, (size, size), interpolation=cv2.INTER_NEAREST)
        best = None
        rng = np.random.default_rng(20261222)
        candidates = [(1.0, 0.0, 0.0)] + [
            (float(rng.uniform(0.4, 1.6)), float(rng.uniform(-0.2, 0.2)), float(rng.uniform(-0.2, 0.2)))
            for _ in range(120)
        ]
        for f_scale, dx, dy in candidates:
            predicted = render(mesh.vertices, mesh.faces, views[tag], w, h, f_scale, dx, dy, size, args.focal_axis)
            inter = np.logical_and(predicted, target).sum()
            union = np.logical_or(predicted, target).sum()
            score = float(inter / union) if union else 0.0
            if best is None or score > best["iou"]:
                best = {"iou": score, "focal_scale": f_scale, "dx": dx, "dy": dy}
        rows.append({"tag": tag, "width": w, "height": h, "focal_axis": args.focal_axis, "best": best})
    output = {"protocol": "scan silhouette versus released HSRD masks; registration diagnostic", "focal_axis": args.focal_axis, "rows": rows}
    text = json.dumps(output, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
