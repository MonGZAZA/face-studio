"""Test discrete scan-to-XMP coordinate-axis transforms on HSRD silhouettes.

This is a registration diagnostic on one staged person, not a reconstruction
accuracy result. It uses the long image dimension for the XMP 35-mm focal.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh

from score_hsrd_silhouette import render


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("research-data/hsrd100-subset-v5"))
    parser.add_argument("--mesh", type=Path, default=Path("research-data/hsrd100-sample/HSR0040-Body-004_LOD2.obj"))
    parser.add_argument("--output", type=Path, default=Path("research-data/hsrd100-subset-v5/scan-axis-audit.json"))
    args = parser.parse_args()
    manifest = json.loads((args.input / "manifest.json").read_text(encoding="utf-8"))
    views = {view["tag"]: view for view in manifest["camera_views"]}
    mesh = trimesh.load(args.mesh, process=False)
    masks = []
    for member in manifest["members"]:
        name = Path(member["path"]).name
        if not name.endswith(".mask.png"):
            continue
        tag = name.rsplit("_", 1)[-1].split(".")[0]
        image = cv2.imread(str(args.input / name), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        h, w = image.shape
        target = cv2.resize((image > 127).astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST)
        masks.append((tag, w, h, target))

    rows = []
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            transform = np.zeros((3, 3), dtype=float)
            transform[np.arange(3), permutation] = signs
            per_view = []
            transformed = mesh.vertices @ transform.T
            for tag, width, height, target in masks:
                predicted = render(transformed, mesh.faces, views[tag], width, height, 1.0, 0.0, 0.0, 256, "long")
                intersection = np.logical_and(predicted, target).sum()
                union = np.logical_or(predicted, target).sum()
                per_view.append(float(intersection / union) if union else 0.0)
            rows.append({
                "axisPermutation": list(permutation), "axisSigns": list(signs),
                "determinant": int(round(np.linalg.det(transform))),
                "meanSilhouetteIou": float(np.mean(per_view)), "perViewIou": per_view,
                "cameraTranslationOptimized": False, "cameraRotationOptimized": False,
                "focalScale": 1.0,
            })
    rows.sort(key=lambda row: row["meanSilhouetteIou"], reverse=True)
    output = {
        "protocol": "48 signed axis permutations; exact XMP cameras, long-side focal, no scan-specific pose fitting",
        "subject": "HSR0040-Body-004",
        "warning": "One-person registration feasibility only; selecting an axis on this subject is not independent accuracy evidence.",
        "best": rows[:12],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows[:5], indent=2))


if __name__ == "__main__":
    main()
