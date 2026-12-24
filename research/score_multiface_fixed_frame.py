"""Score UVFaceFusion against Multiface tracked meshes without ICP.

Official Multiface camera matrices place the predicted mesh in the tracked
mesh frame through saved dense UV correspondences. No post-hoc rigid or scale
alignment is then allowed. This is a stricter diagnostic than the existing
ICP-normalized surface pilot, while still depending on correspondence quality
and the tracked-mesh coordinate convention.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import cv2
import numpy as np

from dense_ply_io import read_ply
from ratio_multiview_refinement import photo_correspondences, register_to_cameras
from score_dense_surface_ast import chamfer, read_obj, sample

ROOT = Path(__file__).resolve().parents[1]


def subdivide(vertices, faces, uvs):
    edge_blocks = faces[:, [1, 2]], faces[:, [2, 0]], faces[:, [0, 1]]
    edges, inverse = np.unique(np.sort(np.concatenate(edge_blocks), axis=1), axis=0, return_inverse=True)
    a, b, c = inverse.reshape(3, len(faces)) + len(vertices)
    split = np.concatenate((np.column_stack((faces[:, 0], c, b)),
                            np.column_stack((faces[:, 1], a, c)),
                            np.column_stack((faces[:, 2], b, a)),
                            np.column_stack((a, b, c))))
    return (np.concatenate((vertices, vertices[edges].mean(axis=1))), split,
            np.concatenate((uvs, uvs[edges].mean(axis=1))))


def load_template(data, model):
    if model == "uvfacefusion":
        template, faces = read_ply(data / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
        return template, faces, np.load(data / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy")
    assets = data / "vggtface" / "assets"
    template, faces = read_ply(assets / "flame_template.ply")
    uvs = np.load(assets / "flame_template_uvs.npy", allow_pickle=False)
    template, faces, uvs = subdivide(template, faces, uvs)
    with (assets / "boundary_indices.pkl").open("rb") as handle:
        removed = pickle.load(handle)["mouth_indices_refine"]
    retain = np.ones(len(template), dtype=bool)
    retain[removed] = False
    keep_faces = retain[faces].all(axis=1)
    remap = np.cumsum(retain) - 1
    return template[retain], remap[faces[keep_faces]], uvs[retain]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="multiface-holdout")
    parser.add_argument("--model", default="uvfacefusion", choices=("uvfacefusion", "vggtface"))
    parser.add_argument("--points", type=int, default=12000)
    args = parser.parse_args()
    data = ROOT / "research-data"
    dataset = data / args.dataset
    manifest = json.loads((dataset / "input-manifest.json").read_text())
    template, faces, uvs = load_template(data, args.model)
    rows, missing, failures = [], [], []
    for entry in manifest["rows"]:
        subject = str(entry["subject"])
        result = data / "dense-benchmark" / args.model / f"{args.dataset}-all" / "subjects" / subject / "result.ply"
        reference = dataset / "reference-surfaces" / f"{subject}.obj"
        if not result.exists() or not reference.exists():
            missing.append(subject)
            continue
        frames = [cv2.imread(str(dataset / "captures" / subject / f"{index}.png")) for index in range(5)]
        if any(frame is None for frame in frames):
            missing.append(subject)
            continue
        vertices, returned_faces = read_ply(result)
        if not np.array_equal(returned_faces, faces):
            raise ValueError(f"{subject}: unexpected {args.model} topology")
        ids, pixels = photo_correspondences(result.parent, template, uvs, frames)
        projections = np.asarray([
            np.asarray(photo["intrinsics"], dtype=np.float64) @ np.asarray(photo["extrinsics"], dtype=np.float64)
            for photo in entry["photos"]
        ])
        try:
            aligned, registration = register_to_cameras(vertices, projections, ids, pixels)
        except ValueError as error:
            failures.append({"subject": subject, "error": str(error)})
            continue
        target = sample(read_obj(reference), args.points, 7000 + int(subject))
        source = sample(aligned, args.points, 8000 + int(subject))
        rows.append({"subject": subject, **chamfer(source, target, unit_to_mm=1.0), **registration})

    if not rows:
        summary = {
            "dataset": args.dataset,
            "model": args.model,
            "protocol": "official Multiface camera registration from dense UV correspondences; no ICP or post-hoc scale normalization; symmetric sampled Chamfer",
            "status": "incomplete",
            "subjects": 0,
            "missing": missing,
            "registration_failures": failures,
            "note": "No subject had enough valid non-target dense correspondences for fixed-frame registration.",
            "rows": [],
        }
        output = data / "dense-benchmark" / f"{args.dataset}-uvfacefusion-fixed-frame-surface.json"
        output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return
    summary = {
        "dataset": args.dataset,
        "model": args.model,
        "protocol": "official Multiface camera registration from dense UV correspondences; no ICP or post-hoc scale normalization; symmetric sampled Chamfer",
        "subjects": len(rows),
        "missing": missing,
        "registration_failures": failures,
        "mean_chamfer_l1_mm": float(np.mean([row["chamfer_l1_mm"] for row in rows])),
        "median_chamfer_l1_mm": float(np.median([row["chamfer_l1_mm"] for row in rows])),
        "p90_chamfer_l1_mm": float(np.quantile([row["chamfer_l1_mm"] for row in rows], 0.9)),
        "mean_chamfer_l2_mm": float(np.mean([row["chamfer_l2_mm"] for row in rows])),
        "rows": rows,
    }
    output = data / "dense-benchmark" / f"{args.dataset}-{args.model}-fixed-frame-surface.json"
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("dataset", "subjects", "missing", "mean_chamfer_l1_mm", "median_chamfer_l1_mm", "p90_chamfer_l1_mm", "mean_chamfer_l2_mm")}, indent=2))


if __name__ == "__main__":
    main()
