"""Audit triangle deformation caused by the frozen normal-guided mesh run."""
from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np

from dense_ply_io import read_ply


DATA_ROOT = Path("research-data/skullptor-normal-estimator/normal-guided-mesh-meshes")


def geometry(vertices: np.ndarray, faces: np.ndarray):
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    twice_area = np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(twice_area[:, None], 1e-15)
    return twice_area / 2, normals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--mesh-root", type=Path, default=None,
                        help="Override the default mesh root for a specific refinement run")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--subjects-from", type=Path, default=None,
                        help="Limit the audit to subject IDs listed in an experiment JSON report")
    args = parser.parse_args()
    root = args.mesh_root or DATA_ROOT / args.split
    out_path = args.output or Path("research-data/skullptor-normal-estimator") / f"normal-guided-mesh-quality-{args.split}.json"
    subjects = None
    if args.subjects_from:
        report = json.loads(args.subjects_from.read_text(encoding="utf-8"))
        subjects = {int(row["subject"]) for row in report["rows"]}
    rows = []
    subject_dirs = (p for p in root.iterdir() if p.is_dir() and (subjects is None or int(p.name) in subjects))
    for subject_dir in sorted(subject_dirs, key=lambda p: int(p.name)):
        baseline, base_faces = read_ply(subject_dir / "face-studio.ply")
        candidate, candidate_faces = read_ply(subject_dir / "normal-guided.ply")
        if not np.array_equal(base_faces, candidate_faces):
            raise ValueError(f"Topology changed for {subject_dir.name}")
        base_area, base_normal = geometry(baseline, base_faces)
        candidate_area, candidate_normal = geometry(candidate, candidate_faces)
        ratio = candidate_area / np.maximum(base_area, 1e-15)
        cosine = np.einsum("ij,ij->i", base_normal, candidate_normal)
        rows.append({
            "subject": int(subject_dir.name),
            "triangles": int(len(base_faces)),
            "degenerate_candidate_triangles": int((candidate_area < 1e-10).sum()),
            "orientation_flipped_triangles": int((cosine < 0).sum()),
            "area_ratio_quantiles_p01_p05_p50_p95_p99": np.quantile(ratio, [.01, .05, .5, .95, .99]).tolist(),
            "area_ratio_below_0_1": int((ratio < .1).sum()),
            "area_ratio_above_10": int((ratio > 10).sum()),
            "normal_cosine_quantiles_p01_p05_p50": np.quantile(cosine, [.01, .05, .5]).tolist(),
        })
    output = {
        "method": "face-normal and triangle-area comparison against the aligned FaceStudio starting mesh",
        "subjects": len(rows),
        "topology_invariant": True,
        "self_intersection_tested": False,
        "summary": {
            "triangles_total": int(sum(r["triangles"] for r in rows)),
            "degenerate_triangles_total": int(sum(r["degenerate_candidate_triangles"] for r in rows)),
            "orientation_flips_total": int(sum(r["orientation_flipped_triangles"] for r in rows)),
            "triangles_area_ratio_below_0_1_total": int(sum(r["area_ratio_below_0_1"] for r in rows)),
            "triangles_area_ratio_above_10_total": int(sum(r["area_ratio_above_10"] for r in rows)),
        },
        "per_subject": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out_path), "summary": output["summary"]}, indent=2))


if __name__ == "__main__":
    main()
