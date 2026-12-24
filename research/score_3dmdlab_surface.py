"""Four-anchor normalized surface diagnostic on the iBUG 3dMDLab scans.

This is not the official 3dMDLab surface evaluator: the available predicted
meshes are FLAME topology, while the scanner references are LSFM registered.
We align by the same four anatomical ratio anchors and compare sampled surface
vertices inside a 2-intercanthal-distance region around the nose. The result
is a shape diagnostic, not a leaderboard-equivalent score.
"""
from __future__ import annotations

import json
from pathlib import Path
import pickle

import numpy as np
from scipy.spatial import cKDTree

from dense_ply_io import read_ply
from score_dense_benchmark import measure, reference_anchors
from score_dense_surface_ast import read_obj


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
COHORT = DATA / "3dmdlab-real"
MODELS = ("uvfacefusion", "vggtface", "uvfacefusion_template_prior", "uvfacefusion_prior_shrunk")
TRAINED_SHRINK_ALPHA = 0.74


def similarity_from_anchors(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    a_mean, b_mean = source.mean(axis=0), target.mean(axis=0)
    a, b = source - a_mean, target - b_mean
    u, _, vh = np.linalg.svd(a.T @ b)
    hand = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vh))])
    rotation = u @ hand @ vh
    scale = float(np.sum((a @ rotation) * b) / np.sum(a * a))
    return (source - a_mean) @ rotation * scale + b_mean


def transform_mesh(vertices: np.ndarray, source_anchors: np.ndarray, target_anchors: np.ndarray) -> np.ndarray:
    a_mean, b_mean = source_anchors.mean(axis=0), target_anchors.mean(axis=0)
    a, b = source_anchors - a_mean, target_anchors - b_mean
    u, _, vh = np.linalg.svd(a.T @ b)
    hand = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vh))])
    rotation = u @ hand @ vh
    scale = float(np.sum((a @ rotation) * b) / np.sum(a * a))
    return (vertices - a_mean) @ rotation * scale + b_mean


def surface_error(predicted: np.ndarray, reference: np.ndarray, nose: np.ndarray, iwd: float) -> dict:
    radius = 2.0 * iwd
    pred = predicted[np.linalg.norm(predicted - nose, axis=1) <= radius]
    ref = reference[np.linalg.norm(reference - nose, axis=1) <= radius]
    if len(pred) < 100 or len(ref) < 100:
        raise ValueError(f"Sparse face region after masking: prediction={len(pred)}, reference={len(ref)}")
    p_to_r = cKDTree(ref).query(pred, k=1)[0] / iwd
    r_to_p = cKDTree(pred).query(ref, k=1)[0] / iwd
    distances = np.r_[p_to_r, r_to_p] * 100.0
    return {"normalized_chamfer_mean_percent_iwd": float(distances.mean()),
            "normalized_chamfer_median_percent_iwd": float(np.median(distances)),
            "normalized_chamfer_p90_percent_iwd": float(np.quantile(distances, .9)),
            "prediction_points": len(pred), "reference_points": len(ref),
            "mask_radius_in_iwd": 2.0}


def main() -> None:
    manifest = json.loads((COHORT / "input-manifest.json").read_text(encoding="utf-8"))
    with (ROOT / "research" / "external" / "itwmm" / "evaluation" / "lsfm_lms_indexes.pkl").open("rb") as stream:
        lsfm_indices = np.asarray(pickle.load(stream), dtype=np.int64)
    assets = DATA / "UVFaceFusion" / "assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    uv_anchors = reference_anchors(template, faces, uvs)
    anchor_ids = (31, 35, 39, 42)
    rows = []
    for subject_row in manifest["rows"]:
        subject = int(subject_row["subject"])
        for scan_ref in subject_row["reference_scans"]:
            scan = read_obj(COHORT / scan_ref["scan"])
            scan_anchors = scan[lsfm_indices[np.asarray(anchor_ids)]]
            eye_span = float(np.linalg.norm(scan_anchors[2] - scan_anchors[3]))
            nose = scan_anchors[:2].mean(axis=0)
            record = {"subject": subject, "capture_key": scan_ref["capture_key"], "intercanthal_distance": eye_span}
            uv_vertices = None
            for model in MODELS[:2]:
                run = DATA / "dense-benchmark" / model / "3dmdlab-real-all" / "subjects" / str(subject) / "result.ply"
                vertices, _ = read_ply(run)
                if model == "uvfacefusion":
                    uv_vertices = vertices
                if model == "uvfacefusion":
                    anchors = uv_anchors
                else:
                    from score_dense_benchmark import vgg_reference
                    _, _, anchors = vgg_reference(DATA, uv_anchors)
                _, source_anchors = measure(vertices, anchors)
                aligned = transform_mesh(vertices, source_anchors, scan_anchors)
                record[model] = surface_error(aligned, scan, nose, eye_span)
            _, prior_anchors = measure(template, uv_anchors)
            prior = transform_mesh(template, prior_anchors, scan_anchors)
            record["uvfacefusion_template_prior"] = surface_error(prior, scan, nose, eye_span)
            if uv_vertices is None or uv_vertices.shape != template.shape:
                raise ValueError(f"Missing UVFaceFusion template-topology mesh for subject {subject}")
            shrunk_vertices = template + TRAINED_SHRINK_ALPHA * (uv_vertices - template)
            _, shrunk_anchors = measure(shrunk_vertices, uv_anchors)
            shrunk = transform_mesh(shrunk_vertices, shrunk_anchors, scan_anchors)
            record["uvfacefusion_prior_shrunk"] = surface_error(shrunk, scan, nose, eye_span)
            rows.append(record)
    summary = {}
    for model in MODELS:
        subject_values = []
        for subject in sorted({row["subject"] for row in rows}):
            subject_values.append(float(np.mean([row[model]["normalized_chamfer_mean_percent_iwd"]
                                                 for row in rows if row["subject"] == subject])))
        values = np.asarray(subject_values, dtype=np.float64)
        rng = np.random.default_rng(2730)
        bootstrap = rng.choice(values, size=(20000, len(values)), replace=True).mean(axis=1)
        summary[model] = {"independent_subjects": len(values), "mean_subject_error_percent_iwd": float(values.mean()),
                          "median_subject_error_percent_iwd": float(np.median(values)),
                          "subject_bootstrap_ci95": [float(v) for v in np.quantile(bootstrap, [.025, .975])]}
    output = {
        "dataset": "iBUG 3dMDLab real",
        "protocol": "Align each FLAME output to its LSFM scan by the four scan-defined ratio anchors; compare symmetric nearest sampled vertices inside 2 inner-canthal distances of the nose; normalize by inner-canthal distance.",
        "is_official_benchmark_metric": False,
        "trained_shrink_alpha": TRAINED_SHRINK_ALPHA,
        "trained_shrink_alpha_source": "Selected using only the RealDenseFace-Ava256 official 243-subject training split on the scan-defined nasal/inner-canthal ratio.",
        "subjects": sorted({row["subject"] for row in rows}), "scan_references": len(rows),
        "summary": summary, "rows": rows,
        "limitations": ["Four independent subjects only.",
                        "Nearest vertex distance is an approximation to point-to-triangle surface distance.",
                        "Four-anchor alignment is not the official 49-landmark dense Procrustes alignment.",
                        "This controlled camera cohort does not establish phone-photo generalization."],
    }
    path = DATA / "dense-benchmark" / "3dmdlab-surface-diagnostic.json"
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "output": str(path)}, indent=2))


if __name__ == "__main__":
    main()
