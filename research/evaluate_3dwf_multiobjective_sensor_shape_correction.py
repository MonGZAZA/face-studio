"""Nested 3DWF ablation: select sensor correction alpha on surface plus landmark error.

This is a low-resolution Kinect-cloud study, not Faro scan validation. Outer test
identities are excluded from fitting and alpha/weight selection.
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import igl
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "research-data" / "3dwf-multiobjective-sensor-shape-correction.json"
sys.path.insert(0, str(ROOT / "research"))
from evaluate_3dwf_nested_sensor_shape_correction import (  # noqa: E402
    MESH_FILE, ARCHIVE, FACE_TOPOLOGY, ALPHAS, fold_for,
    estimate_template_residual, similarity, transform, anchors,
)
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks  # noqa: E402


def summarize(baseline: list[float], candidate: list[float], seed: int) -> dict:
    delta = np.asarray(candidate) - np.asarray(baseline)
    rng = np.random.default_rng(seed)
    boot = rng.choice(delta, (30_000, len(delta)), replace=True).mean(axis=1)
    return {
        "baselineMean": float(np.mean(baseline)),
        "candidateMean": float(np.mean(candidate)),
        "delta": float(delta.mean()),
        "ci95": [float(v) for v in np.quantile(boot, [.025, .975])],
        "improved": int((delta < 0).sum()),
        "worsened": int((delta > 0).sum()),
    }


def score_fast(vertices: np.ndarray, faces: np.ndarray, cloud: np.ndarray,
               marks: np.ndarray, sid: int) -> dict:
    """Same metrics as score(), with libigl's exact BVH point-to-triangle query."""
    sim = similarity(anchors(vertices), marks[[0, 1, 3]])
    aligned = transform(vertices, sim)
    scan_sq, _, _ = igl.point_mesh_squared_distance(
        np.asarray(cloud, dtype=np.float64), np.asarray(aligned, dtype=np.float64),
        np.asarray(faces, dtype=np.int64),
    )
    samples, _ = trimesh.sample.sample_surface(
        trimesh.Trimesh(vertices=aligned, faces=faces, process=False),
        6000, seed=20261222 + sid,
    )
    mesh_to_scan = cKDTree(cloud).query(samples, k=1)[0]
    iod = float(np.linalg.norm(marks[0] - marks[1]))
    return {
        "scanToMeshMeanPercentIod": float(np.sqrt(scan_sq).mean() / iod * 100),
        "meshToScanMeanPercentIod": float(mesh_to_scan.mean() / iod * 100),
        "symmetricMeanPercentIod": float((np.sqrt(scan_sq).mean() + mesh_to_scan.mean()) / (2 * iod) * 100),
        "noseTipErrorPercentIod": float(np.linalg.norm(aligned[1] - marks[2]) / iod * 100),
        "oppositeMouthCornerErrorPercentIod": float(np.linalg.norm(aligned[291] - marks[4]) / iod * 100),
        "meshAlarWidthToIodRatio": float(np.linalg.norm(aligned[129] - aligned[358]) /
                                           np.linalg.norm(aligned[133] - aligned[362])),
    }


def largest_topology_safe_alpha(base: np.ndarray, residual: np.ndarray,
                                proposed: float, faces: np.ndarray) -> tuple[float, dict]:
    """Largest <= proposed scale with no flips/degenerates and area ratio in [0.2, 5]."""
    base_tri = base[faces]
    base_normals = np.cross(base_tri[:, 1] - base_tri[:, 0], base_tri[:, 2] - base_tri[:, 0])
    base_area2 = np.linalg.norm(base_normals, axis=1)
    steps = max(1, int(np.ceil(proposed / 0.025)))
    for alpha in np.linspace(proposed, 0.0, steps + 1):
        candidate_tri = (base + alpha * residual)[faces]
        normals = np.cross(candidate_tri[:, 1] - candidate_tri[:, 0],
                           candidate_tri[:, 2] - candidate_tri[:, 0])
        area2 = np.linalg.norm(normals, axis=1)
        ratios = area2 / np.maximum(base_area2, 1e-12)
        flips = int(((np.einsum("ij,ij->i", base_normals, normals) < 0) & (base_area2 > 1e-10)).sum())
        degenerates = int((area2 <= 1e-10).sum())
        if flips == 0 and degenerates == 0 and ratios.min() >= .2 and ratios.max() <= 5.:
            return float(alpha), {"flips": flips, "degenerates": degenerates,
                                  "minAreaRatio": float(ratios.min()), "maxAreaRatio": float(ratios.max())}
    raise RuntimeError("Zero correction should always pass the topology gate")


def main() -> None:
    mesh = json.loads(MESH_FILE.read_text(encoding="utf-8"))
    topology = json.loads(FACE_TOPOLOGY.read_text(encoding="utf-8"))
    faces = np.asarray(topology["rows"][0]["triangles"], dtype=np.int64).reshape(-1, 3)
    records = {
        int(row["subject"]): {"vertices": np.asarray(row["positionsCm"], dtype=np.float64).reshape(-1, 3)}
        for row in mesh["rows"]
    }
    clouds, landmarks = {}, {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for sid in records:
            clouds[sid] = parse_cloud(archive, sid)
            landmarks[sid] = parse_landmarks(archive, sid)

    folds = {k: sorted(sid for sid in records if fold_for(sid) == k) for k in range(5)}
    weights = (0.0, 0.25, 0.5, 1.0, 2.0)
    test_scores = {weight: {} for weight in weights}
    gated_scores = {weight: {} for weight in weights}
    gated_alphas = {weight: [] for weight in weights}
    topology_rows = {weight: [] for weight in weights}
    selected_alphas = {weight: [] for weight in weights}
    for outer in range(5):
        test_ids = folds[outer]
        validation_ids = folds[(outer + 1) % 5]
        inner_ids = [sid for fold, ids in folds.items()
                     if fold not in (outer, (outer + 1) % 5) for sid in ids]
        inner_residual, _ = estimate_template_residual(inner_ids, records, clouds, landmarks)
        validation = {
            alpha: [score_fast(records[sid]["vertices"] + alpha * inner_residual, faces,
                          clouds[sid], landmarks[sid], sid) for sid in validation_ids]
            for alpha in ALPHAS
        }
        objectives = {
            weight: {
                alpha: float(np.mean([
                    row["symmetricMeanPercentIod"] + weight * 0.5 * (
                        row["noseTipErrorPercentIod"] + row["oppositeMouthCornerErrorPercentIod"]
                    ) for row in validation[alpha]
                ])) for alpha in ALPHAS
            } for weight in weights
        }
        outer_train_ids = [sid for fold, ids in folds.items() if fold != outer for sid in ids]
        residual, _ = estimate_template_residual(outer_train_ids, records, clouds, landmarks)
        for weight in weights:
            alpha = min(ALPHAS, key=lambda value: (objectives[weight][value], value))
            selected_alphas[weight].append(alpha)
            for sid in test_ids:
                base_vertices = records[sid]["vertices"]
                test_scores[weight][sid] = score_fast(base_vertices + alpha * residual,
                                                      faces, clouds[sid], landmarks[sid], sid)
                safe_alpha, quality = largest_topology_safe_alpha(base_vertices, residual, alpha, faces)
                gated_alphas[weight].append(safe_alpha)
                topology_rows[weight].append(quality)
                gated_scores[weight][sid] = score_fast(base_vertices + safe_alpha * residual,
                                                       faces, clouds[sid], landmarks[sid], sid)

    baseline = {sid: score_fast(records[sid]["vertices"], faces, clouds[sid], landmarks[sid], sid) for sid in records}
    metrics = (
        "symmetricMeanPercentIod", "noseTipErrorPercentIod",
        "oppositeMouthCornerErrorPercentIod", "meshToScanMeanPercentIod",
        "scanToMeshMeanPercentIod",
    )
    output = {
        "dataset": "3DWF paired RGB and low-resolution Kinect 2K point clouds",
        "n": len(records),
        "outerFolds": 5,
        "selection": "Inner-fold alpha minimizes symmetric surface error plus weight times mean held-out nose-tip and opposite-mouth-corner error.",
        "alphaGrid": list(ALPHAS),
        "weights": {},
    }
    for weight in weights:
        output["weights"][str(weight)] = {
            "selectedAlphaPerOuterFold": selected_alphas[weight],
            "topologySafeAlphaMean": float(np.mean(gated_alphas[weight])),
            "topologySafeAlphaMedian": float(np.median(gated_alphas[weight])),
            "topologyFailures": int(sum(row["flips"] or row["degenerates"] or
                                         row["minAreaRatio"] < .2 or row["maxAreaRatio"] > 5.
                                         for row in topology_rows[weight])),
            "metrics": {
                metric: summarize(
                    [baseline[sid][metric] for sid in sorted(records)],
                    [test_scores[weight][sid][metric] for sid in sorted(records)],
                    20261226 + int(weight * 100),
                ) for metric in metrics
            },
            "topologyGatedMetrics": {
                metric: summarize(
                    [baseline[sid][metric] for sid in sorted(records)],
                    [gated_scores[weight][sid][metric] for sid in sorted(records)],
                    20261240 + int(weight * 100),
                ) for metric in metrics
            },
        }
    output["perSubject"] = {
        str(sid): {
            "baseline": baseline[sid],
            "weights": {
                str(weight): {
                    "selectedObjective": test_scores[weight][sid],
                    "topologyGated": gated_scores[weight][sid],
                } for weight in weights
            },
        } for sid in sorted(records)
    }
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    output["output"] = str(OUTPUT.relative_to(ROOT))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
