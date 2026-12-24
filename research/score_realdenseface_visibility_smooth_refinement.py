"""Fit a regularized Face Studio mesh to calibrated dense multi-view UV evidence."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from score_realdenseface_calibrated_uv_triangulation import (
    DATA, TRAIN_REFERENCES, VALID_REFERENCES, CAMERAS_PATH, TRAIN_UV, VALID_UV,
    TARGETS_PATH, inverse_map_subject, triangulate, template_uvs, align_similarity,
)
from score_realdenseface_dense_uv_correction import measurements, write_ply

OUT_PATH = DATA / "realdenseface-visibility-smooth-refinement-predictions.json"
UV_CUTOFF = .006
PRIOR_GRID = (.1, 1., 10., 100.)
SMOOTH_GRID = (0., .1, 1.)


def graph_laplacian(faces: np.ndarray, vertices: int = 468) -> sparse.csr_matrix:
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    i, j = edges[:, 0], edges[:, 1]
    adjacency = sparse.coo_matrix((np.ones(2 * len(edges)),
                                   (np.r_[i, j], np.r_[j, i])), shape=(vertices, vertices)).tocsr()
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    return (sparse.diags(degree) - adjacency).tocsr()


def prepare_subject(row: dict, refs: dict, cameras: dict, uv_root: Path,
                    uv_targets: np.ndarray) -> dict:
    subject = int(row["subject"])
    observations, projections, distances = inverse_map_subject(subject, refs, cameras, uv_root, uv_targets)
    triangulated, support, _ = triangulate(observations, projections, distances, UV_CUTOFF, 16.)
    valid = np.isfinite(triangulated).all(axis=1)
    stable = valid & (support >= 3)
    if stable.sum() < 100:
        raise RuntimeError(f"Subject {subject} has insufficient stable triangulated points")
    raw_mm = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3) * 10.
    prior = align_similarity(raw_mm, triangulated[stable], ids=np.flatnonzero(stable))
    return {"row": row, "observations": observations, "projections": projections,
            "distances": distances, "prior": prior, "stable": stable,
            "support": support, "triangulated": triangulated}


def fit_mesh(item: dict, laplacian: sparse.csr_matrix,
             prior_strength: float, smooth_strength: float,
             region_weight: float = 0., region_mask: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    mesh = item["prior"].copy()
    observations, projections, distances = item["observations"], item["projections"], item["distances"]
    active = np.argwhere(distances < UV_CUTOFF)
    if len(active) < 400:
        raise RuntimeError(f"Subject {item['row']['subject']}: too few active dense observations")
    vertex_ids, view_ids = active[:, 1], active[:, 0]
    eye3 = sparse.eye(3, format="csr")
    regularizer = prior_strength * sparse.eye(468 * 3, format="csr")
    if smooth_strength:
        regularizer += smooth_strength * sparse.kron(laplacian, eye3, format="csr")

    residual_before = []
    for iteration in range(3):
        homogeneous = np.column_stack((mesh, np.ones(len(mesh))))
        view_ids, vertex_ids = active[:, 0], active[:, 1]
        P = projections[view_ids]
        q = np.einsum("mij,mj->mi", P, homogeneous[vertex_ids])
        z = np.maximum(q[:, 2], 1e-6)
        prediction = q[:, :2] / z[:, None]
        residual = observations[view_ids, vertex_ids] - prediction
        grad_u = (P[:, 0, :3] * z[:, None] - q[:, 0, None] * P[:, 2, :3]) / (z[:, None] ** 2)
        grad_v = (P[:, 1, :3] * z[:, None] - q[:, 1, None] * P[:, 2, :3]) / (z[:, None] ** 2)
        columns = vertex_ids[:, None] * 3 + np.arange(3)[None, :]
        rows_u = np.repeat(2 * np.arange(len(active)), 3)
        rows_v = rows_u + 1
        jacobian = sparse.coo_matrix((np.r_[grad_u.ravel(), grad_v.ravel()],
                                      (np.r_[rows_u, rows_v], np.r_[columns.ravel(), columns.ravel()])),
                                     shape=(len(active) * 2, len(mesh) * 3)).tocsr()
        norm = np.linalg.norm(residual, axis=1)
        confidence = np.exp(-.5 * (distances[view_ids, vertex_ids] / UV_CUTOFF) ** 2)
        if region_mask is not None and region_weight > 0:
            confidence *= 1. + region_weight * region_mask[vertex_ids]
        robust = np.minimum(1., 12. / np.maximum(norm, 1e-8))
        sqrt_weight = np.sqrt(confidence * robust)
        J = jacobian.tocsr()
        weights = np.repeat(sqrt_weight, 2)
        Jw = J.multiply(weights[:, None])
        rw = residual.reshape(-1) * weights
        hessian = (Jw.T @ Jw + regularizer).tocsc()
        rhs = Jw.T @ rw - regularizer @ (mesh - item["prior"]).reshape(-1)
        delta = spsolve(hessian, rhs).reshape(468, 3)
        delta_norm = np.linalg.norm(delta, axis=1)
        delta *= np.minimum(1., 5. / np.maximum(delta_norm, 1e-8))[:, None]
        mesh += delta
        residual_before.append(float(np.median(norm)))
    diagnostics = {"activeViewVertexObservations": int(len(active)),
                   "triangulatedVertices": int(np.isfinite(item["triangulated"]).all(axis=1).sum()),
                   "medianReprojectionBeforePx": residual_before[0],
                   "medianReprojectionAfterPx": residual_before[-1],
                   "meanDisplacementFromPriorMm": float(np.linalg.norm(mesh - item["prior"], axis=1).mean())}
    return mesh, diagnostics


def aligned_vertex_error(prediction: np.ndarray, row: dict) -> float:
    anchors = np.asarray(row["referencePointsWorld"], dtype=np.float64)
    target = np.asarray(row["targetPositionsCm"], dtype=np.float64).reshape(468, 3) * 10.
    pred_aligned = align_similarity(prediction, anchors)
    target_aligned = align_similarity(target, anchors)
    return float(np.linalg.norm(pred_aligned - target_aligned, axis=1).mean())


def main() -> None:
    target_data = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))
    train_rows = target_data["datasets"]["train"]["rows"]
    val_rows = target_data["datasets"]["validation"]["rows"]
    train_refs = json.loads(TRAIN_REFERENCES.read_text(encoding="utf-8"))["subjects"]
    val_refs = json.loads(VALID_REFERENCES.read_text(encoding="utf-8"))["subjects"]
    cameras = json.loads(CAMERAS_PATH.read_text(encoding="utf-8"))
    uv_targets, faces = template_uvs()
    laplacian = graph_laplacian(faces)
    train = [prepare_subject(r, train_refs, cameras, TRAIN_UV, uv_targets) for r in train_rows]
    val = [prepare_subject(r, val_refs, cameras, VALID_UV, uv_targets) for r in val_rows]

    scores = []
    for prior_strength in PRIOR_GRID:
        for smooth_strength in SMOOTH_GRID:
            errors, medians = [], []
            for item in train:
                try:
                    mesh, diag = fit_mesh(item, laplacian, prior_strength, smooth_strength)
                    errors.append(aligned_vertex_error(mesh, item["row"]))
                    medians.append(diag["medianReprojectionAfterPx"])
                except RuntimeError:
                    continue
            scores.append({"priorStrength": prior_strength, "smoothStrength": smooth_strength,
                           "subjectsScored": len(errors), "meanAlignedVertexErrorMm": float(np.mean(errors)),
                           "meanMedianReprojectionAfterPx": float(np.mean(medians))})
    scores.sort(key=lambda r: r["meanAlignedVertexErrorMm"])
    selected = scores[0]
    output_dir = DATA / "realdenseface-visibility-smooth-refinement-meshes"
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = []
    for item in val:
        row = item["row"]
        mesh, diag = fit_mesh(item, laplacian, selected["priorStrength"], selected["smoothStrength"])
        ply = output_dir / f"subject-{int(row['subject']):03d}.ply"
        write_ply(ply, mesh / 10., faces)
        predictions.append({**row, "positionsCm": row["positionsCm"],
                            "blendedPositionsCm": (mesh / 10.).reshape(-1).tolist(),
                            "triangles": faces.tolist(), "meshPly": str(ply.relative_to(DATA)),
                            "meshMeasurements": {
                                "raw": measurements(row["positionsCm"]),
                                "visibilitySmoothRefinement": measurements(mesh / 10.),
                                "registeredTargetMappedToFaceStudioTopology": measurements(row["targetPositionsCm"])},
                            "refinementDiagnostics": diag})
    result = {"dataset": "RealDenseFace-Ava256 held-out validation",
              "trainingSubjects": len(train_rows), "trainingSubjectsScored": scores[0]["subjectsScored"],
              "validationSubjects": len(val_rows),
              "method": "Gauss-Newton mesh fitting to per-view dense UV correspondences with official cameras, robust reprojection weights, a displacement-to-Face-Studio prior, and mesh-edge smoothness.",
              "selectionProtocol": "UV residual threshold .006 is frozen from the prior train-only triangulation ablation. Prior and Laplacian strengths are selected on all 232 official train scans using fixed-anchor corresponding-vertex error. The 11 official validation scans are excluded from selection.",
              "selected": selected, "candidateScores": scores, "rows": predictions}
    out = DATA / "realdenseface-visibility-smooth-refinement-predictions.json"
    out.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "selected": selected, "candidateScores": scores,
                      "validationSubjects": len(predictions)}, indent=2))


if __name__ == "__main__":
    main()
