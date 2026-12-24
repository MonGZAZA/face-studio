"""Triangulate dense UV correspondences with RealDenseFace camera calibration.

The UV model predicts an atlas coordinate at every input pixel. We invert those
maps at the 468 Face Studio canonical UV points and triangulate the resulting
five-view observations using the official per-camera intrinsics/extrinsics.
Only the 232 official training scans select the UV residual and reprojection
cutoffs; the 11 complete validation subjects are scored once afterward.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from benchmark_uv_surface_projection import canonical_fs, project_template
from dense_ply_io import read_ply
from score_realdenseface_dense_uv_correction import measurements, write_ply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
UV_ROOT = DATA / "dense-benchmark" / "uvfacefusion"
TRAIN_UV = UV_ROOT / "realdenseface-av256-train-all" / "subjects"
VALID_UV = UV_ROOT / "realdenseface-av256-validation-all" / "subjects"
TRAIN_REFERENCES = DATA / "realdenseface-av256-train" / "reference-ratios.json"
VALID_REFERENCES = DATA / "realdenseface-av256-validation" / "reference-ratios.json"
CAMERAS_PATH = DATA / "RealDenseFace-Ava256" / "metadata" / "cameras.json"
TARGETS_PATH = DATA / "realdenseface-shape-correction-targets.json"
UV_CORRECTION_PATH = DATA / "realdenseface-dense-uv-correction-predictions.json"
OUT_PATH = DATA / "realdenseface-calibrated-uv-triangulation-predictions.json"

ANCHOR_IDS = np.asarray([129, 358, 133, 362], dtype=np.int64)
UV_CUTOFFS = (.003, .006, .012, .020)
REPROJECTION_CUTOFFS = (None, 4., 8., 16.)


def template_uvs() -> tuple[np.ndarray, np.ndarray]:
    fs, faces_fs = canonical_fs()
    uv_vertices, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uv = np.load(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy",
                 allow_pickle=False)
    face_ids, bary, mapping_distance = project_template(fs, uv_vertices, uv_faces)
    targets = np.einsum("ij,ijk->ik", bary, uv[uv_faces[face_ids]])
    return targets, faces_fs


def inverse_map_subject(subject: int, references: dict, camera_data: dict,
                        uv_root: Path, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ref = references[str(subject)]
    observations, projections, atlas_distance = [], [], []
    folder = uv_root / str(subject)
    camera_rows = ref.get("camera_views")
    if camera_rows is None:
        camera_rows = [{"camera_id": camera_id} for camera_id in ref["camera_ids"]]
    for view, camera_row in enumerate(camera_rows):
        camera_id = str(camera_row["camera_id"])
        camera = camera_data[ref["source_subject"]][camera_id]
        uv_map = np.load(folder / "uv" / f"{view}_uv.npy", allow_pickle=False)
        mask = np.load(folder / "mask" / f"{view}.npy", allow_pickle=False)
        yy, xx = np.nonzero(mask > .8)
        distance, index = cKDTree(uv_map[yy, xx]).query(targets, k=4)
        pixels = np.stack((xx[index], yy[index]), axis=-1).astype(np.float64)
        radius = np.linalg.norm(pixels - pixels[:, :1], axis=2)
        weights = np.exp(-.5 * (distance / .006) ** 2 - .5 * (radius / 6.) ** 2)
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-20)
        observed = np.sum(pixels * weights[..., None], axis=1)

        # UVFaceFusion preprocesses with a centered square crop, then resizes
        # it to 512x512. Convert predicted pixels back to camera-image pixels.
        width, height = int(camera["width"]), int(camera["height"])
        side = min(width, height)
        origin = np.asarray([(width - side) // 2, (height - side) // 2], dtype=float)
        observed = (observed + .5) * (side / uv_map.shape[0]) + origin - .5
        K, R, t = (np.asarray(camera[k], dtype=float) for k in ("K", "R", "t"))
        P = K @ np.column_stack((R, t))
        observations.append(observed)
        projections.append(P)
        atlas_distance.append(distance[:, 0])
    return np.asarray(observations), np.asarray(projections), np.asarray(atlas_distance)


def solve_vertex(obs: np.ndarray, proj: np.ndarray, dist: np.ndarray,
                 uv_cutoff: float, reproj_cutoff: float | None) -> tuple[np.ndarray, int, float]:
    keep = np.flatnonzero(dist < uv_cutoff)
    if len(keep) < 2:
        return np.full(3, np.nan), len(keep), float("nan")
    uv_weight = np.exp(-.5 * (dist[keep] / .006) ** 2)

    def solve_selected(indices: np.ndarray) -> np.ndarray:
        rows = []
        for view in indices:
            u, v = obs[view]
            P = proj[view]
            scale = np.sqrt(max(float(np.exp(-.5 * (dist[view] / .006) ** 2)), 1e-4))
            rows.append((u * P[2] - P[0]) * scale)
            rows.append((v * P[2] - P[1]) * scale)
        _, _, vh = np.linalg.svd(np.asarray(rows, dtype=np.float64), full_matrices=False)
        h = vh[-1]
        if abs(h[3]) < 1e-10:
            return np.full(3, np.nan)
        return h[:3] / h[3]

    point = solve_selected(keep)
    if reproj_cutoff is not None and len(keep) > 2 and np.isfinite(point).all():
        residuals = []
        for view in keep:
            q = proj[view] @ np.r_[point, 1.]
            xy = q[:2] / q[2]
            residuals.append(np.linalg.norm(xy - obs[view]))
        filtered = keep[np.asarray(residuals) <= reproj_cutoff]
        if len(filtered) >= 2 and len(filtered) < len(keep):
            keep = filtered
            point = solve_selected(keep)
    if not np.isfinite(point).all():
        return point, len(keep), float("nan")
    errors = []
    for view in keep:
        q = proj[view] @ np.r_[point, 1.]
        xy = q[:2] / q[2]
        errors.append(np.linalg.norm(xy - obs[view]))
    return point, len(keep), float(np.median(errors))


def triangulate(observations: np.ndarray, projections: np.ndarray, distances: np.ndarray,
                uv_cutoff: float, reproj_cutoff: float | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = observations.shape[1]
    points = np.full((n, 3), np.nan)
    support = np.zeros(n, dtype=np.int64)
    reprojection = np.full(n, np.nan)
    for vertex in range(n):
        points[vertex], support[vertex], reprojection[vertex] = solve_vertex(
            observations[:, vertex], projections, distances[:, vertex], uv_cutoff, reproj_cutoff)
    return points, support, reprojection


def align_similarity(prediction: np.ndarray, reference: np.ndarray, ids: np.ndarray = ANCHOR_IDS) -> np.ndarray:
    a, b = prediction[ids], reference if reference.shape == (len(ids), 3) else reference[ids]
    am, bm = a.mean(axis=0), b.mean(axis=0)
    x, y = a - am, b - bm
    u, singular, vh = np.linalg.svd(x.T @ y)
    fix = np.eye(3)
    fix[-1, -1] = np.linalg.det(u @ vh)
    rotation = u @ fix @ vh
    scale = float(np.sum(singular * np.diag(fix)) / np.sum(x * x))
    return scale * (prediction - am) @ rotation + bm


def train_geometry_error(points_mm: np.ndarray, row: dict) -> float:
    anchors = np.asarray(row["referencePointsWorld"], dtype=float)
    target = np.asarray(row["targetPositionsCm"], dtype=float).reshape(468, 3) * 10.
    pred_aligned = align_similarity(points_mm, anchors)
    target_aligned = align_similarity(target, anchors)
    return float(np.mean(np.linalg.norm(pred_aligned - target_aligned, axis=1)))


def main() -> None:
    target_data = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))
    train_rows = target_data["datasets"]["train"]["rows"]
    val_rows = target_data["datasets"]["validation"]["rows"]
    train_ref = json.loads(TRAIN_REFERENCES.read_text(encoding="utf-8"))["subjects"]
    val_ref = json.loads(VALID_REFERENCES.read_text(encoding="utf-8"))["subjects"]
    camera_data = json.loads(CAMERAS_PATH.read_text(encoding="utf-8"))
    uv_targets, fs_faces = template_uvs()

    train_observations = {}
    for row in train_rows:
        subject = int(row["subject"])
        train_observations[subject] = inverse_map_subject(subject, train_ref, camera_data, TRAIN_UV, uv_targets)
    scores = []
    for uv_cutoff in UV_CUTOFFS:
        for reproj_cutoff in REPROJECTION_CUTOFFS:
            errors = []
            coverages = []
            for row in train_rows:
                subject = int(row["subject"])
                obs, proj, dist = train_observations[subject]
                points, support, _ = triangulate(obs, proj, dist, uv_cutoff, reproj_cutoff)
                valid = np.isfinite(points).all(axis=1)
                if valid.sum() < 430:
                    continue
                # Complete unobserved vertices by fitting the Face Studio mesh
                # to reliable triangulated points; no scan vertices are used.
                source = np.asarray(row["positionsCm"], dtype=float).reshape(468, 3) * 10.
                anchor = valid & (support >= 3)
                if anchor.sum() < 100:
                    continue
                completed = points.copy()
                full_prior = align_similarity(source, points[anchor], ids=np.flatnonzero(anchor))
                completed[~valid] = full_prior[~valid]
                errors.append(train_geometry_error(completed, row))
                coverages.append(float(valid.mean()))
            scores.append({"uvResidualCutoff": uv_cutoff, "reprojectionCutoffPx": reproj_cutoff,
                           "meanAlignedVertexErrorMm": float(np.mean(errors)) if errors else float("inf"),
                           "subjectsScored": len(errors), "meanTriangulatedCoverage": float(np.mean(coverages)) if coverages else 0.})
    scores.sort(key=lambda r: r["meanAlignedVertexErrorMm"])
    selected = scores[0]

    # Read the coordinate-only supervised control for paired validation output.
    correction = json.loads(UV_CORRECTION_PATH.read_text(encoding="utf-8"))
    correction_by_id = {int(r["subject"]): r for r in correction["rows"]}
    output_dir = DATA / "realdenseface-calibrated-uv-triangulation-meshes"
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for row in val_rows:
        subject = int(row["subject"])
        obs, proj, dist = inverse_map_subject(subject, val_ref, camera_data, VALID_UV, uv_targets)
        points, support, reprojection = triangulate(
            obs, proj, dist, selected["uvResidualCutoff"], selected["reprojectionCutoffPx"])
        valid = np.isfinite(points).all(axis=1)
        source = np.asarray(row["positionsCm"], dtype=float).reshape(468, 3) * 10.
        stable = valid & (support >= 3)
        if stable.sum() < 100:
            raise RuntimeError(f"Subject {subject}: insufficient stable triangulated vertices ({stable.sum()})")
        completed = points.copy()
        prior = align_similarity(source, points[stable], ids=np.flatnonzero(stable))
        completed[~valid] = prior[~valid]
        ply = output_dir / f"subject-{subject:03d}.ply"
        write_ply(ply, completed, fs_faces)
        base = correction_by_id[subject]
        outputs.append({**row,
                        "positionsCm": row["positionsCm"],
                        "coordinateCorrectedPositionsCm": base["coordinateCorrectedPositionsCm"],
                        "blendedPositionsCm": (completed / 10.).reshape(-1).tolist(),
                        "triangles": fs_faces.tolist(), "meshPly": str(ply.relative_to(DATA)),
                        "triangulationDiagnostics": {
                            "triangulatedVertices": int(valid.sum()),
                            "fallbackVertices": int((~valid).sum()),
                            "meanSupportedViews": float(support.mean()),
                            "medianReprojectionPx": float(np.nanmedian(reprojection)),
                            "p90ReprojectionPx": float(np.nanquantile(reprojection, .9))},
                        "meshMeasurements": {
                            "raw": measurements(np.asarray(row["positionsCm"])),
                            "calibratedUvTriangulation": measurements(completed / 10.),
                            "registeredTargetMappedToFaceStudioTopology": measurements(row["targetPositionsCm"])}})
    result = {
        "dataset": "RealDenseFace-Ava256 held-out validation",
        "trainingSubjects": len(train_rows), "validationSubjects": len(val_rows),
        "method": "Direct multi-view triangulation of Pixel3DMM/UVFaceFusion dense UV correspondences using official RealDenseFace camera intrinsics and extrinsics; unsupported vertices are completed from Face Studio geometry aligned to stable triangulated points.",
        "selectionProtocol": "UV residual and reprojection outlier cutoffs selected by mean four-anchor-aligned corresponding-vertex error on the 232 official training scans. All 11 complete validation scans are excluded from selection.",
        "selected": selected, "trainingCandidateScores": scores,
        "rows": outputs,
    }
    OUT_PATH.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT_PATH), "trainingSubjects": len(train_rows),
                      "validationSubjects": len(val_rows), "selected": selected,
                      "candidateScores": scores}, indent=2))


if __name__ == "__main__":
    main()
