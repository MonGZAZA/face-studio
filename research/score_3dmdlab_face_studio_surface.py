"""Surface-sampled 3dMDLab scan comparison for Face Studio, UVFaceFusion and VGGTFace.

All three methods use the same two source photos per subject. Every predicted
mesh is aligned by the same four scan-defined alar/inner-canthal anchors, then
compared as a sampled surface in a nose-centered region. This is exploratory,
not the official ITWMM metric, and has four independent subjects.
"""
from __future__ import annotations

import json
import itertools
import pickle
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from scipy.spatial import cKDTree
from scipy.stats import t as student_t

from dense_ply_io import read_ply
from score_dense_benchmark import measure, reference_anchors, vgg_reference
from score_3dmdlab_surface import transform_mesh
from score_3dmdlab_surface import read_obj


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
COHORT = DATA / "3dmdlab-real"
FACES_STUDIO = DATA / "3dmdlab-face-studio-meshes.json"
COMPONENT_TRANSFER = DATA / "dense-benchmark" / "3dmdlab-realdenseface-component-ratio-transfer.json"
AST_SHAPE_TRANSFER = DATA / "3dmdlab-face-studio-ast-shape-transfer.json"
MIXED_SHAPE_TRANSFER = DATA / "3dmdlab-mixed-shape-correction.json"
OBLIQUE_SHAPE_TRANSFER = DATA / "3dmdlab-oblique-shape-correction.json"
NASAL_PATCH_TRANSFER = DATA / "3dmdlab-face-studio-nasal-patch-transfer.json"
ANCHOR_CORRECTED_TRANSFER = DATA / "3dmdlab-anchor-corrected-transfer.json"
DENSE_SHAPE_CORRECTION_TRANSFER = DATA / "3dmdlab-dense-shape-correction-transfer.json"
TWO_VIEW_DENSE_SHAPE_TRANSFER = DATA / "3dmdlab-two-view-dense-shape-correction-transfer.json"
TWO_VIEW_VERTEX_SHRINKAGE_TRANSFER = DATA / "3dmdlab-two-view-vertex-shrinkage-transfer.json"
TWO_VIEW_UVBASE_RATIO_HYBRID = DATA / "two-view-uvbase-component-ratio-hybrid.json"
UV_ONLY_RATIO_WARP = DATA / "3dmdlab-uv-only-surface-ratio-warp.json"
NATIVE_UV_RATIO_WARP = DATA / "3dmdlab-native-uvfacefusion-ratio-warp.json"
REALDENSEFACE_MULTIOBJECTIVE_TRANSFER = DATA / "3dmdlab-realdenseface-multiobjective-transfer.json"
TWO_VIEW_ANATOMY_BALANCED = DATA / "3dmdlab-two-view-anatomical-balanced-transfer.json"
TWO_VIEW_NASAL_REPROJECTION = DATA / "3dmdlab-two-view-nasal-reprojection-transfer.json"
TWO_VIEW_RANK_SWEEP = DATA / "realdenseface-two-view-dense-cue-rank-sweep.json"
TWO_VIEW_LOCAL_NASAL_PATCH = DATA / "two-view-uvfacefusion-local-nasal-patch-3dmdlab-results.json"
TWO_VIEW_LOCAL_NASAL_PATCH_DENSE = DATA / "two-view-uvfacefusion-local-nasal-patch-dense-transfer.json"
AST_MESH_RATIO_RESULTS = DATA / "five-view-mesh-benchmark.json"
EXISTING_SURFACE_RESULTS = DATA / "dense-benchmark" / "3dmdlab-face-studio-surface-comparison.json"
SAMPLE_COUNT = 30_000
ANCHOR_IDS = (31, 35, 39, 42)
MP_ANCHORS = (129, 358, 133, 362)


def uniform_surface(vertices: np.ndarray, faces: np.ndarray, seed: int) -> np.ndarray:
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if len(mesh.faces) == 0 or not np.isfinite(mesh.vertices).all():
        raise ValueError("Invalid predicted mesh surface")
    points, _ = trimesh.sample.sample_surface(mesh, SAMPLE_COUNT, seed=seed)
    return points


def surface_error(prediction: np.ndarray, reference: np.ndarray, nose: np.ndarray, iwd: float) -> dict:
    radius = 2.0 * iwd
    pred = prediction[np.linalg.norm(prediction - nose, axis=1) <= radius]
    ref = reference[np.linalg.norm(reference - nose, axis=1) <= radius]
    if len(pred) < 100 or len(ref) < 100:
        raise ValueError(f"Sparse masked surface: pred={len(pred)}, reference={len(ref)}")
    distances = np.r_[cKDTree(ref).query(pred)[0], cKDTree(pred).query(ref)[0]] / iwd * 100
    return {"symmetricChamferMeanPercentIwd": float(distances.mean()),
            "symmetricChamferMedianPercentIwd": float(np.median(distances)),
            "symmetricChamferP90PercentIwd": float(np.quantile(distances, .9)),
            "predictionSurfaceSamples": int(len(pred)), "referenceSurfaceSamples": int(len(ref))}


def face_region_surface_error(prediction: np.ndarray, reference: np.ndarray,
                              scan_landmarks: np.ndarray, iwd: float) -> dict:
    """Compare central facial skin, excluding ears/back-of-head via one scan-defined 2D mask.

    The mask is the convex hull of the 68-point jaw and brow landmarks plus a
    fixed forehead extension of 1.25 IWD. The same scan-defined hull clips both
    the prediction and reference after global alignment.
    """
    eye = scan_landmarks[np.asarray((36, 39, 42, 45))]
    center = eye.mean(axis=0)
    _, _, vh = np.linalg.svd(eye - center, full_matrices=False)
    normal = vh[-1]
    horizontal = scan_landmarks[42] - scan_landmarks[39]
    horizontal -= np.dot(horizontal, normal) * normal
    horizontal /= max(np.linalg.norm(horizontal), 1e-12)
    vertical = np.cross(normal, horizontal)
    chin = scan_landmarks[8] - center
    if np.dot(vertical, chin) < 0:
        vertical = -vertical
    axes = np.vstack((horizontal, vertical))
    face_marks = scan_landmarks[np.asarray((*range(17), *range(17, 27)))]
    brow = scan_landmarks[np.asarray(tuple(range(17, 27)))]
    brow_2d = (brow - center) @ axes.T
    forehead_y = float(brow_2d[:, 1].max() + 1.25 * iwd)
    forehead = np.asarray([
        [brow_2d[:, 0].min(), forehead_y],
        [float(np.median(brow_2d[:, 0])), forehead_y],
        [brow_2d[:, 0].max(), forehead_y],
    ])
    hull = ConvexHull(np.vstack(((face_marks - center) @ axes.T, forehead)))
    equations = hull.equations

    def clip(points: np.ndarray) -> np.ndarray:
        projected = (points - center) @ axes.T
        inside = np.all(projected @ equations[:, :2].T + equations[:, 2] <= 1e-8, axis=1)
        return points[inside]

    pred = clip(prediction)
    ref = clip(reference)
    if len(pred) < 100 or len(ref) < 100:
        raise ValueError(f"Sparse face-masked surface: pred={len(pred)}, reference={len(ref)}")
    distances = np.r_[cKDTree(ref).query(pred)[0], cKDTree(pred).query(ref)[0]] / iwd * 100
    return {"symmetricChamferMeanPercentIwd": float(distances.mean()),
            "symmetricChamferMedianPercentIwd": float(np.median(distances)),
            "symmetricChamferP90PercentIwd": float(np.quantile(distances, .9)),
            "predictionSurfaceSamples": int(len(pred)), "referenceSurfaceSamples": int(len(ref)),
            "predictionMaskCoveragePercent": float(len(prediction) and 100 * len(pred) / len(prediction)),
            "referenceMaskCoveragePercent": float(100 * len(ref) / len(reference))}


def anchors(points: np.ndarray, ids: tuple[int, ...]) -> np.ndarray:
    return points[np.asarray(ids, dtype=np.int64)]


def template_point_correspondences(fs_template: np.ndarray, model_template: np.ndarray, model_faces: np.ndarray,
                                  fs_ratio_anchors: np.ndarray, model_ratio_anchors: np.ndarray,
                                  stable_ids: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Transfer outer-eye/chin landmarks through the aligned neutral templates, never through scan labels."""
    template_in_model = transform_mesh(fs_template, fs_ratio_anchors, model_ratio_anchors)
    queries = template_in_model[np.asarray(stable_ids, dtype=np.int64)]
    mesh = trimesh.Trimesh(vertices=model_template, faces=model_faces, process=False)
    closest, distances, face_ids = trimesh.proximity.closest_point_naive(mesh, queries)
    weights = []
    for point, face_id in zip(closest, face_ids, strict=True):
        tri = model_template[model_faces[int(face_id)]]
        v0, v1, v2 = tri
        e0, e1, q = v1 - v0, v2 - v0, point - v0
        d00, d01, d11 = np.dot(e0, e0), np.dot(e0, e1), np.dot(e1, e1)
        d20, d21 = np.dot(q, e0), np.dot(q, e1)
        denom = max(d00 * d11 - d01 * d01, 1e-15)
        b1 = (d11 * d20 - d01 * d21) / denom
        b2 = (d00 * d21 - d01 * d20) / denom
        weights.append([1 - b1 - b2, b1, b2])
    return face_ids.astype(np.int64), np.asarray(weights, dtype=np.float64), distances.astype(float).tolist()


def apply_landmarks(vertices: np.ndarray, faces: np.ndarray, face_ids: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ijk->ik", weights, vertices[faces[face_ids]])


def apply_ratio_to_mesh(vertices: np.ndarray, target_ratio: float) -> np.ndarray:
    """Smoothly move both alar anchors to the scan-supervised predicted width."""
    right, left = vertices[129].copy(), vertices[358].copy()
    eye_width = float(np.linalg.norm(vertices[133] - vertices[362]))
    alar_width = float(np.linalg.norm(right - left))
    desired_width = target_ratio * eye_width
    scale = desired_width / max(alar_width, 1e-12)
    center = (right + left) * 0.5
    new_right = center + (right - center) * scale
    new_left = center + (left - center) * scale
    sigma = 0.12 * eye_width
    d2_right = np.sum((vertices - right) ** 2, axis=1)
    d2_left = np.sum((vertices - left) ** 2, axis=1)
    weight_right = np.exp(-d2_right / (2 * sigma * sigma))[:, None]
    weight_left = np.exp(-d2_left / (2 * sigma * sigma))[:, None]
    warped = vertices + weight_right * (new_right - right) + weight_left * (new_left - left)
    if abs(np.linalg.norm(warped[129] - warped[358]) / eye_width - target_ratio) > 1e-4:
        raise ValueError("Local alar warp failed to realize the target ratio")
    return warped


def nose_metric_errors(predicted: np.ndarray, scan_landmarks: np.ndarray, iwd: float) -> dict[str, float]:
    """Compare bridge, tip and subnasale geometry to the scan's 68-point marks."""
    bridge, tip, base = predicted
    scan_bridge, scan_tip, scan_base = scan_landmarks[27], scan_landmarks[30], scan_landmarks[33]
    eye_points = scan_landmarks[np.asarray((36, 39, 42, 45))]
    plane_center = eye_points.mean(axis=0)
    _, _, vh = np.linalg.svd(eye_points - plane_center, full_matrices=False)
    normal = vh[-1]
    predicted = {
        "noseLength": float(np.linalg.norm(bridge - tip)),
        "nasalHeight": float(np.linalg.norm(bridge - base)),
        "tipProtrusion": float(abs(np.dot(tip - plane_center, normal))),
    }
    truth = {
        "noseLength": float(np.linalg.norm(scan_bridge - scan_tip)),
        "nasalHeight": float(np.linalg.norm(scan_bridge - scan_base)),
        "tipProtrusion": float(abs(np.dot(scan_tip - plane_center, normal))),
    }
    return {name: abs(predicted[name] - truth[name]) / iwd * 100 for name in predicted}


def nose_metric_signed_bias(predicted: np.ndarray, scan_landmarks: np.ndarray, iwd: float) -> dict[str, float]:
    """Signed predicted-minus-scan nose dimensions, in percentage of IWD."""
    bridge, tip, base = predicted
    scan_bridge, scan_tip, scan_base = scan_landmarks[27], scan_landmarks[30], scan_landmarks[33]
    eye_points = scan_landmarks[np.asarray((36, 39, 42, 45))]
    plane_center = eye_points.mean(axis=0)
    _, _, vh = np.linalg.svd(eye_points - plane_center, full_matrices=False)
    normal = vh[-1]
    predicted_values = {
        "noseLength": float(np.linalg.norm(bridge - tip)),
        "nasalHeight": float(np.linalg.norm(bridge - base)),
        "tipProtrusion": float(abs(np.dot(tip - plane_center, normal))),
    }
    scan_values = {
        "noseLength": float(np.linalg.norm(scan_bridge - scan_tip)),
        "nasalHeight": float(np.linalg.norm(scan_bridge - scan_base)),
        "tipProtrusion": float(abs(np.dot(scan_tip - plane_center, normal))),
    }
    return {name: (predicted_values[name] - scan_values[name]) / iwd * 100 for name in predicted_values}


def summarize(rows: list[dict], method: str, field: str = "surface") -> dict:
    subjects = sorted({int(row["subject"]) for row in rows})
    values = np.asarray([np.mean([row[field][method]["symmetricChamferMeanPercentIwd"]
                                  for row in rows if int(row["subject"]) == subject]) for subject in subjects])
    rng = np.random.default_rng(81372)
    boot = rng.choice(values, size=(20_000, len(values)), replace=True).mean(axis=1)
    return {"independentSubjects": len(values), "meanSubjectSurfaceErrorPercentIwd": float(values.mean()),
            "medianSubjectSurfaceErrorPercentIwd": float(np.median(values)),
            "subjectBootstrapCi95": [float(x) for x in np.quantile(boot, [.025, .975])]}


def paired_delta(rows: list[dict], candidate: str, baseline: str, metric: str) -> dict:
    subjects = sorted({int(row["subject"]) for row in rows})
    field = "ratioErrorsPercent" if metric == "ratio" else "surface" if metric == "surface" else "faceSurface" if metric == "face_surface" else "noseMetricErrorsPercentIwd"
    key = "" if metric == "ratio" else "symmetricChamferMeanPercentIwd" if metric in ("surface", "face_surface") else metric
    def score(subject: int, method: str) -> float:
        vals = [float(row[field][method] if metric == "ratio" else row[field][method][key] if metric == "surface" else row[field][method][key])
                for row in rows if int(row["subject"]) == subject]
        return float(np.mean(vals))
    delta = np.asarray([score(s, candidate) - score(s, baseline) for s in subjects])
    rng = np.random.default_rng(81373)
    boot = rng.choice(delta, size=(20_000, len(delta)), replace=True).mean(axis=1)
    mean_delta = float(delta.mean())
    if len(delta) > 1:
        standard_error = float(delta.std(ddof=1) / np.sqrt(len(delta)))
        critical = float(student_t.ppf(0.975, len(delta) - 1))
        t_ci = [mean_delta - critical * standard_error, mean_delta + critical * standard_error]
        sign_flipped_means = [abs(float(np.mean(delta * np.asarray(signs, dtype=np.float64))))
                              for signs in itertools.product((-1.0, 1.0), repeat=len(delta))]
        exact_sign_flip_p = float(np.mean(np.asarray(sign_flipped_means) >= abs(mean_delta) - 1e-12))
    else:
        t_ci = [float("nan"), float("nan")]
        exact_sign_flip_p = float("nan")
    return {"candidateMinusBaselineMean": float(delta.mean()), "subjectDeltas": delta.tolist(),
            "independentSubjects": len(delta),
            "subjectBootstrapCi95": [float(x) for x in np.quantile(boot, [.025, .975])],
            "studentTCi95": [float(x) for x in t_ci],
            "exactTwoSidedSignFlipP": exact_sign_flip_p}


def main(mixed_transfer_path: Path = MIXED_SHAPE_TRANSFER, output_path: Path | None = None) -> None:
    fs = json.loads(FACES_STUDIO.read_text(encoding="utf-8"))
    component_transfer = json.loads(COMPONENT_TRANSFER.read_text(encoding="utf-8"))["predictedRatiosBySubject"]
    ast_transfer = json.loads(AST_SHAPE_TRANSFER.read_text(encoding="utf-8"))
    mixed_transfer = json.loads(mixed_transfer_path.read_text(encoding="utf-8"))
    oblique_transfer = json.loads(OBLIQUE_SHAPE_TRANSFER.read_text(encoding="utf-8"))
    nasal_patch_transfer = json.loads(NASAL_PATCH_TRANSFER.read_text(encoding="utf-8"))
    anchor_corrected_transfer = json.loads(ANCHOR_CORRECTED_TRANSFER.read_text(encoding="utf-8"))
    dense_shape_transfer = json.loads(DENSE_SHAPE_CORRECTION_TRANSFER.read_text(encoding="utf-8"))
    two_view_dense_transfer = json.loads(TWO_VIEW_DENSE_SHAPE_TRANSFER.read_text(encoding="utf-8"))
    two_view_vertex_shrinkage_transfer = json.loads(TWO_VIEW_VERTEX_SHRINKAGE_TRANSFER.read_text(encoding="utf-8"))
    two_view_hybrid_transfer = json.loads(TWO_VIEW_UVBASE_RATIO_HYBRID.read_text(encoding="utf-8"))
    uv_only_ratio_warp_transfer = json.loads(UV_ONLY_RATIO_WARP.read_text(encoding="utf-8"))
    native_uv_ratio_warp_transfer = json.loads(NATIVE_UV_RATIO_WARP.read_text(encoding="utf-8"))
    two_view_anatomy_balanced_transfer = json.loads(TWO_VIEW_ANATOMY_BALANCED.read_text(encoding="utf-8"))
    two_view_nasal_reprojection_transfer = json.loads(TWO_VIEW_NASAL_REPROJECTION.read_text(encoding="utf-8"))
    two_view_rank_sweep_transfer = json.loads(TWO_VIEW_RANK_SWEEP.read_text(encoding="utf-8"))
    two_view_local_nasal_patch_transfer = json.loads(TWO_VIEW_LOCAL_NASAL_PATCH.read_text(encoding="utf-8"))
    two_view_local_nasal_patch_dense_transfer = json.loads(TWO_VIEW_LOCAL_NASAL_PATCH_DENSE.read_text(encoding="utf-8"))
    realdenseface_multiobjective_transfer = json.loads(REALDENSEFACE_MULTIOBJECTIVE_TRANSFER.read_text(encoding="utf-8"))
    ast_mesh_ratio = json.loads(AST_MESH_RATIO_RESULTS.read_text(encoding="utf-8"))
    external_existing = json.loads(EXISTING_SURFACE_RESULTS.read_text(encoding="utf-8"))
    uv_ratio_by_key = {(int(row["subject"]), row["captureKey"]): float(row["predictedRatios"]["UVFaceFusion"])
                       for row in external_existing["rows"]}
    uv_ratio_multiplier = float(np.median([float(row["uvRatioMultiplier"]) for row in ast_mesh_ratio["rows"]]))
    if ast_transfer.get("trainingDataset") != "AST-Face registered 468-point meshes and exact five-view Face Studio fusions" or ast_transfer.get("trainingSubjects") != 96:
        raise ValueError("AST-Face correction transfer has unexpected training provenance")
    ast_transfer_by_subject = {int(row["subject"]): row for row in ast_transfer["rows"]}
    mixed_transfer_by_subject = {int(row["subject"]): row for row in mixed_transfer["rows"]}
    oblique_transfer_by_subject = {int(row["subject"]): row for row in oblique_transfer["rows"]}
    nasal_patch_by_subject = {int(row["subject"]): row for row in nasal_patch_transfer["rows"]}
    anchor_corrected_by_method = {
        name: {int(row["subject"]): row for row in method_rows}
        for name, method_rows in anchor_corrected_transfer["rowsByMethod"].items()
    }
    dense_shape_by_subject = {int(row["subject"]): row for row in dense_shape_transfer["rows"]}
    two_view_dense_by_subject = {int(row["subject"]): row for row in two_view_dense_transfer["rows"]}
    two_view_vertex_shrinkage_by_subject = {int(row["subject"]): row for row in two_view_vertex_shrinkage_transfer["rows"]}
    two_view_hybrid_by_subject = {int(row["subject"]): row for row in two_view_hybrid_transfer["externalRows"]}
    uv_only_ratio_warp_by_subject = {int(row["subject"]): row for row in uv_only_ratio_warp_transfer["rows"]}
    native_uv_ratio_warp_by_subject = {int(row["subject"]): row for row in native_uv_ratio_warp_transfer["rows"]}
    two_view_anatomy_balanced_by_subject = {int(row["subject"]): row for row in two_view_anatomy_balanced_transfer["rows"]}
    two_view_nasal_reprojection_by_subject = {int(row["subject"]): row for row in two_view_nasal_reprojection_transfer["rows"]}
    two_view_rank_sweep_by_subject = {int(row["subject"]): row for row in
        two_view_rank_sweep_transfer["validation"]["wholeFacePrimary"]["external3dmdlabNoTuning"]["rows"]}
    two_view_local_nasal_patch_by_subject = {int(row["subject"]): row for row in
                                             two_view_local_nasal_patch_transfer["externalRows"]}
    two_view_local_nasal_patch_dense_by_subject = {int(row["subject"]): row for row in
                                                   two_view_local_nasal_patch_dense_transfer["rows"]}
    realdenseface_multiobjective_by_subject = {int(row["subject"]): row for row in
                                               realdenseface_multiobjective_transfer["rows"]}
    manifest = json.loads((COHORT / "input-manifest.json").read_text(encoding="utf-8"))
    if fs["subjects"] != 4 or len(fs["rows"]) != 4:
        raise ValueError("Face Studio output does not cover the four external subjects")
    run_root = DATA / "dense-benchmark"
    with (ROOT / "research" / "external" / "itwmm" / "evaluation" / "lsfm_lms_indexes.pkl").open("rb") as stream:
        lsfm_indices = np.asarray(pickle.load(stream), dtype=np.int64)
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uv = np.load(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    uv_anchors = reference_anchors(uv_template, uv_faces, uv)
    vgg_template, vgg_faces, vgg_anchors = vgg_reference(DATA, uv_anchors)
    fs_template = np.asarray(fs["canonicalTemplatePositionsCm"], dtype=np.float64).reshape(-1, 3)
    fs_ratio_anchors = fs_template[np.asarray(MP_ANCHORS)]
    stable_fs_ids = (33, 133, 362, 263, 61, 291, 152)
    stable_scan_ids = (36, 39, 42, 45, 48, 54, 8)
    _, uv_template_anchor_points = measure(uv_template, uv_anchors)
    _, vgg_template_anchor_points = measure(vgg_template, vgg_anchors)
    uv_stable_faces, uv_stable_weights, uv_correspondence_error = template_point_correspondences(
        fs_template, uv_template, uv_faces, fs_ratio_anchors, uv_template_anchor_points, stable_fs_ids)
    vgg_stable_faces, vgg_stable_weights, vgg_correspondence_error = template_point_correspondences(
        fs_template, vgg_template, vgg_faces, fs_ratio_anchors, vgg_template_anchor_points, stable_fs_ids)
    # Vertex 4 is the anterior/pronasale point used for geometric nose length
    # elsewhere in Face Studio. Vertex 1 is a lower tip/columella point and is
    # not the corresponding iBUG 68-point pronasale (index 30).
    nasal_ids = (168, 4, 2)  # bridge root, pronasale, subnasale
    uv_nasal_faces, uv_nasal_weights, uv_nasal_correspondence_error = template_point_correspondences(
        fs_template, uv_template, uv_faces, fs_ratio_anchors, uv_template_anchor_points, nasal_ids)
    vgg_nasal_faces, vgg_nasal_weights, vgg_nasal_correspondence_error = template_point_correspondences(
        fs_template, vgg_template, vgg_faces, fs_ratio_anchors, vgg_template_anchor_points, nasal_ids)
    fs_map = {int(row["subject"]): row for row in fs["rows"]}
    rows: list[dict] = []
    for subject_row in manifest["rows"]:
        subject = int(subject_row["subject"])
        for scan_row in subject_row["reference_scans"]:
            scan_path = COHORT / scan_row["scan"]
            scan_vertices = read_obj(scan_path)
            scan_mesh = trimesh.load(scan_path, force="mesh", process=False)
            if len(scan_mesh.vertices) != len(scan_vertices):
                raise ValueError(f"Scan topology changed while loading {scan_path}")
            scan_ratio_anchors = anchors(scan_vertices[lsfm_indices], ANCHOR_IDS)
            scan_landmarks = scan_vertices[lsfm_indices]
            scan_stable_anchors = anchors(scan_vertices[lsfm_indices], stable_scan_ids)
            iwd = float(np.linalg.norm(scan_ratio_anchors[2] - scan_ratio_anchors[3]))
            nose = scan_ratio_anchors[:2].mean(axis=0)
            scan_sample = uniform_surface(np.asarray(scan_mesh.vertices), np.asarray(scan_mesh.faces), seed=7182 + subject)
            methods = {}

            fs_row = fs_map[subject]
            fs_vertices = np.asarray(fs_row["geometry"]["positionsCm"], dtype=np.float64).reshape(-1, 3)
            fs_faces = np.asarray(fs_row["geometry"]["triangles"], dtype=np.int64).reshape(-1, 3)
            landmark_rows = sorted((r for r in json.loads((DATA / "3dmdlab-face-studio-landmarks.json").read_text(encoding="utf-8"))["rows"] if int(r["subject"]) == subject), key=lambda r: r["view"])
            if tuple(fs_row["inputSha256"]) != tuple(r["imageSha256"] for r in landmark_rows):
                raise ValueError(f"Face Studio input hashes do not match subject {subject}")
            ast_row = ast_transfer_by_subject.get(subject)
            if ast_row is None or not np.allclose(ast_row["rawPositionsCm"], fs_vertices.reshape(-1), atol=1e-6, rtol=0):
                raise ValueError(f"AST-Face transfer inputs do not match the frozen Face Studio mesh for subject {subject}")
            fs_ratio = float(fs_row["measurements"]["alarWidthOverInnerCanthal"])
            fs_src_anchors = anchors(fs_vertices, stable_fs_ids)
            fs_aligned = transform_mesh(fs_vertices, fs_src_anchors, scan_stable_anchors)
            fs_sample = uniform_surface(fs_aligned, fs_faces, seed=20261222 + subject)
            methods["Face Studio"] = {"ratio": fs_ratio, "surface": surface_error(fs_sample, scan_sample, nose, iwd),
                                       "faceSurface": face_region_surface_error(fs_sample, scan_sample, scan_landmarks, iwd),
                                       "nasalPoints": fs_aligned[np.asarray(nasal_ids)]}
            multiobjective_row = realdenseface_multiobjective_by_subject[subject]
            if tuple(multiobjective_row["inputSha256"]) != tuple(fs_row["inputSha256"]):
                raise ValueError(f"Frozen multi-objective transfer input hashes do not match subject {subject}")
            multiobjective_mesh = np.asarray(multiobjective_row["positionsCm"], dtype=np.float64).reshape(-1, 3)
            multiobjective_aligned = transform_mesh(multiobjective_mesh,
                anchors(multiobjective_mesh, stable_fs_ids), scan_stable_anchors)
            multiobjective_sample = uniform_surface(multiobjective_aligned, fs_faces, seed=181261222 + subject)
            methods["Face Studio + frozen RealDenseFace joint mesh-measurement correction"] = {
                "ratio": float(multiobjective_row["ratio"]),
                "surface": surface_error(multiobjective_sample, scan_sample, nose, iwd),
                "faceSurface": face_region_surface_error(multiobjective_sample, scan_sample, scan_landmarks, iwd),
                "nasalPoints": multiobjective_aligned[np.asarray(nasal_ids)],
            }
            dense_shape_row = dense_shape_by_subject[subject]
            dense_shape_mesh = np.asarray(dense_shape_row["positionsCm"], dtype=np.float64).reshape(-1, 3)
            dense_shape_aligned = transform_mesh(dense_shape_mesh, anchors(dense_shape_mesh, stable_fs_ids), scan_stable_anchors)
            dense_shape_sample = uniform_surface(dense_shape_aligned, fs_faces, seed=101261222 + subject)
            methods["Face Studio + frozen RealDenseFace direct-anchor dense-shape correction"] = {
                "ratio": float(dense_shape_row["ratio"]),
                "surface": surface_error(dense_shape_sample, scan_sample, nose, iwd),
                "faceSurface": face_region_surface_error(dense_shape_sample, scan_sample, scan_landmarks, iwd),
                "nasalPoints": dense_shape_aligned[np.asarray(nasal_ids)],
            }
            two_view_row = two_view_dense_by_subject[subject]
            two_view_mesh = np.asarray(two_view_row["positionsCm"], dtype=np.float64).reshape(-1, 3)
            two_view_aligned = transform_mesh(two_view_mesh, anchors(two_view_mesh, stable_fs_ids), scan_stable_anchors)
            two_view_sample = uniform_surface(two_view_aligned, fs_faces, seed=111261222 + subject)
            methods["Face Studio + frozen two-view RealDenseFace dense-shape correction"] = {
                "ratio": float(two_view_row["ratio"]),
                "surface": surface_error(two_view_sample, scan_sample, nose, iwd),
                "faceSurface": face_region_surface_error(two_view_sample, scan_sample, scan_landmarks, iwd),
                "nasalPoints": two_view_aligned[np.asarray(nasal_ids)],
            }
            rank_sweep_row = two_view_rank_sweep_by_subject[subject]
            rank_sweep_mesh = np.asarray(rank_sweep_row["positionsCm"], dtype=np.float64).reshape(-1, 3)
            rank_sweep_aligned = transform_mesh(rank_sweep_mesh, anchors(rank_sweep_mesh, stable_fs_ids), scan_stable_anchors)
            rank_sweep_sample = uniform_surface(rank_sweep_aligned, fs_faces, seed=161261222 + subject)
            methods["Face Studio + train-selected two-view rank-100 dense-cue correction"] = {
                "ratio": float(rank_sweep_row["ratio"]),
                "surface": surface_error(rank_sweep_sample, scan_sample, nose, iwd),
                "faceSurface": face_region_surface_error(rank_sweep_sample, scan_sample, scan_landmarks, iwd),
                "nasalPoints": rank_sweep_aligned[np.asarray(nasal_ids)],
            }
            anatomy_row = two_view_anatomy_balanced_by_subject[subject]
            anatomy_mesh = np.asarray(anatomy_row["positionsCm"], dtype=np.float64).reshape(-1, 3)
            anatomy_aligned = transform_mesh(anatomy_mesh, anchors(anatomy_mesh, stable_fs_ids), scan_stable_anchors)
            anatomy_sample = uniform_surface(anatomy_aligned, fs_faces, seed=141261222 + subject)
            methods["Face Studio + two-view anatomy-balanced nasal weighting"] = {
                "ratio": float(anatomy_row["ratio"]),
                "surface": surface_error(anatomy_sample, scan_sample, nose, iwd),
                "faceSurface": face_region_surface_error(anatomy_sample, scan_sample, scan_landmarks, iwd),
                "nasalPoints": anatomy_aligned[np.asarray(nasal_ids)],
            }
            reprojection_row = two_view_nasal_reprojection_by_subject[subject]
            if tuple(reprojection_row["inputSha256"]) != tuple(fs_row["inputSha256"]):
                raise ValueError(f"Two-view reprojection inputs do not match frozen Face Studio mesh for subject {subject}")
            reprojection_variant = reprojection_row["independentFocal"]
            reprojection_mesh = np.asarray(reprojection_variant["positionsCm"], dtype=np.float64).reshape(-1, 3)
            reprojection_aligned = transform_mesh(reprojection_mesh,
                anchors(reprojection_mesh, stable_fs_ids), scan_stable_anchors)
            reprojection_sample = uniform_surface(reprojection_aligned, fs_faces, seed=151261222 + subject)
            methods["Face Studio + two-view nasal reprojection refinement"] = {
                "ratio": float(reprojection_variant["ratio"]),
                "surface": surface_error(reprojection_sample, scan_sample, nose, iwd),
                "faceSurface": face_region_surface_error(reprojection_sample, scan_sample, scan_landmarks, iwd),
                "nasalPoints": reprojection_aligned[np.asarray(nasal_ids)],
            }
            shrink_row = two_view_vertex_shrinkage_by_subject[subject]
            shrink_mesh = np.asarray(shrink_row["positionsCm"], dtype=np.float64).reshape(-1, 3)
            shrink_aligned = transform_mesh(shrink_mesh, anchors(shrink_mesh, stable_fs_ids), scan_stable_anchors)
            shrink_sample = uniform_surface(shrink_aligned, fs_faces, seed=121261222 + subject)
            methods["Face Studio + two-view learned vertex shrinkage"] = {
                "ratio": float(shrink_row["ratio"]),
                "surface": surface_error(shrink_sample, scan_sample, nose, iwd),
                "faceSurface": face_region_surface_error(shrink_sample, scan_sample, scan_landmarks, iwd),
                "nasalPoints": shrink_aligned[np.asarray(nasal_ids)],
            }
            hybrid_row = two_view_hybrid_by_subject[subject]
            hybrid_mesh = np.asarray(hybrid_row["positionsCm"], dtype=np.float64).reshape(-1, 3)
            hybrid_aligned = transform_mesh(hybrid_mesh, anchors(hybrid_mesh, stable_fs_ids), scan_stable_anchors)
            hybrid_sample = uniform_surface(hybrid_aligned, fs_faces, seed=131261222 + subject)
            methods["Face Studio + UV-projected surface blend + component ratio warp"] = {
                "ratio": float(hybrid_row["ratio"]),
                "surface": surface_error(hybrid_sample, scan_sample, nose, iwd),
                "faceSurface": face_region_surface_error(hybrid_sample, scan_sample, scan_landmarks, iwd),
                "nasalPoints": hybrid_aligned[np.asarray(nasal_ids)],
            }
            local_patch_row = two_view_local_nasal_patch_by_subject[subject]
            local_patch_path = DATA / local_patch_row["meshPly"]
            local_patch_loaded = trimesh.load(local_patch_path, force="mesh", process=False)
            local_patch_mesh = np.asarray(local_patch_loaded.vertices, dtype=np.float64)
            if (local_patch_mesh.shape != fs_vertices.shape or
                    not np.array_equal(np.asarray(local_patch_loaded.faces), fs_faces)):
                raise ValueError(f"Local nasal patch PLY topology mismatch for subject {subject}")
            local_patch_aligned = transform_mesh(local_patch_mesh, anchors(local_patch_mesh, stable_fs_ids),
                                                 scan_stable_anchors)
            local_patch_sample = uniform_surface(local_patch_aligned, fs_faces, seed=141261222 + subject)
            methods["Face Studio + two-view UVFaceFusion local nasal residual patch"] = {
                "ratio": float(local_patch_row["ratio"]["candidate"]),
                "surface": surface_error(local_patch_sample, scan_sample, nose, iwd),
                "faceSurface": face_region_surface_error(local_patch_sample, scan_sample, scan_landmarks, iwd),
                "nasalPoints": local_patch_aligned[np.asarray(nasal_ids)],
            }
            for transfer_name, transfer_subjects in anchor_corrected_by_method.items():
                transfer_row = transfer_subjects[subject]
                corrected_mesh = np.asarray(transfer_row["positionsCm"], dtype=np.float64).reshape(-1, 3)
                corrected_aligned = transform_mesh(corrected_mesh, anchors(corrected_mesh, stable_fs_ids), scan_stable_anchors)
                corrected_sample = uniform_surface(corrected_aligned, fs_faces, seed=91261222 + subject)
                method_label = "Face Studio + RealDenseFace anchor-corrected " + transfer_name.replace("_", " ")
                methods[method_label] = {
                    "ratio": float(transfer_row["ratio"]),
                    "surface": surface_error(corrected_sample, scan_sample, nose, iwd),
                    "faceSurface": face_region_surface_error(corrected_sample, scan_sample, scan_landmarks, iwd),
                    "nasalPoints": corrected_aligned[np.asarray(nasal_ids)],
                }
            # Frozen AST-Face calibration of the UVFaceFusion ratio, transferred to
            # this independent scan cohort without using its scan labels.
            uv_target = uv_ratio_by_key[(subject, scan_row["capture_key"])] * uv_ratio_multiplier
            uv_ratio_mesh = apply_ratio_to_mesh(fs_vertices, uv_target)
            uv_ratio_aligned = transform_mesh(uv_ratio_mesh, anchors(uv_ratio_mesh, stable_fs_ids), scan_stable_anchors)
            uv_ratio_sample = uniform_surface(uv_ratio_aligned, fs_faces, seed=81261222 + subject)
            methods["Face Studio + AST-calibrated UV ratio warp"] = {
                "ratio": float(np.linalg.norm(uv_ratio_mesh[129] - uv_ratio_mesh[358]) /
                                np.linalg.norm(uv_ratio_mesh[133] - uv_ratio_mesh[362])),
                "surface": surface_error(uv_ratio_sample, scan_sample, nose, iwd),
                "faceSurface": face_region_surface_error(uv_ratio_sample, scan_sample, scan_landmarks, iwd),
                "nasalPoints": uv_ratio_aligned[np.asarray(nasal_ids)],
            }
            mixed_row = mixed_transfer_by_subject.get(subject)
            if mixed_row is None or not np.allclose(mixed_row["rawPositionsCm"], fs_vertices.reshape(-1), atol=1e-6, rtol=0):
                raise ValueError(f"Mixed correction input does not match the frozen Face Studio mesh for subject {subject}")
            mixed_mesh = np.asarray(mixed_row["correctedPositionsCm"], dtype=np.float64).reshape(-1, 3)
            mixed_aligned = transform_mesh(mixed_mesh, anchors(mixed_mesh, stable_fs_ids), scan_stable_anchors)
            mixed_sample = uniform_surface(mixed_aligned, fs_faces, seed=51261222 + subject)
            mixed_ratio = float(np.linalg.norm(mixed_mesh[129] - mixed_mesh[358]) /
                                np.linalg.norm(mixed_mesh[133] - mixed_mesh[362]))
            methods["Face Studio + mixed AST/RealDenseFace shape correction"] = {
                "ratio": mixed_ratio,
                "surface": surface_error(mixed_sample, scan_sample, nose, iwd),
                "faceSurface": face_region_surface_error(mixed_sample, scan_sample, scan_landmarks, iwd),
                "nasalPoints": mixed_aligned[np.asarray(nasal_ids)],
            }
            oblique_row = oblique_transfer_by_subject.get(subject)
            if oblique_row is None or not np.allclose(oblique_row["rawPositionsCm"], fs_vertices.reshape(-1), atol=1e-6, rtol=0):
                raise ValueError(f"Oblique correction input does not match the frozen Face Studio mesh for subject {subject}")
            oblique_mesh = np.asarray(oblique_row["correctedPositionsCm"], dtype=np.float64).reshape(-1, 3)
            oblique_aligned = transform_mesh(oblique_mesh, anchors(oblique_mesh, stable_fs_ids), scan_stable_anchors)
            oblique_sample = uniform_surface(oblique_aligned, fs_faces, seed=61261222 + subject)
            oblique_ratio = float(np.linalg.norm(oblique_mesh[129] - oblique_mesh[358]) /
                                  np.linalg.norm(oblique_mesh[133] - oblique_mesh[362]))
            methods["Face Studio + RealDenseFace oblique-view shape correction"] = {
                "ratio": oblique_ratio,
                "surface": surface_error(oblique_sample, scan_sample, nose, iwd),
                "faceSurface": face_region_surface_error(oblique_sample, scan_sample, scan_landmarks, iwd),
                "nasalPoints": oblique_aligned[np.asarray(nasal_ids)],
            }
            for method_name, positions_key in (
                ("Face Studio + AST-Face shape correction", "correctedPositionsCm"),
                ("Face Studio + AST-Face shape correction + nasal blend", "nasalBlendPositionsCm"),
            ):
                corrected_mesh = np.asarray(ast_row[positions_key], dtype=np.float64).reshape(-1, 3)
                corrected_aligned = transform_mesh(corrected_mesh, anchors(corrected_mesh, stable_fs_ids), scan_stable_anchors)
                corrected_sample = uniform_surface(corrected_aligned, fs_faces, seed=41261222 + subject)
                corrected_ratio = float(np.linalg.norm(corrected_mesh[129] - corrected_mesh[358]) /
                                        np.linalg.norm(corrected_mesh[133] - corrected_mesh[362]))
                methods[method_name] = {
                    "ratio": corrected_ratio,
                    "surface": surface_error(corrected_sample, scan_sample, nose, iwd),
                    "faceSurface": face_region_surface_error(corrected_sample, scan_sample, scan_landmarks, iwd),
                    "nasalPoints": corrected_aligned[np.asarray(nasal_ids)],
                }
            patch_row = nasal_patch_by_subject.get(subject)
            if (patch_row is None or tuple(patch_row["inputSha256"]) != tuple(fs_row["inputSha256"]) or
                    not np.allclose(patch_row["rawPositionsCm"], fs_vertices.reshape(-1), atol=1e-6, rtol=0) or
                    not np.allclose(patch_row["globalCorrectedPositionsCm"], ast_row["correctedPositionsCm"], atol=1e-5, rtol=0)):
                raise ValueError(f"Nasal patch transfer does not match frozen input/global model for subject {subject}")
            patch_mesh = np.asarray(patch_row["nasalPatchPositionsCm"], dtype=np.float64).reshape(-1, 3)
            patch_aligned = transform_mesh(patch_mesh, anchors(patch_mesh, stable_fs_ids), scan_stable_anchors)
            patch_sample = uniform_surface(patch_aligned, fs_faces, seed=71261222 + subject)
            patch_ratio = float(np.linalg.norm(patch_mesh[129] - patch_mesh[358]) /
                                np.linalg.norm(patch_mesh[133] - patch_mesh[362]))
            methods["Face Studio + AST-Face learned nasal patch"] = {
                "ratio": patch_ratio,
                "surface": surface_error(patch_sample, scan_sample, nose, iwd),
                "faceSurface": face_region_surface_error(patch_sample, scan_sample, scan_landmarks, iwd),
                "nasalPoints": patch_aligned[np.asarray(nasal_ids)],
            }
            target_ratio = float(component_transfer[str(subject)])
            corrected_vertices = apply_ratio_to_mesh(fs_vertices, target_ratio)
            corrected_anchors = anchors(corrected_vertices, stable_fs_ids)
            corrected_aligned = transform_mesh(corrected_vertices, corrected_anchors, scan_stable_anchors)
            corrected_sample = uniform_surface(corrected_aligned, fs_faces, seed=30261222 + subject)
            methods["Face Studio + RealDenseFace component ratio transfer"] = {
                "ratio": float(np.linalg.norm(corrected_vertices[129] - corrected_vertices[358]) /
                                np.linalg.norm(corrected_vertices[133] - corrected_vertices[362])),
                "surface": surface_error(corrected_sample, scan_sample, nose, iwd),
                "faceSurface": face_region_surface_error(corrected_sample, scan_sample, scan_landmarks, iwd),
                "nasalPoints": corrected_aligned[np.asarray(nasal_ids)],
            }

            for name, template, faces, model_anchors, stable_face_ids, stable_weights, nasal_face_ids, nasal_weights in (
                ("UVFaceFusion", uv_template, uv_faces, uv_anchors, uv_stable_faces, uv_stable_weights, uv_nasal_faces, uv_nasal_weights),
                ("VGGTFace", vgg_template, vgg_faces, vgg_anchors, vgg_stable_faces, vgg_stable_weights, vgg_nasal_faces, vgg_nasal_weights),
            ):
                mesh_path = run_root / ("uvfacefusion" if name == "UVFaceFusion" else "vggtface") / "3dmdlab-real-all" / "subjects" / str(subject) / "result.ply"
                vertices, actual_faces = read_ply(mesh_path)
                if not np.array_equal(actual_faces, faces):
                    raise ValueError(f"Unexpected topology for {name}, subject {subject}")
                ratio, _ = measure(vertices, model_anchors)
                src_anchors = apply_landmarks(vertices, faces, stable_face_ids, stable_weights)
                aligned = transform_mesh(vertices, src_anchors, scan_stable_anchors)
                sampled = uniform_surface(aligned, faces, seed=20261222 + subject)
                methods[name] = {"ratio": float(ratio), "surface": surface_error(sampled, scan_sample, nose, iwd),
                                 "faceSurface": face_region_surface_error(sampled, scan_sample, scan_landmarks, iwd),
                                 "nasalPoints": apply_landmarks(aligned, faces, nasal_face_ids, nasal_weights)}

            native_uv_ratio_row = native_uv_ratio_warp_by_subject[subject]
            if tuple(native_uv_ratio_row["inputSha256"]) != tuple(fs_row["inputSha256"]):
                raise ValueError(f"Native UV ratio-warp input does not match the frozen photos for subject {subject}")
            native_uv_ratio_mesh, native_uv_ratio_faces = read_ply(
                DATA / native_uv_ratio_row["meshPly"])
            if not np.array_equal(native_uv_ratio_faces, uv_faces):
                raise ValueError(f"Native UV ratio-warp topology mismatch for subject {subject}")
            native_uv_ratio_aligned = transform_mesh(
                native_uv_ratio_mesh,
                apply_landmarks(native_uv_ratio_mesh, uv_faces, uv_stable_faces, uv_stable_weights),
                scan_stable_anchors)
            native_uv_ratio_sample = uniform_surface(
                native_uv_ratio_aligned, uv_faces, seed=20261222 + subject)
            methods["UVFaceFusion native surface + frozen local scan-trained ratio warp"] = {
                "ratio": float(native_uv_ratio_row["ratio"]),
                "surface": surface_error(native_uv_ratio_sample, scan_sample, nose, iwd),
                "faceSurface": face_region_surface_error(
                    native_uv_ratio_sample, scan_sample, scan_landmarks, iwd),
                "nasalPoints": apply_landmarks(
                    native_uv_ratio_aligned, uv_faces, uv_nasal_faces, uv_nasal_weights),
            }

            uv_only_ratio_row = uv_only_ratio_warp_by_subject[subject]
            if tuple(uv_only_ratio_row["inputSha256"]) != tuple(fs_row["inputSha256"]):
                raise ValueError(f"UV-only ratio-warp input does not match the frozen photos for subject {subject}")
            uv_projected_mesh = np.asarray(uv_only_ratio_row["basePositionsCm"], dtype=np.float64).reshape(-1, 3)
            uv_projected_aligned = transform_mesh(
                uv_projected_mesh, anchors(uv_projected_mesh, stable_fs_ids), scan_stable_anchors)
            uv_projected_sample = uniform_surface(uv_projected_aligned, fs_faces, seed=221261222 + subject)
            methods["UVFaceFusion projected to Face Studio topology"] = {
                "ratio": float(np.linalg.norm(uv_projected_mesh[129] - uv_projected_mesh[358]) /
                                np.linalg.norm(uv_projected_mesh[133] - uv_projected_mesh[362])),
                "surface": surface_error(uv_projected_sample, scan_sample, nose, iwd),
                "faceSurface": face_region_surface_error(
                    uv_projected_sample, scan_sample, scan_landmarks, iwd),
                "nasalPoints": uv_projected_aligned[np.asarray(nasal_ids)],
            }
            uv_only_ratio_mesh = np.asarray(uv_only_ratio_row["positionsCm"], dtype=np.float64).reshape(-1, 3)
            uv_only_ratio_aligned = transform_mesh(
                uv_only_ratio_mesh, anchors(uv_only_ratio_mesh, stable_fs_ids), scan_stable_anchors)
            uv_only_ratio_sample = uniform_surface(uv_only_ratio_aligned, fs_faces, seed=221261222 + subject)
            methods["UVFaceFusion surface + frozen local scan-trained ratio warp"] = {
                "ratio": float(uv_only_ratio_row["ratio"]),
                "surface": surface_error(uv_only_ratio_sample, scan_sample, nose, iwd),
                "faceSurface": face_region_surface_error(
                    uv_only_ratio_sample, scan_sample, scan_landmarks, iwd),
                "nasalPoints": uv_only_ratio_aligned[np.asarray(nasal_ids)],
            }

            dense_patch_row = two_view_local_nasal_patch_dense_by_subject[subject]
            dense_patch_mesh, dense_patch_faces = read_ply(DATA / dense_patch_row["denseMeshPly"])
            if not np.array_equal(dense_patch_faces, uv_faces):
                raise ValueError(f"Unexpected lifted dense topology for subject {subject}")
            dense_patch_ratio, _ = measure(dense_patch_mesh, uv_anchors)
            dense_patch_stable = apply_landmarks(dense_patch_mesh, uv_faces, uv_stable_faces, uv_stable_weights)
            dense_patch_aligned = transform_mesh(dense_patch_mesh, dense_patch_stable, scan_stable_anchors)
            dense_patch_samples = uniform_surface(dense_patch_aligned, uv_faces, seed=171261222 + subject)
            methods["Face Studio + lifted local nasal residual on dense UVFaceFusion mesh"] = {
                "ratio": float(dense_patch_ratio),
                "surface": surface_error(dense_patch_samples, scan_sample, nose, iwd),
                "faceSurface": face_region_surface_error(dense_patch_samples, scan_sample, scan_landmarks, iwd),
                "nasalPoints": apply_landmarks(dense_patch_aligned, uv_faces, uv_nasal_faces, uv_nasal_weights),
            }
            combined_path = DATA / dense_patch_row["combinedDenseMeshPly"]
            combined_mesh, combined_faces = read_ply(combined_path)
            if not np.array_equal(combined_faces, uv_faces):
                raise ValueError(f"Unexpected combined dense topology for subject {subject}")
            combined_ratio, _ = measure(combined_mesh, uv_anchors)
            combined_stable = apply_landmarks(combined_mesh, uv_faces, uv_stable_faces, uv_stable_weights)
            combined_aligned = transform_mesh(combined_mesh, combined_stable, scan_stable_anchors)
            combined_samples = uniform_surface(combined_aligned, uv_faces, seed=181261222 + subject)
            methods["Face Studio + lifted local nasal residual + learned alar ratio warp on dense UVFaceFusion"] = {
                "ratio": float(combined_ratio),
                "surface": surface_error(combined_samples, scan_sample, nose, iwd),
                "faceSurface": face_region_surface_error(combined_samples, scan_sample, scan_landmarks, iwd),
                "nasalPoints": apply_landmarks(combined_aligned, uv_faces, uv_nasal_faces, uv_nasal_weights),
            }

            for method in methods.values():
                method["noseMetricErrorsPercentIwd"] = nose_metric_errors(method["nasalPoints"], scan_landmarks, iwd)
                method["noseMetricSignedBiasPercentIwd"] = nose_metric_signed_bias(method["nasalPoints"], scan_landmarks, iwd)

            rows.append({"subject": subject, "captureKey": scan_row["capture_key"], "scanRatio": float(scan_row["ratio"]),
                         "interCanthalDistance": iwd, "surface": {name: value["surface"] for name, value in methods.items()},
                         "faceSurface": {name: value["faceSurface"] for name, value in methods.items()},
                         "noseMetricErrorsPercentIwd": {name: value["noseMetricErrorsPercentIwd"] for name, value in methods.items()},
                         "noseMetricSignedBiasPercentIwd": {name: value["noseMetricSignedBiasPercentIwd"] for name, value in methods.items()},
                         "ratioErrorsPercent": {name: abs(value["ratio"] / float(scan_row["ratio"]) - 1) * 100 for name, value in methods.items()},
                         "predictedRatios": {name: value["ratio"] for name, value in methods.items()}})
    method_names = ("Face Studio", "Face Studio + frozen RealDenseFace direct-anchor dense-shape correction",
                    "Face Studio + frozen RealDenseFace joint mesh-measurement correction",
                    "Face Studio + frozen two-view RealDenseFace dense-shape correction",
                    "Face Studio + train-selected two-view rank-100 dense-cue correction",
                    "Face Studio + two-view anatomy-balanced nasal weighting",
                    "Face Studio + two-view nasal reprojection refinement",
                    "Face Studio + two-view learned vertex shrinkage",
                    "Face Studio + UV-projected surface blend + component ratio warp",
                    "UVFaceFusion projected to Face Studio topology",
                    "UVFaceFusion surface + frozen local scan-trained ratio warp",
                    "UVFaceFusion native surface + frozen local scan-trained ratio warp",
                    "Face Studio + two-view UVFaceFusion local nasal residual patch",
                    "Face Studio + lifted local nasal residual on dense UVFaceFusion mesh",
                    "Face Studio + lifted local nasal residual + learned alar ratio warp on dense UVFaceFusion",
                    "Face Studio + RealDenseFace anchor-corrected rank50 ridge10",
                    "Face Studio + RealDenseFace anchor-corrected rank75 ridge10",
                    "Face Studio + mixed AST/RealDenseFace shape correction",
                    "Face Studio + RealDenseFace oblique-view shape correction",
                    "Face Studio + AST-Face shape correction", "Face Studio + AST-Face shape correction + nasal blend",
                    "Face Studio + AST-Face learned nasal patch",
                    "Face Studio + AST-calibrated UV ratio warp",
                    "Face Studio + RealDenseFace component ratio transfer", "UVFaceFusion", "VGGTFace")
    ratio_summary = {}
    surface_summary = {}
    face_surface_summary = {}
    nose_metric_summary = {}
    nose_signed_bias_summary = {}
    for method in method_names:
        per_subject_ratio = [float(np.mean([row["ratioErrorsPercent"][method] for row in rows if row["subject"] == subject])) for subject in sorted({r["subject"] for r in rows})]
        ratio_summary[method] = {"independentSubjects": len(per_subject_ratio), "mapePercent": float(np.mean(per_subject_ratio))}
        surface_summary[method] = summarize(rows, method)
        face_surface_summary[method] = summarize(rows, method, "faceSurface")
        nose_metric_summary[method] = {name: float(np.mean([np.mean([row["noseMetricErrorsPercentIwd"][method][name]
                                                                    for row in rows if row["subject"] == subject])
                                                                 for subject in sorted({r["subject"] for r in rows})]))
                                       for name in ("noseLength", "nasalHeight", "tipProtrusion")}
        nose_signed_bias_summary[method] = {name: float(np.mean([np.mean([row["noseMetricSignedBiasPercentIwd"][method][name]
                                                                         for row in rows if row["subject"] == subject])
                                                                      for subject in sorted({r["subject"] for r in rows})]))
                                            for name in ("noseLength", "nasalHeight", "tipProtrusion")}
    candidates_and_baselines = {
        "Face Studio": ("UVFaceFusion", "VGGTFace"),
        "Face Studio + frozen RealDenseFace joint mesh-measurement correction": ("Face Studio", "UVFaceFusion"),
        "Face Studio + frozen RealDenseFace direct-anchor dense-shape correction": ("Face Studio", "UVFaceFusion", "VGGTFace"),
        "Face Studio + frozen two-view RealDenseFace dense-shape correction": ("Face Studio", "UVFaceFusion", "VGGTFace"),
        "Face Studio + train-selected two-view rank-100 dense-cue correction": ("Face Studio", "Face Studio + frozen two-view RealDenseFace dense-shape correction", "UVFaceFusion", "VGGTFace"),
        "Face Studio + two-view anatomy-balanced nasal weighting": ("Face Studio", "Face Studio + frozen two-view RealDenseFace dense-shape correction", "UVFaceFusion", "VGGTFace"),
        "Face Studio + two-view nasal reprojection refinement": ("Face Studio", "UVFaceFusion",
                                                                  "Face Studio + two-view anatomy-balanced nasal weighting"),
        "Face Studio + two-view learned vertex shrinkage": ("Face Studio", "UVFaceFusion", "VGGTFace"),
        "Face Studio + UV-projected surface blend + component ratio warp": ("Face Studio", "UVFaceFusion", "VGGTFace"),
        "UVFaceFusion surface + frozen local scan-trained ratio warp": (
            "UVFaceFusion projected to Face Studio topology", "UVFaceFusion", "Face Studio"),
        "UVFaceFusion native surface + frozen local scan-trained ratio warp": (
            "UVFaceFusion", "Face Studio"),
        "Face Studio + two-view UVFaceFusion local nasal residual patch": (
            "Face Studio", "UVFaceFusion", "VGGTFace",
            "Face Studio + UV-projected surface blend + component ratio warp"),
        "Face Studio + lifted local nasal residual on dense UVFaceFusion mesh": (
            "Face Studio", "UVFaceFusion", "Face Studio + two-view UVFaceFusion local nasal residual patch",
            "Face Studio + UV-projected surface blend + component ratio warp"),
        "Face Studio + lifted local nasal residual + learned alar ratio warp on dense UVFaceFusion": (
            "Face Studio", "UVFaceFusion", "Face Studio + lifted local nasal residual on dense UVFaceFusion mesh",
            "Face Studio + UV-projected surface blend + component ratio warp"),
        "Face Studio + RealDenseFace anchor-corrected rank50 ridge10": ("Face Studio", "UVFaceFusion", "VGGTFace"),
        "Face Studio + RealDenseFace anchor-corrected rank75 ridge10": ("Face Studio", "UVFaceFusion", "VGGTFace"),
        "Face Studio + mixed AST/RealDenseFace shape correction": ("Face Studio", "UVFaceFusion", "VGGTFace"),
        "Face Studio + RealDenseFace oblique-view shape correction": ("Face Studio", "UVFaceFusion", "VGGTFace"),
        "Face Studio + AST-Face shape correction": ("Face Studio", "UVFaceFusion", "VGGTFace"),
        "Face Studio + AST-Face shape correction + nasal blend": ("Face Studio + AST-Face shape correction", "Face Studio", "UVFaceFusion", "VGGTFace"),
        "Face Studio + AST-Face learned nasal patch": ("Face Studio + AST-Face shape correction", "Face Studio", "UVFaceFusion", "VGGTFace"),
        "Face Studio + AST-calibrated UV ratio warp": ("Face Studio", "UVFaceFusion", "VGGTFace"),
        "Face Studio + RealDenseFace component ratio transfer": ("Face Studio", "UVFaceFusion", "VGGTFace"),
    }
    comparisons = {f"{candidate} vs {baseline}": {
        "ratioMape": paired_delta(rows, candidate, baseline, "ratio"),
        "noseSurface": paired_delta(rows, candidate, baseline, "surface"),
        "faceSurface": paired_delta(rows, candidate, baseline, "face_surface"),
        "noseMeasurements": {name: paired_delta(rows, candidate, baseline, name)
                             for name in ("noseLength", "nasalHeight", "tipProtrusion")},
    } for candidate, baselines in candidates_and_baselines.items() for baseline in baselines}
    output = {"dataset": "iBUG 3dMDLab real", "inputs": "same frozen two photo files used by UVFaceFusion and VGGTFace",
              "inputManifestSha256": fs["detectorInputManifestSha256"], "subjects": 4, "scanReferences": len(rows),
              "externalCorrectionTransfer": {"dataset": ast_transfer["trainingDataset"], "trainingSubjects": ast_transfer["trainingSubjects"],
                                              "rank": ast_transfer["trainingHyperparameters"]["rank"], "lambda": ast_transfer["trainingHyperparameters"]["lambda"],
                                              "3dmdLabAdaptation": False, "sourceSha256": ast_transfer["externalMeshSourceSha256"]},
              "anchorCorrectedTransfer": {"trainingDataset": anchor_corrected_transfer["trainingDataset"],
                                          "trainingSubjects": anchor_corrected_transfer["trainingSubjects"],
                                          "3dmdLabAdaptation": False,
                                          "inputManifestSha256": anchor_corrected_transfer["inputManifestSha256"]},
              "denseShapeCorrectionTransfer": {"trainingDataset": dense_shape_transfer["trainingDataset"],
                                                "trainingSubjects": dense_shape_transfer["trainingSubjects"],
                                                "3dmdLabAdaptation": False,
                                                "configuration": dense_shape_transfer["selectedTrainCvConfiguration"]},
              "twoViewDenseShapeCorrectionTransfer": {"trainingDataset": two_view_dense_transfer["trainingDataset"],
                                                       "trainingSubjects": two_view_dense_transfer["trainingSubjects"],
                                                       "3dmdLabAdaptation": False,
                                                       "configuration": two_view_dense_transfer["selectedTwoViewConfiguration"]},
              "twoViewVertexShrinkageTransfer": {"trainingDataset": two_view_vertex_shrinkage_transfer["trainingDataset"],
                                                   "trainingSubjects": two_view_vertex_shrinkage_transfer["trainingSubjects"],
                                                   "3dmdLabAdaptation": False,
                                                   "selectedCandidate": two_view_vertex_shrinkage_transfer["selectedCandidate"]},
              "twoViewNasalReprojectionTransfer": {"trainingDataset": two_view_nasal_reprojection_transfer["trainingDataset"],
                                                    "trainingSubjects": two_view_nasal_reprojection_transfer["trainingSubjects"],
                                                    "3dmdLabAdaptation": False,
                                                    "configuration": two_view_nasal_reprojection_transfer["configuration"],
                                                    "cameraProtocol": two_view_nasal_reprojection_transfer["cameraProtocol"],
                                                    "sharedFocalCameraSensitivity": two_view_nasal_reprojection_transfer["sharedFocalCameraSensitivity"]},
              "twoViewLocalNasalPatchTransfer": {"trainingDataset": two_view_local_nasal_patch_transfer["dataset"],
                                                  "trainingSubjects": two_view_local_nasal_patch_transfer["trainingSubjects"],
                                                  "selectedModel": two_view_local_nasal_patch_transfer["selectedModel"],
                                                  "selectedPatch": two_view_local_nasal_patch_transfer["selectedLocalNasalPatch"],
                                                  "3dmdLabAdaptation": False},
              "twoViewLocalNasalPatchDenseTransfer": {"liftingSelection": two_view_local_nasal_patch_dense_transfer["liftingSelection"],
                                                       "ratioWarpSource": two_view_local_nasal_patch_dense_transfer["ratioWarpSource"],
                                                       "3dmdLabAdaptation": False},
              "realdensefaceMultiobjectiveTransfer": {"trainingDataset": realdenseface_multiobjective_transfer["trainingDataset"],
                                                        "trainingSubjects": realdenseface_multiobjective_transfer["trainingSubjects"],
                                                        "configuration": realdenseface_multiobjective_transfer["configuration"],
                                                        "3dmdLabAdaptation": False,
                                                        "inputManifestSha256": realdenseface_multiobjective_transfer["inputManifestSha256"]},
              "nasalPatchTransfer": {"trainingDataset": nasal_patch_transfer["dataset"], "trainingSubjects": nasal_patch_transfer["trainingSubjects"],
                                     **nasal_patch_transfer["trainingHyperparameters"], "3dmdLabAdaptation": False,
                                     "trainingReplaySha256": nasal_patch_transfer["trainingReplaySha256"],
                                     "trainingTruthSha256": nasal_patch_transfer["trainingTruthSha256"]},
              "astCalibratedUvRatioWarp": {"astCalibration": "median of the seven outer-fold UVFaceFusion ratio multipliers in the frozen AST-Face five-view benchmark",
                                            "uvRatioMultiplier": uv_ratio_multiplier,
                                            "3dmdLabScanAdaptation": False,
                                            "warp": "smooth local alar endpoint deformation; sigma=0.12 times predicted inner-canthal distance"},
              "mixedCorrectionTransfer": {"model": mixed_transfer["model"], "trainingSubjects": mixed_transfer["trainingSubjects"],
                                           "rank": mixed_transfer["rank"], "lambda": mixed_transfer["lambda"],
                                           "3dmdLabAdaptation": False, "sourceSha256": mixed_transfer["inputSha256"]},
              "obliqueCorrectionTransfer": {"model": oblique_transfer["model"], "trainingSubjects": oblique_transfer["trainingSubjects"],
                                             "rank": oblique_transfer["rank"], "lambda": oblique_transfer["lambda"],
                                             "3dmdLabAdaptation": False, "sourceSha256": oblique_transfer["inputSha256"]},
              "surfaceProtocol": "Uniformly sample 30000 points on each predicted triangle mesh and scan mesh; seven-point similarity alignment by outer/inner canthi, mouth corners and chin (nasal points excluded); model landmarks are transferred from a common Face Studio neutral template to each baseline template without using scan nasal labels; report both (a) custom symmetric nearest-sample distance inside a 2-IWD nose mask and (b) central-face symmetric distance inside a scan-defined convex hull of jaw and brow landmarks with a fixed 1.25-IWD forehead extension; normalize both by IWD. These are scale-normalized shape diagnostics, not official ITWMM scores. The ratio-transferred Face Studio mesh uses a Gaussian endpoint warp with sigma=0.12 of its predicted inner-eye distance.",
              "noseLandmarkProtocol": "Face Studio bridge root (MediaPipe 168), anterior/pronasale tip (4) and subnasale (2) are mapped to LSFM 68-point scan landmarks 27, 30 and 33. Vertex 4 is used because Face Studio defines nose length from bridge root to vertex 4; vertex 1 is a lower tip/columella point. Dense baseline nasal points are transferred through neutral template correspondence after fitting their non-nasal alignment. Nose length, nasal height and tip projection from the scan eye plane are absolute errors normalized by IWD. These are custom sparse-landmark diagnostics, not official ITWMM scores.",
              "templateCorrespondenceDistances": {"UVFaceFusion": uv_correspondence_error, "VGGTFace": vgg_correspondence_error,
                                                   "UVFaceFusionNose": uv_nasal_correspondence_error, "VGGTFaceNose": vgg_nasal_correspondence_error},
              "officialMetric": False, "results": {"ratio": ratio_summary, "noseSurface": surface_summary, "faceSurface": face_surface_summary, "noseMeasurements": nose_metric_summary,
                                                     "noseMeasurementSignedBiasPercentIwd": nose_signed_bias_summary},
              "pairedComparisons": comparisons, "rows": rows,
              "limitations": ["Only four independent subjects, eight scan references.", "Seven-point similarity alignment removes global scale and pose error.", "Uniform sampled Chamfer is a custom local surface diagnostic, not the official ITWMM metric.", "Face Studio alignment uses predicted eye corners, mouth corners and chin; baseline alignment uses neutral-template transferred equivalents.", "MediaPipe detector consumes the full photos; baseline models use their released internal preprocessing."]}
    destination = output_path or (run_root / "3dmdlab-face-studio-surface-comparison.json")
    destination.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ratio": ratio_summary, "noseSurface": surface_summary,
                      "faceSurface": face_surface_summary, "output": str(destination)}, indent=2))


if __name__ == "__main__":
    mixed = Path(sys.argv[1]) if len(sys.argv) > 1 else MIXED_SHAPE_TRANSFER
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    main(mixed, output)
