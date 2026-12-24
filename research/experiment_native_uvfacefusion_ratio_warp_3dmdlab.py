"""Apply the frozen local width-ratio prediction on native UVFaceFusion meshes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from benchmark_uv_surface_projection import project_template
from dense_ply_io import TriangleMesh, read_ply, write_ply
from experiment_surface_mesh_uv_ratio_hybrid import mesh_quality
from experiment_two_view_uvbase_component_ratio_hybrid import feat, fit, pred
from score_3dmdlab_face_studio_surface import template_point_correspondences
from score_dense_benchmark import measure, reference_anchors
from score_realdenseface_dense_surface_shape_cues import canonical_fs, dense_shape

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
UV_RATIO_MODEL = DATA / "two-view-uvbase-component-ratio-hybrid.json"
TRAIN_TARGETS = DATA / "realdenseface-two-view-shape-targets.json"
TRAIN_UV_ROOT = DATA / "dense-benchmark" / "uvfacefusion" / "realdenseface-two-view-train-all" / "subjects"
FS_INPUTS = DATA / "3dmdlab-face-studio-meshes.json"
UV_ROOT = DATA / "dense-benchmark" / "uvfacefusion" / "3dmdlab-real-all" / "subjects"
OUT = DATA / "3dmdlab-native-uvfacefusion-ratio-warp.json"
MESH_DIR = DATA / "3dmdlab-native-uvfacefusion-ratio-warp-meshes"


def local_width_warp(vertices: np.ndarray, faces: np.ndarray, anchors: list[dict],
                     target_ratio: float, sigma_factor: float) -> tuple[np.ndarray, float]:
    """Solve a smooth native-topology alar displacement for an exact target ratio."""
    points = measure(vertices, anchors)[1]
    right, left, eye_right, eye_left = points
    eye_width = float(np.linalg.norm(eye_right - eye_left))
    current_width = float(np.linalg.norm(right - left))
    center = (right + left) * 0.5
    scale = float(target_ratio) * eye_width / max(current_width, 1e-12)
    shift_right = (right - center) * (scale - 1.0)
    shift_left = (left - center) * (scale - 1.0)
    sigma = max(float(sigma_factor) * eye_width, 1e-8)
    wr = np.exp(-np.sum((vertices - right) ** 2, axis=1) / (2 * sigma * sigma))[:, None]
    wl = np.exp(-np.sum((vertices - left) ** 2, axis=1) / (2 * sigma * sigma))[:, None]
    displacement = wr * shift_right + wl * shift_left

    def value(alpha: float) -> float:
        candidate = vertices + alpha * displacement
        return float(measure(candidate, anchors)[0] - target_ratio)

    f0 = value(0.0)
    if abs(f0) < 1e-10:
        return vertices.copy(), 0.0
    # The constructed displacement points toward the requested target ratio:
    # outward if too narrow and inward if too wide.
    direction = 1.0
    upper = 1.0
    for _ in range(20):
        if value(direction * upper) * f0 <= 0:
            break
        upper *= 2.0
    else:
        raise ValueError("Could not bracket the native-topology ratio warp")
    alpha = brentq(value, 0.0, direction * upper, xtol=1e-10)
    output = vertices + alpha * displacement
    return output, float(alpha)


def main() -> None:
    transfer = json.loads(UV_RATIO_MODEL.read_text(encoding="utf-8"))
    inputs = json.loads(FS_INPUTS.read_text(encoding="utf-8"))
    ratio_by_subject = {int(row["subject"]): row for row in transfer["externalRows"]}
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uvs = np.load(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    uv_anchors = reference_anchors(uv_template, uv_faces, uvs)
    fs_template, _ = canonical_fs()
    face_ids, bary, mapping_distance = project_template(fs_template, uv_template, uv_faces)

    # Select how strongly to apply the learned ratio correction using only
    # subject-held-out RealDenseFace training predictions. The 3dMDLab scans
    # are not loaded until the fixed external scoring stage.
    train_data = json.loads(TRAIN_TARGETS.read_text(encoding="utf-8"))
    train_rows = train_data["datasets"]["train"]["rows"]
    selected_ridge = float(transfer["selected"]["ridge"])
    train_ids = np.asarray([int(r["subject"]) for r in train_rows])
    train_meshes = []
    train_native_ratios = []
    for train_row in train_rows:
        raw = np.asarray(train_row["positionsCm"], dtype=np.float64).reshape(468, 3)
        dense = dense_shape(int(train_row["subject"]), TRAIN_UV_ROOT, face_ids, bary, raw, uv_faces)
        train_meshes.append(raw + 0.5 * (dense - raw))
        native, _ = read_ply(TRAIN_UV_ROOT / str(int(train_row["subject"])) / "result.ply")
        train_native_ratios.append(float(measure(native, uv_anchors)[0]))
    train_features = np.asarray([feat(mesh) for mesh in train_meshes])
    train_log_targets = np.log(np.asarray([r["referenceRatio"] for r in train_rows], dtype=np.float64))
    train_native_ratios = np.asarray(train_native_ratios, dtype=np.float64)
    oof_model_ratio = np.zeros(len(train_rows), dtype=np.float64)
    for fold in range(5):
        fit_ids = np.flatnonzero(train_ids % 5 != fold)
        held_ids = np.flatnonzero(train_ids % 5 == fold)
        model = fit(train_features[fit_ids], train_log_targets[fit_ids], selected_ridge)
        oof_model_ratio[held_ids] = pred(model, train_features[held_ids])
    alpha_rows = []
    for alpha in np.linspace(0.0, 1.0, 21):
        blended_ratio = np.exp(np.log(train_native_ratios) + alpha *
                               (np.log(oof_model_ratio) - np.log(train_native_ratios)))
        mape = float(np.mean(np.abs(blended_ratio / np.exp(train_log_targets) - 1.0) * 100.0))
        alpha_rows.append({"alpha": float(alpha), "oofRatioMapePercent": mape})
    selected_alpha = min(alpha_rows, key=lambda r: r["oofRatioMapePercent"])
    stable_ids = (33, 133, 362, 263, 61, 291, 152)
    _, uv_template_anchor_points = measure(uv_template, uv_anchors)
    uv_stable_faces, uv_stable_weights, _ = template_point_correspondences(
        fs_template, uv_template, uv_faces, fs_template[np.asarray((129, 358, 133, 362))],
        uv_template_anchor_points, stable_ids)
    uv_nasal_faces, uv_nasal_weights, _ = template_point_correspondences(
        fs_template, uv_template, uv_faces, fs_template[np.asarray((129, 358, 133, 362))],
        uv_template_anchor_points, (168, 4, 2))

    MESH_DIR.mkdir(exist_ok=True)
    rows = []
    for row in inputs["rows"]:
        subject = int(row["subject"])
        prediction = ratio_by_subject[subject]
        fs_source = np.asarray(row["geometry"]["positionsCm"], dtype=np.float64).reshape(468, 3)
        mapped = dense_shape(subject, UV_ROOT, face_ids, bary, fs_source, uv_faces)
        template_path = UV_ROOT / str(subject) / "result.ply"
        native, native_faces = read_ply(template_path)
        # The transfer ratio is predicted from the same frozen two-view hybrid
        # features as before. Only the output surface topology/base is changed.
        native_ratio = float(measure(native, uv_anchors)[0])
        target_ratio = float(np.exp(np.log(native_ratio) + selected_alpha["alpha"] *
                                    (np.log(float(prediction["predictedRatio"])) - np.log(native_ratio))))
        corrected, alpha = local_width_warp(
            native, native_faces, uv_anchors, target_ratio,
            float(transfer["selected"]["sigmaEyeWidth"]))
        actual_ratio, points = measure(corrected, uv_anchors)
        if abs(actual_ratio - target_ratio) > 1e-7:
            raise ValueError(f"Ratio warp failed for subject {subject}: {actual_ratio}")
        mesh_path = MESH_DIR / f"subject-{subject:02d}.ply"
        write_ply(mesh_path, TriangleMesh(corrected, native_faces))
        rows.append({
            "subject": subject,
            "inputSha256": row["inputSha256"],
            "frozenRatioPrediction": float(prediction["predictedRatio"]),
            "nativeUvRatio": native_ratio,
            "shrunkRatioTarget": target_ratio,
            "ratio": float(actual_ratio),
            "ratioAnchorPointsCm": points.tolist(),
            "landmarkDisplacementScale": alpha,
            "meshQuality": mesh_quality(native, corrected, native_faces),
            "nativeMeshVertexCount": int(len(native)),
            "nativeMeshFaceCount": int(len(native_faces)),
            "positionsCm": corrected.reshape(-1).tolist(),
            "meshPly": str(mesh_path.relative_to(DATA)),
            "mapped468SurfaceForControl": mapped.reshape(-1).tolist(),
        })
    result = {
        "method": "native UVFaceFusion surface plus frozen RealDenseFace scan-trained local alar ratio warp",
        "externalSubjects": len(rows),
        "trainingData": "RealDenseFace-Ava256 two-view train split only for ratio model and warp-radius selection",
        "sigmaEyeWidth": float(transfer["selected"]["sigmaEyeWidth"]),
        "trainOnlyShrinkageSelection": {"trainingSubjects": len(train_rows),
                                        "selectedAlpha": selected_alpha,
                                        "candidateSweep": alpha_rows,
                                        "protocol": "Five-fold subject-held-out ratio predictions; alpha minimizes OOF ratio MAPE against scan-derived training ratios."},
        "externalScanAdaptation": False,
        "topology": "Native UVFaceFusion topology; no 468-point projection is used in the output mesh",
        "ratioPredictorInput": "Frozen prediction from the prior two-view UV-base component-ratio model; no 3dMDLab labels used",
        "canonicalMappingDistanceUnits": {"mean": float(np.mean(mapping_distance)),
                                           "p95": float(np.quantile(mapping_distance, .95))},
        "rows": rows,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "subjects": len(rows),
                      "vertexCounts": [r["nativeMeshVertexCount"] for r in rows],
                      "ratioPrediction": [r["ratio"] for r in rows],
                      "warpScales": [r["landmarkDisplacementScale"] for r in rows]}, indent=2))


if __name__ == "__main__":
    main()
