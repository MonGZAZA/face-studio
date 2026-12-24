"""Test projected UVFaceFusion 3D geometry as a scan-correction input cue."""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
from scipy.linalg import solve
from dense_ply_io import read_ply
from score_3dmdlab_surface import transform_mesh
from score_realdenseface_anchor_corrected_shape import corrected_target, ratio
from score_realdenseface_dense_uv_correction import TARGETS_PATH, fit_model, predict, measurements, write_ply
from score_realdenseface_shape_correction_surface import similarity_transform
from benchmark_uv_surface_projection import project_template

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
UV_ROOT = DATA / "dense-benchmark" / "uvfacefusion" / "realdenseface-av256-train-all" / "subjects"
UV_VAL_ROOT = DATA / "dense-benchmark" / "uvfacefusion" / "realdenseface-av256-validation-all" / "subjects"
BASELINE = DATA / "realdenseface-anchor-corrected-shape-predictions.json"
OUT = DATA / "realdenseface-anchor-corrected-dense-shape-cues-predictions.json"
FOLDS = 5
PENALTIES = (.1, 1., 10., 100.)
MODES = ("coordinates", "coordinates_plus_dense_shape", "coordinates_plus_dense_residual")
STABLE = np.asarray([33, 133, 362, 263, 61, 291, 152], dtype=np.int64)


def canonical_fs() -> tuple[np.ndarray, np.ndarray]:
    source = (ROOT / "src/data/canonicalFace.ts").read_text(encoding="utf-8")
    p = re.search(r"CANONICAL_POSITIONS\s*=\s*new Float32Array\(\[([^\]]+)", source)
    f = re.search(r"CANONICAL_TRIANGLES\s*=\s*new Uint16Array\(\[([^\]]+)", source)
    if p is None or f is None:
        raise RuntimeError("Cannot read Face Studio canonical template")
    return (np.fromstring(p.group(1), sep=",").reshape(468, 3),
            np.fromstring(f.group(1), sep=",", dtype=np.int64).reshape(-1, 3))


def dense_shape(subject: int, root: Path, face_ids: np.ndarray, bary: np.ndarray,
                fs_prediction: np.ndarray, uv_faces: np.ndarray) -> np.ndarray:
    vertices, faces = read_ply(root / str(subject) / "result.ply")
    if not np.array_equal(faces, uv_faces):
        raise ValueError(f"UVFaceFusion topology mismatch for subject {subject}")
    mapped = np.einsum("ij,ijk->ik", bary, vertices[faces[face_ids]])
    return transform_mesh(mapped, mapped[STABLE], fs_prediction[STABLE])


def make_features(x: np.ndarray, dense: np.ndarray, mode: str,
                  target_mean: np.ndarray, basis: np.ndarray) -> np.ndarray:
    px = (x - target_mean) @ basis.T
    if mode == "coordinates":
        return px
    if mode == "coordinates_plus_dense_shape":
        return np.column_stack((px, dense.reshape(len(dense), -1)))
    if mode == "coordinates_plus_dense_residual":
        residual = dense - x.reshape(-1, 468, 3)
        return np.column_stack((px, residual.reshape(len(residual), -1)))
    raise ValueError(mode)


def fit_model(x_fit: np.ndarray, y_fit: np.ndarray, dense_fit: np.ndarray,
              mode: str, penalty: float, rank: int = 50,
              vertex_weights: np.ndarray | None = None) -> dict:
    # Optional region weighting changes the learned PCA basis and the ridge
    # target space. Inputs, dense cues and outputs share this coordinate scale;
    # inverse scaling restores ordinary mesh coordinates at prediction time.
    if vertex_weights is None:
        coordinate_scale = np.ones(y_fit.shape[1], dtype=np.float64)
    else:
        weights = np.asarray(vertex_weights, dtype=np.float64).reshape(-1)
        if len(weights) * 3 != y_fit.shape[1] or np.any(weights <= 0):
            raise ValueError("vertex_weights must contain one positive value per mesh vertex")
        coordinate_scale = np.repeat(np.sqrt(weights), 3)
    x_fit_weighted = x_fit * coordinate_scale
    y_fit_weighted = y_fit * coordinate_scale
    dense_fit_weighted = dense_fit * coordinate_scale.reshape(468, 3)
    target_mean = y_fit_weighted.mean(axis=0)
    _, _, vt = np.linalg.svd(y_fit_weighted - target_mean, full_matrices=False)
    basis = vt[:min(rank, len(y_fit) - 1)]
    coefficients = (y_fit_weighted - target_mean) @ basis.T
    features_fit = make_features(x_fit_weighted, dense_fit_weighted, mode, target_mean, basis)
    feature_mean, feature_sd = features_fit.mean(axis=0), np.maximum(features_fit.std(axis=0), 1e-8)
    z_fit = (features_fit - feature_mean) / feature_sd
    coeff_mean = coefficients.mean(axis=0)
    dual = solve(z_fit @ z_fit.T + penalty * np.eye(len(z_fit)),
                 coefficients - coeff_mean, assume_a="pos", check_finite=False)
    return {"targetMean": target_mean, "basis": basis, "featureMean": feature_mean,
            "featureSd": feature_sd, "zFit": z_fit, "coeffMean": coeff_mean,
            "dual": dual, "mode": mode, "coordinateScale": coordinate_scale}


def predict(model: dict, x_test: np.ndarray, dense_test: np.ndarray) -> np.ndarray:
    scale = model.get("coordinateScale", np.ones(x_test.shape[1], dtype=np.float64))
    feature = make_features(x_test * scale, dense_test * scale.reshape(468, 3),
                            model["mode"], model["targetMean"], model["basis"])
    z_test = (feature - model["featureMean"]) / model["featureSd"]
    coeff = model["coeffMean"] + z_test @ model["zFit"].T @ model["dual"]
    return (model["targetMean"] + coeff @ model["basis"]) / scale


def main() -> None:
    data = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))
    tr, va = data["datasets"]["train"]["rows"], data["datasets"]["validation"]["rows"]
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    fs_template, _ = canonical_fs()
    face_ids, bary, mapping_dist = project_template(fs_template, uv_template, uv_faces)
    x = np.asarray([r["positionsCm"] for r in tr], dtype=np.float64)
    vx = np.asarray([r["positionsCm"] for r in va], dtype=np.float64)
    y = np.asarray([corrected_target(r).reshape(-1) for r in tr], dtype=np.float64)
    vy = np.asarray([corrected_target(r).reshape(-1) for r in va], dtype=np.float64)
    dense_train = np.asarray([dense_shape(int(r["subject"]), UV_ROOT, face_ids, bary,
                                         np.asarray(r["positionsCm"]).reshape(468, 3), uv_faces) for r in tr])
    dense_val = np.asarray([dense_shape(int(r["subject"]), UV_VAL_ROOT, face_ids, bary,
                                       np.asarray(r["positionsCm"]).reshape(468, 3), uv_faces) for r in va])
    subjects = np.asarray([int(r["subject"]) for r in tr])
    ref_ratio = np.asarray([r["referenceRatio"] for r in tr], dtype=np.float64)

    candidates = []
    for mode in MODES:
        for penalty in PENALTIES:
            errors, ratio_errors = [], []
            for fold in range(FOLDS):
                fit = np.flatnonzero(subjects % FOLDS != fold)
                held = np.flatnonzero(subjects % FOLDS == fold)
                model = fit_model(x[fit], y[fit], dense_train[fit], mode, penalty, rank=50)
                pred = predict(model, x[held], dense_train[held])
                errors.extend(np.linalg.norm((pred-y[held]).reshape(-1, 468, 3), axis=2).mean(axis=1)*10.)
                ratio_errors.extend(np.abs(np.asarray([ratio(p) for p in pred]) / ref_ratio[held] - 1)*100)
            candidates.append({"mode": mode, "ridge": penalty,
                               "oofWholeVertexErrorMm": float(np.mean(errors)),
                               "oofScanAnchorRatioMapePercent": float(np.mean(ratio_errors))})
    selected = min(candidates, key=lambda c: c["oofWholeVertexErrorMm"])
    model = fit_model(x, y, dense_train, selected["mode"], selected["ridge"], rank=50)
    prediction = predict(model, vx, dense_val)
    control_model = fit_model(x, y, dense_train, "coordinates", 10., rank=50)
    val_control = predict(control_model, vx, dense_val)

    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    base_by = {int(r["subject"]): r for r in base["rows"]}
    outdir = DATA / "realdenseface-anchor-corrected-dense-shape-cue-meshes"
    outdir.mkdir(exist_ok=True)
    rows = []
    for i, source in enumerate(va):
        subject = int(source["subject"])
        if not np.allclose(vx[i], base_by[subject]["positionsCm"], atol=1e-9, rtol=0):
            raise ValueError(f"Validation Face Studio source mismatch for {subject}")
        path = outdir / f"subject-{subject:03d}.ply"
        write_ply(path, prediction[i], canonical_fs()[1])
        rows.append({**base_by[subject],
                     "coordinateCorrectedPositionsCm": val_control[i].tolist(),
                     "blendedPositionsCm": prediction[i].tolist(),
                     "denseShapeCuePositionsCm": prediction[i].tolist(),
                     "targetPositionsCm": vy[i].tolist(),
                     "meshPly": str(path.relative_to(DATA)),
                     "meshMeasurements": {**base_by[subject]["meshMeasurements"],
                         "denseShapeCueSelected": measurements(prediction[i])}})
    output = {"dataset": "RealDenseFace-Ava256 held-out validation", "trainingSubjects": len(tr),
              "validationSubjects": len(va),
              "method": "Face Studio coordinates with or without the UVFaceFusion 3D mesh transferred onto Face Studio topology by canonical barycentric mapping; per-subject non-nasal similarity alignment; rank-50 scan-target PCA ridge corrector.",
              "alignment": "Each UVFaceFusion mapped surface is similarity-aligned to its paired Face Studio mesh using seven stable non-nasal landmarks. No scan data enters cue construction.",
              "selectionProtocol": "Five-fold subject-held-out CV on 232 train subjects selects input mode and ridge by whole-vertex target error. Validation labels are excluded from selection.",
              "selected": selected, "candidateScores": candidates,
              "mappingDistanceCanonicalUnits": {"mean": float(mapping_dist.mean()), "p95": float(np.quantile(mapping_dist, .95))},
              "rows": rows}
    OUT.write_text(json.dumps(output, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selected": selected,
                      "coordinateOnlyRank50Ridge10": next(c for c in candidates if c["mode"] == "coordinates" and c["ridge"] == 10.),
                      "candidateCount": len(candidates), "validationMeshes": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
