"""Train a dense-UV-confidence-conditioned Face Studio mesh correction.

All feature and model choices use only official RealDenseFace train subjects.
The 11 complete validation subjects are used once for final mesh and ratio
scoring. UV confidence comes from the five saved per-view UVFaceFusion maps:
nearest atlas correspondence residual, view-to-view residual variation,
local inverse-map pixel spread, and valid-view count at every Face Studio
canonical vertex.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.spatial import cKDTree

from benchmark_uv_surface_projection import canonical_fs, project_template
from dense_ply_io import read_ply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
UV_ROOT = DATA / "dense-benchmark" / "uvfacefusion"
TRAIN_UV = UV_ROOT / "realdenseface-av256-train-all" / "subjects"
VALID_UV = UV_ROOT / "realdenseface-av256-validation-all" / "subjects"
TARGETS_PATH = DATA / "realdenseface-shape-correction-targets.json"
OUT_PATH = DATA / "realdenseface-dense-uv-correction-predictions.json"


def atlas_targets() -> tuple[np.ndarray, np.ndarray]:
    fs, _ = canonical_fs()
    uv_surface, faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uv_coords = np.load(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy",
                        allow_pickle=False)
    face_ids, barycentric, mapping_distance = project_template(fs, uv_surface, faces)
    targets = np.einsum("ij,ijk->ik", barycentric, uv_coords[faces[face_ids]])
    # The saved per-pixel maps use the UVFaceFusion/Pixel3DMM UV coordinates.
    # RealDenseFace scan-anchor UVs are stored after v'=1-v for transfer into
    # the RealDenseFace atlas, so do not apply that scan-atlas conversion here.
    return targets, mapping_distance


def dense_uv_features(subject: int, root: Path, targets: np.ndarray) -> np.ndarray:
    """Return 4 confidence features per canonical vertex from five UV maps."""
    distances, spreads = [], []
    for view in range(5):
        folder = root / str(subject)
        uv_map = np.load(folder / "uv" / f"{view}_uv.npy", allow_pickle=False)
        mask = np.load(folder / "mask" / f"{view}.npy", allow_pickle=False)
        yy, xx = np.nonzero(mask > .8)
        if len(xx) < 8:
            distances.append(np.full(len(targets), .1))
            spreads.append(np.full(len(targets), 32.))
            continue
        atlas_points = uv_map[yy, xx]
        distance, indices = cKDTree(atlas_points).query(targets, k=4)
        coords = np.stack((xx[indices], yy[indices]), axis=-1).astype(np.float64)
        radius = np.linalg.norm(coords - coords[:, :1], axis=2)
        weights = np.exp(-.5 * (distance / .006) ** 2 - .5 * (radius / 6) ** 2)
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-20)
        mean_pixel = np.sum(coords * weights[..., None], axis=1)
        spread = np.sqrt(np.sum(weights * np.sum((coords - mean_pixel[:, None]) ** 2, axis=2), axis=1))
        # Distances above .012 are outside the empirically supported inverse-map
        # neighborhood used by the existing UV landmark refinement.
        nearest = distance[:, 0].copy()
        nearest[nearest > .12] = .12
        distances.append(nearest)
        spreads.append(np.minimum(spread, 32.))
    d = np.asarray(distances)
    s = np.asarray(spreads)
    valid = d < .012
    return np.column_stack((d.mean(axis=0), d.std(axis=0), s.mean(axis=0), valid.sum(axis=0))).astype(np.float64)


def shape_basis(y: np.ndarray, rank: int = 50) -> tuple[np.ndarray, np.ndarray]:
    mean = y.mean(axis=0)
    _, _, vt = np.linalg.svd(y - mean, full_matrices=False)
    return mean, vt[:min(rank, len(y) - 1)]


def project(shape: tuple[np.ndarray, np.ndarray], x: np.ndarray) -> np.ndarray:
    mean, components = shape
    return (x - mean) @ components.T


def fit_model(x: np.ndarray, y: np.ndarray, cues: np.ndarray, penalty: float,
              cue_mode: str, rank: int = 50) -> dict:
    shape = shape_basis(y, rank)
    px, py = project(shape, x), project(shape, y)
    if cue_mode == "coordinates":
        raw = px
    elif cue_mode == "uv_mean":
        raw = np.column_stack((px, cues[:, :, 0]))
    elif cue_mode == "uv_full":
        raw = np.column_stack((px, cues.reshape(len(cues), -1)))
    else:
        raise ValueError(cue_mode)
    mean, sd = raw.mean(axis=0), raw.std(axis=0)
    sd = np.maximum(sd, 1e-8)
    z = (raw - mean) / sd
    target_mean = py.mean(axis=0)
    gram = z @ z.T + penalty * np.eye(len(z))
    dual = solve(gram, py - target_mean, assume_a="pos", check_finite=False)
    return {"shape": shape, "mean": mean, "sd": sd, "target_mean": target_mean,
            "z_train": z, "dual": dual, "cue_mode": cue_mode}


def predict(model: dict, x: np.ndarray, cues: np.ndarray) -> np.ndarray:
    px = project(model["shape"], x)
    mode = model["cue_mode"]
    if mode == "coordinates":
        raw = px
    elif mode == "uv_mean":
        raw = np.column_stack((px, cues[:, :, 0]))
    else:
        raw = np.column_stack((px, cues.reshape(len(cues), -1)))
    z = (raw - model["mean"]) / model["sd"]
    coefficients = model["target_mean"] + z @ model["z_train"].T @ model["dual"]
    return model["shape"][0] + coefficients @ model["shape"][1]


def vertex_error(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.linalg.norm((pred - truth).reshape(-1, 468, 3), axis=2).mean() * 10.)


def measurements(points: np.ndarray) -> dict[str, float]:
    p = np.asarray(points, dtype=np.float64).reshape(468, 3)
    distance = lambda a, b: float(np.linalg.norm(p[a] - p[b]))
    width = distance(129, 358)
    inner_eye = distance(133, 362)
    length = distance(168, 4)
    height = distance(168, 2)
    return {"alarWidthCm": width, "innerCanthalDistanceCm": inner_eye,
            "noseWidthOverInnerCanthal": width / inner_eye,
            "noseLengthCm": length, "noseLengthOverInnerCanthal": length / inner_eye,
            "nasalHeightCm": height, "nasalHeightOverInnerCanthal": height / inner_eye,
            "noseDepthCm": float(abs(p[4, 2] - p[168, 2])),
            "noseDepthOverInnerCanthal": float(abs(p[4, 2] - p[168, 2]) / inner_eye)}


def write_ply(path: Path, points: np.ndarray, triangles: np.ndarray) -> None:
    vertices = np.asarray(points, dtype=np.float64).reshape(468, 3)
    faces = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write("ply\nformat ascii 1.0\n")
        stream.write(f"element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n")
        stream.write(f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
        np.savetxt(stream, vertices, fmt="%.8f %.8f %.8f")
        for face in faces:
            stream.write(f"3 {face[0]} {face[1]} {face[2]}\n")


def main() -> None:
    target_data = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))
    train_rows = target_data["datasets"]["train"]["rows"]
    validation_rows = target_data["datasets"]["validation"]["rows"]
    targets, mapping_distance = atlas_targets()
    train_cues = np.asarray([dense_uv_features(int(r["subject"]), TRAIN_UV, targets) for r in train_rows])
    val_cues = np.asarray([dense_uv_features(int(r["subject"]), VALID_UV, targets) for r in validation_rows])
    x = np.asarray([r["positionsCm"] for r in train_rows], dtype=np.float64)
    y = np.asarray([r["targetPositionsCm"] for r in train_rows], dtype=np.float64)
    vx = np.asarray([r["positionsCm"] for r in validation_rows], dtype=np.float64)
    vy = np.asarray([r["targetPositionsCm"] for r in validation_rows], dtype=np.float64)
    subjects = np.asarray([int(r["subject"]) for r in train_rows])

    candidates = []
    folds = 5
    for mode in ("coordinates", "uv_mean", "uv_full"):
        for penalty in (.1, 1., 10., 100.):
            errors = []
            for fold in range(folds):
                fit = np.flatnonzero(subjects % folds != fold)
                held = np.flatnonzero(subjects % folds == fold)
                model = fit_model(x[fit], y[fit], train_cues[fit], penalty, mode)
                prediction = predict(model, x[held], train_cues[held])
                errors.extend(np.linalg.norm((prediction - y[held]).reshape(-1, 468, 3), axis=2).mean(axis=1) * 10.)
            candidates.append({"mode": mode, "ridge": penalty,
                               "meanVertexErrorMm": float(np.mean(errors)),
                               "subjectFoldCount": folds})
    candidates.sort(key=lambda r: r["meanVertexErrorMm"])
    selected = candidates[0]
    selected_model = fit_model(x, y, train_cues, selected["ridge"], selected["mode"])
    baseline_model = fit_model(x, y, np.zeros_like(train_cues), 1., "coordinates")
    corrected = predict(selected_model, vx, val_cues)
    coordinate_corrected = predict(baseline_model, vx, np.zeros_like(val_cues))
    _, triangles = canonical_fs()
    mesh_directory = DATA / "realdenseface-dense-uv-correction-meshes"
    mesh_directory.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, source in enumerate(validation_rows):
        target_measurements = measurements(vy[i])
        mesh_path = mesh_directory / f"subject-{int(source['subject']):03d}.ply"
        write_ply(mesh_path, corrected[i], triangles)
        rows.append({**source,
                     "coordinateCorrectedPositionsCm": coordinate_corrected[i].tolist(),
                     "blendedPositionsCm": corrected[i].tolist(),
                     "triangles": triangles.tolist(),
                     "meshPly": str(mesh_path.relative_to(DATA)),
                     "meshMeasurements": {
                         "raw": measurements(vx[i]),
                         "coordinateOnlyCorrection": measurements(coordinate_corrected[i]),
                         "denseUvSelected": measurements(corrected[i]),
                         "registeredTargetMappedToFaceStudioTopology": target_measurements},
                     "denseUvFeatureSummary": {
                         "meanNearestAtlasResidual": float(val_cues[i, :, 0].mean()),
                         "meanViewVariation": float(val_cues[i, :, 1].mean()),
                         "meanLocalPixelSpread": float(val_cues[i, :, 2].mean()),
                         "meanSupportedViews": float(val_cues[i, :, 3].mean())}})
    result = {
        "dataset": "RealDenseFace-Ava256 held-out validation",
        "trainingSubjects": len(train_rows), "validationSubjects": len(validation_rows),
        "method": "Rank-50 scan-supervised PCA correction with per-vertex dense UV inverse-map residual, view variation, pixel spread and supported-view features from five official UVFaceFusion maps.",
        "protocol": "Feature representation and ridge penalty selected by five-fold subject-held-out CV over the 232 official training subjects. All 11 complete official validation subjects remain excluded from selection. Output retains the 468-point mesh topology; measurements are calculated from predicted 3D vertices.",
        "atlasMappingDistanceCanonicalUnits": {
            "median": float(np.median(mapping_distance)),
            "p90": float(np.quantile(mapping_distance, .9)),
            "max": float(np.max(mapping_distance))},
        "selected": selected, "candidates": candidates,
        "coordinateOnlyControlOofMm": next(c["meanVertexErrorMm"] for c in candidates if c["mode"] == "coordinates" and c["ridge"] == 1.),
        "rows": rows,
    }
    OUT_PATH.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT_PATH), "trainingSubjects": len(train_rows),
                      "validationSubjects": len(validation_rows), "selected": selected,
                      "coordinateOnlyControlOofMm": result["coordinateOnlyControlOofMm"],
                      "candidateCount": len(candidates), "mappingMedian": float(np.median(mapping_distance))}, indent=2))


if __name__ == "__main__":
    main()
