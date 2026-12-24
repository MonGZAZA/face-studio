"""Score official Pixel3DMM UV inversion against AST render geometry.

The metric is endpoint reprojection error only. It uses the known AST render
camera settings and registered landmark mesh for a diagnostic of dense UV
correspondence, not a dense 3-D scan score.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from dense_ply_io import read_ply
from score_dense_benchmark import reference_anchors


ENDPOINTS = (129, 358, 133, 362)
IMAGE = 640.0
DISTANCE = 35.0
FOCAL = (IMAGE / 2.0) / np.tan(np.deg2rad(45.0) / 2.0)


def project(points: np.ndarray, yaw: float, pitch: float) -> np.ndarray:
    p = points.copy()
    p[:, 0] -= p[:, 0].mean()
    p[:, 1] -= p[:, 1].mean()
    a, b = np.deg2rad(yaw), np.deg2rad(pitch)
    x, y, z = p.T
    z1 = -np.sin(a) * x + np.cos(a) * z
    rx = np.cos(a) * x + np.sin(a) * z
    ry = np.cos(b) * y - np.sin(b) * z1
    rz = np.sin(b) * y + np.cos(b) * z1
    denom = DISTANCE - rz
    return np.column_stack((FOCAL * rx / denom + IMAGE / 2.0,
                            IMAGE / 2.0 - FOCAL * ry / denom))


def invert_uv(uv_map: np.ndarray, mask: np.ndarray, targets: np.ndarray) -> np.ndarray:
    yy, xx = np.where(mask > .70)
    values = uv_map[yy, xx]
    distance, index = cKDTree(values).query(targets, k=8)
    coords = np.stack((xx[index], yy[index]), axis=-1)
    radius = np.linalg.norm(coords - coords[:, :1], axis=2)
    weights = np.exp(-.5 * (distance / .006) ** 2 - .5 * (radius / 6.0) ** 2)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-20)
    pixels = (coords * weights[..., None]).sum(axis=1)
    pixels[distance[:, 0] > .012] = np.nan
    # The UV maps are 512 square versions of the 640 square AST crops.
    return (pixels + .5) * (IMAGE / uv_map.shape[0]) - .5


def main() -> None:
    data = Path("research-data")
    template, faces = read_ply(data / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    uvs = np.load(data / "UVFaceFusion/assets/canonical_mesh_flame_uvs.npy")
    target_uv = np.asarray([a["uv"] for a in reference_anchors(template, faces, uvs)])
    registered = np.fromfile(data / "ast-face/registered.f32", dtype="<f4").reshape(-1, 468, 3)
    baseline = json.loads((data / "ast-face-five-photo-ratio-baseline.json").read_text())
    rows = []
    for item in baseline["rows"]:
        subject = int(item["subject"])
        folder = data / "dense-benchmark/uvfacefusion/all/subjects" / str(subject)
        uv_path = folder / "uv/0_uv.npy"
        mask_path = folder / "mask/0.npy"
        if not uv_path.exists() or subject >= len(registered):
            continue
        predicted = invert_uv(np.load(uv_path), np.load(mask_path), target_uv)
        truth = project(registered[subject][list(ENDPOINTS)], item["views"][0]["yawDeg"], item["views"][0]["pitchDeg"])
        error = np.linalg.norm(predicted - truth, axis=1)
        valid = np.isfinite(error)
        rows.append({"subject": subject, "valid_endpoints": int(valid.sum()),
                     "mean_endpoint_error_px": float(np.mean(error[valid])) if valid.any() else None,
                     "median_endpoint_error_px": float(np.median(error[valid])) if valid.any() else None,
                     "predicted_pixels": predicted.tolist(), "truth_pixels": truth.tolist()})
    errors = np.asarray([r["mean_endpoint_error_px"] for r in rows if r["mean_endpoint_error_px"] is not None])
    result = {
        "protocol": "Pixel3DMM UV inversion versus AST registered-landmark render projection; endpoint-only 2D diagnostic",
        "subjects": len(rows), "valid_subjects": int(len(errors)),
        "mean_endpoint_error_px": float(errors.mean()),
        "median_endpoint_error_px": float(np.median(errors)),
        "p90_endpoint_error_px": float(np.quantile(errors, .9)),
        "rows": rows,
        "note": "This does not measure 3-D mesh accuracy; AST registration and render camera parameters define the 2-D reference.",
    }
    out = data / "pixel3dmm-uv-ast-correspondence.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("subjects", "valid_subjects", "mean_endpoint_error_px", "median_endpoint_error_px", "p90_endpoint_error_px")}, indent=2))


if __name__ == "__main__":
    main()
