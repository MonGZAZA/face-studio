"""Select spatial lifting settings using only subject-held-out RealDenseFace predictions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from experiment_two_view_uvfacefusion_local_nasal_patch_3dmdlab import (
    BETAS, NOSE, NASAL_RATIO_KEYS, SIGMAS, local_patch, ratio_errors, joint_objective,
)
from score_3dmdlab_surface import transform_mesh
from score_realdenseface_anchor_corrected_shape import corrected_target
from score_realdenseface_dense_surface_shape_cues import canonical_fs, dense_shape, fit_model, predict

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TARGETS = DATA / "realdenseface-two-view-shape-targets.json"
UV_ROOT = DATA / "dense-benchmark" / "uvfacefusion" / "realdenseface-two-view-train-all" / "subjects"
OUT = DATA / "two-view-uvfacefusion-local-nasal-patch-dense-lift-selection.json"
RANK, RIDGE = 75, 10.0
K_VALUES = (1, 2, 4, 8)
SOFTENING_IOD = (0.005, 0.015, 0.025, 0.05, 0.1)
STABLE = np.asarray((33, 133, 362, 263, 61, 291, 152), dtype=np.int64)


def lift(base_dense: np.ndarray, displacement: np.ndarray, distances: np.ndarray,
         indices: np.ndarray, k: int, softening: float) -> np.ndarray:
    d, ix = distances[:, :k], indices[:, :k]
    epsilon = max(float(softening), 1e-9)
    weights = 1.0 / (d * d + epsilon * epsilon)
    weights /= weights.sum(axis=1, keepdims=True)
    return base_dense + np.sum(displacement[ix] * weights[:, :, None], axis=1)


def main() -> None:
    data = json.loads(TARGETS.read_text(encoding="utf-8"))
    rows = data["datasets"]["train"]["rows"]
    y = np.asarray([corrected_target(row).reshape(-1) for row in rows])
    fs, _ = canonical_fs()
    uv, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    face_ids, bary, _ = project_template(fs, uv, uv_faces)
    x = np.asarray([
        dense_shape(int(row["subject"]), UV_ROOT, face_ids, bary,
                    np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3), uv_faces)
        for row in rows
    ])

    # Keep the upstream residual model fixed at its previously selected rank/ridge.
    # Every residual used below is predicted by a model that did not train on that subject.
    subject_ids = np.asarray([int(row["subject"]) for row in rows])
    oof = np.zeros((len(rows), 1404), dtype=np.float64)
    fold_counts = []
    for fold in range(5):
        fit_ids = np.flatnonzero(subject_ids % 5 != fold)
        hold_ids = np.flatnonzero(subject_ids % 5 == fold)
        model = fit_model(x[fit_ids].reshape(len(fit_ids), -1), y[fit_ids], x[fit_ids],
                          "coordinates", RIDGE, rank=RANK)
        oof[hold_ids] = predict(model, x[hold_ids].reshape(len(hold_ids), -1), x[hold_ids])
        fold_counts.append({"fold": fold, "train": int(len(fit_ids)), "heldOut": int(len(hold_ids))})
    oof = oof.reshape(-1, 468, 3)
    targets = y.reshape(-1, 468, 3)
    bases = x.reshape(-1, 468, 3)
    patched = np.asarray([local_patch(b, p, 0.35, 1.0) for b, p in zip(bases, oof, strict=True)])
    patch_displacements = patched - bases

    configurations: dict[tuple[int, float], dict[str, list[float]]] = {}
    for k in K_VALUES:
        for softening_iod in SOFTENING_IOD:
            config = {"whole": [], "nose": [], **{name: [] for name in NASAL_RATIO_KEYS}}
            configurations[(k, softening_iod)] = config

    for i, row in enumerate(rows):
        subject = int(row["subject"])
        uv_vertices, faces = read_ply(UV_ROOT / str(subject) / "result.ply")
        if not np.array_equal(faces, uv_faces):
            raise ValueError(f"Unexpected UVFaceFusion topology for subject {subject}")
        mapped_base = bases[i]
        raw_fs = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3)
        mapped_uv = np.einsum("ij,ijk->ik", bary, uv_vertices[faces[face_ids]])
        dense = transform_mesh(uv_vertices, mapped_uv[STABLE], raw_fs[STABLE])
        mapped = transform_mesh(mapped_uv, mapped_uv[STABLE], raw_fs[STABLE])
        if np.mean(np.linalg.norm(mapped - mapped_base, axis=1)) > 1e-5:
            raise ValueError(f"Mapped base and dense-shape feature frame differ for subject {subject}")
        displacement = patch_displacements[i]
        dist, ix = cKDTree(mapped).query(dense, k=max(K_VALUES), workers=-1)
        for (k, softening_iod), config in configurations.items():
            candidate = lift(dense, displacement, dist, ix, k, softening_iod *
                             np.linalg.norm(mapped[133] - mapped[362]))
            projected = np.einsum("ij,ijk->ik", bary, candidate[faces[face_ids]])
            err = np.linalg.norm(projected - targets[i], axis=1)
            config["whole"].append(float(err.mean() * 10))
            config["nose"].append(float(err[NOSE].mean() * 10))
            for name, value in ratio_errors(projected, targets[i]).items():
                config[name].append(value)

    base_whole = np.asarray([np.linalg.norm(a - t, axis=1).mean() * 10 for a, t in zip(bases, targets, strict=True)])
    base_nose = np.asarray([np.linalg.norm(a[NOSE] - t[NOSE], axis=1).mean() * 10 for a, t in zip(bases, targets, strict=True)])
    gate_whole = float(base_whole.mean() + 0.10)
    gate_nose = float(base_nose.mean() + 0.10)
    patched_ratio_rows = [ratio_errors(p, t) for p, t in zip(patched, targets, strict=True)]
    baseline_ratio = {name: float(np.mean([ratio_errors(b, t)[name] for b, t in zip(bases, targets, strict=True)]))
                      for name in NASAL_RATIO_KEYS}
    records = []
    for (k, softening_iod), config in configurations.items():
        ratios = {name: float(np.mean(config[name])) for name in NASAL_RATIO_KEYS}
        records.append({
            "neighbors": k,
            "softeningIOD": softening_iod,
            "wholeVertexErrorMm": float(np.mean(config["whole"])),
            "nose12VertexErrorMm": float(np.mean(config["nose"])),
            "measurementRatioApePercent": ratios,
            "jointMeasurementObjectiveVsMappedUvfacefusion": joint_objective(ratios, baseline_ratio),
            "withinGeometryGates": float(np.mean(config["whole"])) <= gate_whole and float(np.mean(config["nose"])) <= gate_nose,
        })
    eligible = [record for record in records if record["withinGeometryGates"]] or records
    selected = min(eligible, key=lambda record: (record["jointMeasurementObjectiveVsMappedUvfacefusion"],
                                                 record["wholeVertexErrorMm"], record["nose12VertexErrorMm"]))
    output = {
        "dataset": "RealDenseFace-Ava256 two-view training split",
        "subjects": len(rows),
        "model": {"rank": RANK, "ridge": RIDGE, "selection": "fixed from earlier subject-held-out RealDenseFace model CV"},
        "folds": fold_counts,
        "sourceLocalPatch": {"sigmaIOD": 0.35, "beta": 1.0},
        "geometryGatesMm": {"baseWholePlusMargin": gate_whole, "baseNose12PlusMargin": gate_nose},
        "selectionProtocol": "5-fold subject-held-out residual predictions; lift settings selected by equal-weight geometric mean of four mesh-derived ratio APEs, requiring whole and 12-nose vertex MAE within 0.10 mm of mapped UVFaceFusion OOF baseline",
        "baselineRatioApePercent": baseline_ratio,
        "patched468RatioApePercent": {name: float(np.mean([row[name] for row in patched_ratio_rows])) for name in NASAL_RATIO_KEYS},
        "selected": selected,
        "grid": records,
    }
    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"subjects": len(rows), "selected": selected, "output": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
