"""Train a scan-supervised correction from Pixel3DMM screen-space normals."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from score_realdenseface_anchor_corrected_shape import corrected_target, ratio
from score_realdenseface_dense_surface_shape_cues import canonical_fs, fit_model, predict
from score_realdenseface_dense_uv_correction import write_ply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TARGETS = DATA / "realdenseface-two-view-shape-targets.json"
PRIORS = DATA / "pixel3dmm-realdenseface-squarecrop-priors"
UV_RUN = DATA / "dense-benchmark/uvfacefusion/realdenseface-two-view-train-all"
UV_VAL_RUN = DATA / "dense-benchmark/uvfacefusion/realdenseface-two-view-validation-all"
BASE_DENSE = DATA / "realdenseface-two-view-dense-shape-correction-predictions.json"
OUT = DATA / "realdenseface-two-view-pixel3dmm-normal-correction.json"
SIGMAS = (0.004, 0.008, 0.016, 0.032)
PENALTIES = (0.1, 1.0, 10.0, 100.0)
NOSE = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327], dtype=np.int64)


def prior_root(split: str) -> Path:
    return PRIORS / split


def crop_run(split: str) -> Path:
    if split == "train":
        return UV_RUN
    if split == "3dmdlab":
        return DATA / "dense-benchmark/uvfacefusion/3dmdlab-real-all"
    return UV_VAL_RUN


def vertex_normal_cues(split: str, subject: int, target_uv: np.ndarray, sigma: float) -> np.ndarray:
    run = crop_run(split)
    normals_by_view, weights_by_view = [], []
    for view in (0, 1):
        npz_root = prior_root(split) / str(subject)
        uv_path = npz_root / f"{view}.npz"
        # A single kind-specific subdirectory holds each map.
        uv_path = PRIORS / "uv_map" / split / str(subject) / f"{view}.npz"
        normal_path = PRIORS / "normals" / split / str(subject) / f"{view}.npz"
        uv = np.load(uv_path, allow_pickle=False)["prediction"].astype(np.float32)
        normal = np.load(normal_path, allow_pickle=False)["prediction"].astype(np.float32)
        if float(np.nanmin(uv)) < -0.05:
            uv = (uv + 1.0) * 0.5
        mask_path = run / "preprocessed" / "mask" / f"{subject:03d}_{view}.npy"
        mask = np.load(mask_path, allow_pickle=False) > 0.8
        finite = np.isfinite(uv).all(axis=2) & np.isfinite(normal).all(axis=2)
        normal_length = np.linalg.norm(normal, axis=2)
        valid = mask & finite & (normal_length > 0.2) & (uv[..., 0] >= 0) & (uv[..., 0] <= 1) & (uv[..., 1] >= 0) & (uv[..., 1] <= 1)
        if int(valid.sum()) < 100:
            raise RuntimeError(f"Insufficient valid Pixel3DMM face pixels: {split}/{subject}/{view}={int(valid.sum())}")
        tree = cKDTree(uv[valid].astype(np.float64))
        distances, indices = tree.query(target_uv, k=8)
        weights = np.exp(-0.5 * np.square(distances / sigma))
        values = normal[valid][indices]
        cue = np.sum(values * weights[..., None], axis=1) / np.maximum(weights.sum(axis=1, keepdims=True), 1e-10)
        support = np.exp(-0.5 * np.square(distances[:, 0] / sigma)) * np.minimum(1.0, weights.sum(axis=1) / 4.0)
        normals_by_view.append(cue)
        weights_by_view.append(support)
    normals = np.stack(normals_by_view)
    support = np.stack(weights_by_view)
    cue = np.sum(normals * support[..., None], axis=0) / np.maximum(support.sum(axis=0)[:, None], 1e-10)
    return cue.astype(np.float64)


def metric_row(mesh: np.ndarray, target: np.ndarray, reference_ratio: float) -> dict:
    points = np.asarray(mesh, dtype=np.float64).reshape(468, 3)
    truth = np.asarray(target, dtype=np.float64).reshape(468, 3)
    error = np.linalg.norm(points - truth, axis=1) * 10.0
    return {"wholeVertexMaeMm": float(error.mean()), "nose12MaeMm": float(error[NOSE].mean()),
            "ratioApePercent": float(abs(ratio(points) / reference_ratio - 1.0) * 100.0)}


def bootstrap_delta(candidate: np.ndarray, baseline: np.ndarray, seed: int) -> dict:
    delta = np.asarray(candidate) - np.asarray(baseline)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(delta), size=(20000, len(delta)))
    boot = delta[picks].mean(axis=1)
    return {"candidateMinusBaselineMean": float(delta.mean()),
            "subjectBootstrap95": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
            "subjectDeltas": delta.tolist()}


def main() -> None:
    source = json.loads(TARGETS.read_text(encoding="utf-8"))
    train_rows = source["datasets"]["train"]["rows"]
    val_rows = source["datasets"]["validation"]["rows"]
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    uv_vertices = np.load(DATA / "UVFaceFusion/assets/canonical_mesh_flame_uvs.npy", allow_pickle=False)
    fs_template, fs_faces = canonical_fs()
    face_ids, bary, map_distance = project_template(fs_template, uv_template, uv_faces)
    target_uv = np.einsum("ij,ijk->ik", bary, uv_vertices[uv_faces[face_ids]])

    x = np.asarray([r["positionsCm"] for r in train_rows], dtype=np.float64)
    y = np.asarray([corrected_target(r).reshape(-1) for r in train_rows], dtype=np.float64)
    vx = np.asarray([r["positionsCm"] for r in val_rows], dtype=np.float64)
    vy = np.asarray([corrected_target(r).reshape(-1) for r in val_rows], dtype=np.float64)
    train_ids = np.asarray([int(r["subject"]) for r in train_rows])
    train_cues = {sigma: np.asarray([vertex_normal_cues("train", int(r["subject"]), target_uv, sigma)
                                     for r in train_rows]) for sigma in SIGMAS}
    val_cues = {sigma: np.asarray([vertex_normal_cues("validation", int(r["subject"]), target_uv, sigma)
                                   for r in val_rows]) for sigma in SIGMAS}
    refs = np.asarray([r["referenceRatio"] for r in train_rows], dtype=np.float64)
    val_refs = np.asarray([r["referenceRatio"] for r in val_rows], dtype=np.float64)

    candidates = []
    folds = []
    for sigma in SIGMAS:
        cues = train_cues[sigma]
        for penalty in PENALTIES:
            pred = np.zeros_like(y)
            for fold in range(5):
                fit = train_ids % 5 != fold
                held = ~fit
                model = fit_model(x[fit], y[fit], cues[fit], "coordinates_plus_dense_shape", penalty, rank=50)
                pred[held] = predict(model, x[held], cues[held])
            whole = np.linalg.norm((pred - y).reshape(-1, 468, 3), axis=2).mean(axis=1) * 10.0
            ratio_errors = np.asarray([abs(ratio(p) / ref - 1.0) * 100.0 for p, ref in zip(pred, refs)])
            candidates.append({"uvSigma": sigma, "ridge": penalty,
                               "oofWholeVertexMaeMm": float(whole.mean()),
                               "oofNose12MaeMm": float(np.linalg.norm((pred-y).reshape(-1,468,3)[:,NOSE],axis=2).mean(axis=1).mean()*10.0),
                               "oofRatioApePercent": float(ratio_errors.mean())})
            folds.append(pred)
    selected_index = int(np.argmin([r["oofWholeVertexMaeMm"] for r in candidates]))
    selected = candidates[selected_index]
    selected_sigma, selected_penalty = selected["uvSigma"], selected["ridge"]
    final = fit_model(x, y, train_cues[selected_sigma], "coordinates_plus_dense_shape", selected_penalty, rank=50)
    candidate = predict(final, vx, val_cues[selected_sigma]).reshape(-1, 468, 3)
    coord_control = fit_model(x, y, np.zeros((len(y), 468, 3)), "coordinates", 10.0, rank=50)
    coordinate = predict(coord_control, vx, np.zeros((len(vx), 468, 3))).reshape(-1, 468, 3)
    dense_base = json.loads(BASE_DENSE.read_text(encoding="utf-8"))
    dense_by_subject = {int(r["subject"]): np.asarray(r["denseShapeCuePositionsCm"], dtype=np.float64).reshape(468,3)
                        for r in dense_base["rows"]}

    rows = []
    names = ("Face Studio", "Coordinate correction", "Two-view dense-shape correction", "Pixel3DMM normal correction")
    scores = {name: {m: [] for m in ("wholeVertexMaeMm", "nose12MaeMm", "ratioApePercent")} for name in names}
    out_dir = DATA / "realdenseface-two-view-pixel3dmm-normal-correction-meshes"
    out_dir.mkdir(exist_ok=True)
    for i, row in enumerate(val_rows):
        sid = int(row["subject"])
        truth = vy[i].reshape(468, 3)
        methods = {
            "Face Studio": np.asarray(row["positionsCm"], dtype=np.float64).reshape(468,3),
            "Coordinate correction": coordinate[i],
            "Two-view dense-shape correction": dense_by_subject[sid],
            "Pixel3DMM normal correction": candidate[i],
        }
        method_scores = {}
        for name, mesh in methods.items():
            metrics = metric_row(mesh, truth, float(row["referenceRatio"]))
            method_scores[name] = metrics
            for metric, value in metrics.items():
                scores[name][metric].append(value)
        mesh_path = out_dir / f"subject-{sid:03d}.ply"
        write_ply(mesh_path, candidate[i], fs_faces)
        rows.append({"subject": sid, "methods": method_scores,
                     "pixel3dmmNormalPositionsCm": candidate[i].reshape(-1).tolist(),
                     "meshPly": str(mesh_path.relative_to(DATA))})

    summary = {name: {metric: {"mean": float(np.mean(values)), "median": float(np.median(values)),
                              "p90": float(np.quantile(values, .9))}
                      for metric, values in metrics.items()} for name, metrics in scores.items()}
    paired = {}
    for baseline in names[:3]:
        paired[baseline] = {metric: bootstrap_delta(np.asarray(scores[names[-1]][metric]),
                                                      np.asarray(scores[baseline][metric]), 8201 + j)
                            for j, metric in enumerate(scores[baseline])}
    result = {"dataset": "RealDenseFace-Ava256, fixed two-view inputs [0,4]",
              "method": "Pixel3DMM predicted per-pixel UV and canonical normals; nearest UV samples are face-mask filtered, confidence weighted over 8 pixels and two views; train-only rank-50 ridge scan corrector",
              "trainingSubjects": len(train_rows), "validationSubjects": len(val_rows),
              "inputCropSource": "The exact 512x512 UVFaceFusion preprocessed crops used by the matched dense baseline.",
              "selectionProtocol": "Five-fold subject-held-out training selection over UV match sigma and ridge; validation excluded.",
              "selected": selected, "candidateScores": candidates,
              "summary": summary, "pairedPixelNormalMinusBaseline": paired,
              "mappingDistanceCanonicalUnits": {"mean": float(map_distance.mean()), "p95": float(np.quantile(map_distance,.95))},
              "rows": rows}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selected": selected, "summary": summary,
                      "paired": paired}, indent=2))


if __name__ == "__main__":
    main()
