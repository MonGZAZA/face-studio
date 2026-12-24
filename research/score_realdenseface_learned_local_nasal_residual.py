"""Nested subject-held-out learned residual correction constrained to the nose."""
from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from benchmark_uv_surface_projection import canonical_fs
from score_realdenseface_dense_uv_correction import fit_model, predict, measurements, write_ply
from score_realdenseface_calibrated_uv_triangulation import DATA, TARGETS_PATH

SIGMAS = (.20, .40, .60)
RANKS = (5, 10, 20)
PENALTIES = (.1, 1., 10., 100.)
SCALES = (0., .005, .01, .025, .05, .1, .2, .5, 1.)
METRICS = ("alarWidthCm", "noseLengthCm", "nasalHeightCm", "noseDepthCm")
OUT = DATA / "realdenseface-learned-local-nasal-residual-predictions.json"


def gaussian_mask(template: np.ndarray, sigma: float, tip_index: int = 4) -> np.ndarray:
    centers = template[np.asarray([129, 358, 168, tip_index, 2])]
    distance = np.linalg.norm(template[:, None, :] - centers[None, :, :], axis=2).min(axis=1)
    return np.exp(-.5 * (distance / sigma) ** 2)


def fit_residual_model(x: np.ndarray, residual: np.ndarray, mask: np.ndarray,
                       rank: int, penalty: float) -> dict:
    n = len(x)
    target = residual.reshape(n, 468, 3) * mask[None, :, None]
    flat = target.reshape(n, 1404)
    mean = flat.mean(axis=0)
    _, _, vt = np.linalg.svd(flat - mean, full_matrices=False)
    comp = vt[:min(rank, n - 1)]
    px = (x - mean) @ comp.T
    py = (flat - mean) @ comp.T
    xm, xs = px.mean(axis=0), np.maximum(px.std(axis=0), 1e-8)
    z = (px - xm) / xs
    ym = py.mean(axis=0)
    dual = solve(z @ z.T + penalty * np.eye(n), py - ym,
                 assume_a="pos", check_finite=False)
    return {"mean": mean, "comp": comp, "xm": xm, "xs": xs, "ym": ym,
            "z": z, "dual": dual}


def predict_residual(model: dict, x: np.ndarray) -> np.ndarray:
    px = (x - model["mean"]) @ model["comp"].T
    z = (px - model["xm"]) / model["xs"]
    latent = model["ym"] + z @ model["z"].T @ model["dual"]
    return (model["mean"] + latent @ model["comp"]).reshape(-1, 468, 3)


def metric_maes(pred: np.ndarray, target: np.ndarray, tip_index: int = 4,
                tip_metric: str = "noseDepth") -> dict[str, float]:
    errors = []
    for p, t in zip(pred, target):
        pp, tt = np.asarray(p).reshape(468, 3), np.asarray(t).reshape(468, 3)
        dist = lambda v, a, b: float(np.linalg.norm(v[a] - v[b]))
        pm = {"alarWidthCm": dist(pp, 129, 358), "noseLengthCm": dist(pp, 168, tip_index),
              "nasalHeightCm": dist(pp, 168, 2)}
        tm = {"alarWidthCm": dist(tt, 129, 358), "noseLengthCm": dist(tt, 168, tip_index),
              "nasalHeightCm": dist(tt, 168, 2)}
        if tip_metric == "noseDepth":
            pm["noseDepthCm"] = float(abs(pp[tip_index, 2] - pp[168, 2]))
            tm["noseDepthCm"] = float(abs(tt[tip_index, 2] - tt[168, 2]))
        elif tip_metric == "tipProjection":
            eye = tt[np.asarray((33, 133, 362, 263))]
            center = eye.mean(axis=0)
            _, _, vh = np.linalg.svd(eye - center, full_matrices=False)
            normal = vh[-1]
            if np.dot(tt[tip_index] - center, normal) < 0:
                normal = -normal
            pm["tipProjectionCm"] = float(abs(np.dot(pp[tip_index] - center, normal)))
            tm["tipProjectionCm"] = float(abs(np.dot(tt[tip_index] - center, normal)))
        else:
            raise ValueError(f"Unsupported tip metric: {tip_metric}")
        keys = (*METRICS[:3], "tipProjectionCm" if tip_metric == "tipProjection" else "noseDepthCm")
        errors.append([abs(pm[m] - tm[m]) * 10. for m in keys])
    a = np.asarray(errors)
    keys = (*METRICS[:3], "tipProjectionCm" if tip_metric == "tipProjection" else "noseDepthCm")
    return {m: float(a[:, j].mean()) for j, m in enumerate(keys)}


def metric_ratio_mape(pred: np.ndarray, target: np.ndarray) -> float:
    errors = []
    for p, t in zip(pred, target):
        pp, tt = np.asarray(p).reshape(468, 3), np.asarray(t).reshape(468, 3)
        pi, ti = np.linalg.norm(pp[133] - pp[362]), np.linalg.norm(tt[133] - tt[362])
        if pi < 1e-6 or ti < 1e-6:
            errors.append(1e6)
            continue
        pr = np.linalg.norm(pp[129] - pp[358]) / pi
        tr = np.linalg.norm(tt[129] - tt[358]) / ti
        errors.append(abs(pr / tr - 1) * 100)
    return float(np.mean(errors))


def global_fit(a: np.ndarray, b: np.ndarray) -> dict:
    n = len(a)
    return fit_model(a, b, np.zeros((n, 468, 4)), 10., "coordinates")


def main(targets_path: Path = TARGETS_PATH, output_path: Path = OUT, tip_index: int = 4,
         tip_metric: str = "noseDepth") -> None:
    if tip_index not in (4, 420):
        raise ValueError("Only the predeclared baseline (4) and image-audit candidate (420) are supported")
    if tip_metric not in ("noseDepth", "tipProjection"):
        raise ValueError("tip_metric must be noseDepth or tipProjection")
    metrics = (*METRICS[:3], "tipProjectionCm" if tip_metric == "tipProjection" else "noseDepthCm")
    targets_path, output_path = targets_path.resolve(), output_path.resolve()
    data = json.loads(targets_path.read_text(encoding="utf-8"))
    train_rows, val_rows = data["datasets"]["train"]["rows"], data["datasets"]["validation"]["rows"]
    x = np.asarray([r["positionsCm"] for r in train_rows], dtype=np.float64)
    y = np.asarray([r["targetPositionsCm"] for r in train_rows], dtype=np.float64)
    vx = np.asarray([r["positionsCm"] for r in val_rows], dtype=np.float64)
    vy = np.asarray([r["targetPositionsCm"] for r in val_rows], dtype=np.float64)
    subjects = np.asarray([int(r["subject"]) for r in train_rows])
    template, faces = canonical_fs()

    # Strict nested cross-fitting for stage-two residual targets: for each
    # outer fold, global corrections of its training subjects are generated by
    # five inner subject folds. No outer held-out scan labels affect stage two.
    folds = []
    outer_global = np.zeros_like(y)
    for outer in range(5):
        tr, te = np.flatnonzero(subjects % 5 != outer), np.flatnonzero(subjects % 5 == outer)
        inner_global = np.zeros_like(y[tr])
        inner_ids = subjects[tr]
        for inner in range(5):
            fit_local, held_local = np.flatnonzero(inner_ids % 5 != inner), np.flatnonzero(inner_ids % 5 == inner)
            model = global_fit(x[tr[fit_local]], y[tr[fit_local]])
            inner_global[held_local] = predict(model, x[tr[held_local]], np.zeros((len(held_local), 468, 4)))
        model = global_fit(x[tr], y[tr])
        base_held = predict(model, x[te], np.zeros((len(te), 468, 4)))
        outer_global[te] = base_held
        folds.append((tr, te, inner_global, base_held))

    candidates = []
    local_candidates = []
    for sigma in SIGMAS:
        mask = gaussian_mask(template, sigma, tip_index)
        region_w = mask / mask.sum()
        for rank in RANKS:
            for penalty in PENALTIES:
                residual_oof = np.zeros((len(y), 468, 3), dtype=np.float64)
                for tr, te, inner_global, base_held in folds:
                    local = fit_residual_model(x[tr], y[tr] - inner_global.reshape(len(tr), -1),
                                               mask, rank, penalty)
                    residual_oof[te] = predict_residual(local, x[te])
                base_mesh = outer_global.reshape(-1, 468, 3)
                for correction_scale in SCALES:
                    for branch, base in (("full", base_mesh), ("localOnly", x.reshape(-1, 468, 3))):
                        oof = (base + correction_scale * residual_oof).reshape(-1, 1404)
                        vertex = np.linalg.norm((oof - y).reshape(-1, 468, 3), axis=2)
                        whole = float(vertex.mean() * 10)
                        nose = float((vertex @ region_w).mean() * 10)
                        mm = metric_maes(oof, y, tip_index, tip_metric)
                        item = {"branch": branch, "sigmaCm": sigma, "residualRank": rank,
                                "ridgePenalty": penalty, "correctionScale": correction_scale,
                                "meanWholeVertexErrorMm": whole,
                                "meanNoseWeightedVertexErrorMm": nose,
                                "measurementMaeMm": mm,
                                "noseWidthRatioMappedTargetMapePercent": metric_ratio_mape(oof, y)}
                        (candidates if branch == "full" else local_candidates).append(item)
    best_whole = min(c["meanWholeVertexErrorMm"] for c in candidates)
    best_nose = min(c["meanNoseWeightedVertexErrorMm"] for c in candidates)
    no_change = metric_maes(outer_global.reshape(-1, 468, 3), y, tip_index, tip_metric)
    eligible = [c for c in candidates if c["meanWholeVertexErrorMm"] <= best_whole + .20 and
                c["meanNoseWeightedVertexErrorMm"] <= best_nose + .20]
    for c in candidates:
        c["normalizedFourMeasurementMae"] = float(np.mean([
            c["measurementMaeMm"][m] / max(no_change[m], 1e-8) for m in metrics]))
    selected = min(eligible, key=lambda c: c["normalizedFourMeasurementMae"])
    geometry = min(candidates, key=lambda c: c["meanWholeVertexErrorMm"])
    nose = min(candidates, key=lambda c: c["meanNoseWeightedVertexErrorMm"])
    ratio = min(candidates, key=lambda c: c["noseWidthRatioMappedTargetMapePercent"])
    local_best_whole = min(c["meanWholeVertexErrorMm"] for c in local_candidates)
    local_best_nose = min(c["meanNoseWeightedVertexErrorMm"] for c in local_candidates)
    local_no_change = metric_maes(x.reshape(-1, 1404), y, tip_index, tip_metric)
    local_eligible = [c for c in local_candidates if c["meanWholeVertexErrorMm"] <= local_best_whole + .20 and
                      c["meanNoseWeightedVertexErrorMm"] <= local_best_nose + .20]
    for c in local_candidates:
        c["normalizedFourMeasurementMae"] = float(np.mean([
            c["measurementMaeMm"][m] / max(local_no_change[m], 1e-8) for m in metrics]))
    local_selected = min(local_eligible, key=lambda c: c["normalizedFourMeasurementMae"])

    full_global = global_fit(x, y)
    base_val = predict(full_global, vx, np.zeros((len(vx), 468, 4))).reshape(-1, 468, 3)
    # Recreate strict all-training OOF first-stage residual targets.
    oof_base = np.zeros_like(y)
    for fold in range(5):
        tr, te = np.flatnonzero(subjects % 5 != fold), np.flatnonzero(subjects % 5 == fold)
        model = global_fit(x[tr], y[tr])
        oof_base[te] = predict(model, x[te], np.zeros((len(te), 468, 4)))

    outputs, mesh_paths = {}, {}
    out_dir = output_path.with_name(output_path.stem + "-meshes")
    out_dir.mkdir(exist_ok=True)
    for label, config in (("geometrySelected", geometry), ("noseSelected", nose),
                          ("ratioSelected", ratio), ("jointSelected", selected),
                          ("localOnlySelected", local_selected)):
        mask = gaussian_mask(template, config["sigmaCm"], tip_index)
        model = fit_residual_model(x, y - oof_base, mask, config["residualRank"], config["ridgePenalty"])
        base = vx.reshape(-1, 468, 3) if label == "localOnlySelected" else base_val
        values = base + config["correctionScale"] * predict_residual(model, vx)
        outputs[label] = values
        if label == "jointSelected":
            for i, row in enumerate(val_rows):
                path = out_dir / f"subject-{int(row['subject']):03d}.ply"
                write_ply(path, values[i], faces)
                mesh_paths[int(row["subject"])] = str(path.relative_to(DATA))

    rows = []
    for i, row in enumerate(val_rows):
        raw_m, base_m, mapped_m = measurements(vx[i]), measurements(base_val[i]), measurements(vy[i])
        rows.append({**row, "blendedPositionsCm": base_val[i].reshape(-1).tolist(),
                     "geometrySelectedPositionsCm": outputs["geometrySelected"][i].reshape(-1).tolist(),
                     "noseSelectedPositionsCm": outputs["noseSelected"][i].reshape(-1).tolist(),
                     "ratioSelectedPositionsCm": outputs["ratioSelected"][i].reshape(-1).tolist(),
                     "jointSelectedPositionsCm": outputs["jointSelected"][i].reshape(-1).tolist(),
                     "localOnlySelectedPositionsCm": outputs["localOnlySelected"][i].reshape(-1).tolist(),
                     "triangles": faces.tolist(), "meshPly": mesh_paths[int(row["subject"])],
                     "meshMeasurements": {"raw": raw_m, "visibilitySmoothBaseline": base_m,
                         "geometrySelected": measurements(outputs["geometrySelected"][i]),
                         "nasalWeight": measurements(outputs["noseSelected"][i]),
                         "ratioSelected": measurements(outputs["ratioSelected"][i]),
                         "jointSelected": measurements(outputs["jointSelected"][i]),
                         "registeredTargetMappedToFaceStudioTopology": mapped_m}})
    result = {"dataset": "RealDenseFace-Ava256 held-out validation",
              "selectionTipVertex": tip_index,
              "selectionTipMetric": tip_metric,
              "endpointProtocol": f"Nose length and depth use Face Studio vertex {tip_index}; nasal height remains 168-to-2. The alternative 420 setting is an exploratory mapping sensitivity, not a production change.",
              "inputTargetDataset": data.get("dataset"), "viewCount": data.get("viewCount"),
              "inputProtocol": data.get("inputProtocol"), "trainingSubjects": len(train_rows),
              "validationSubjects": len(val_rows), "nestedFolds": 5, "candidateCount": len(candidates),
              "localOnlyCandidateCount": len(local_candidates),
              "selectionProtocol": "Stage-two residual targets come from nested subject-held-out rank-50 ridge-10 global corrections. Both full (global plus local) and local-only (raw mesh plus local residual) inference branches are scored separately over five-fold outer OOF predictions. Within each branch, candidates within .20 mm of best whole-face and weighted-nose error qualify; minimum normalized four-measurement MAE is selected against that branch's baseline. All 11 official validation identities are excluded from selection.",
              "globalCorrectionOofMeasurementMaeMm": no_change, "geometrySelected": geometry,
              "noseSelected": nose, "ratioSelected": ratio, "selected": selected, "candidateScores": candidates,
              "rawOofMeasurementMaeMm": local_no_change, "localOnlySelected": local_selected,
              "localOnlyCandidateScores": local_candidates,
              "rows": rows}
    output_path.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output_path), "candidateCount": len(candidates),
                      "localOnlyCandidateCount": len(local_candidates),
                      "globalCorrectionOofMeasurementMaeMm": no_change,
                      "geometrySelected": geometry, "noseSelected": nose, "ratioSelected": ratio,
                      "selected": selected, "localOnlySelected": local_selected}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=Path, default=TARGETS_PATH)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--tip-index", type=int, choices=(4, 420), default=4)
    parser.add_argument("--tip-metric", choices=("noseDepth", "tipProjection"), default="noseDepth")
    args = parser.parse_args()
    main(args.targets, args.output, args.tip_index, args.tip_metric)
