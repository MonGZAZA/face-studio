"""Train-only smooth local blend of raw and scan-corrected RealDenseFace meshes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import canonical_fs
from score_realdenseface_dense_uv_correction import fit_model, predict, measurements, write_ply
from score_realdenseface_calibrated_uv_triangulation import DATA, TARGETS_PATH

SIGMAS_CM = (.15, .30, .45, .60)
RETENTIONS = (.25, .50, .75, 1.)
RIDGE = 10.
OUT = DATA / "realdenseface-smooth-nasal-blend-predictions.json"
METRICS = ("alarWidthCm", "noseLengthCm", "nasalHeightCm", "noseDepthCm")


def gaussian_nose_mask(template: np.ndarray, sigma: float) -> np.ndarray:
    centers = template[np.asarray([129, 358, 168, 4, 2])]
    distance = np.linalg.norm(template[:, None, :] - centers[None, :, :], axis=2).min(axis=1)
    return np.exp(-.5 * (distance / sigma) ** 2)


def measure_error(points: np.ndarray, target: np.ndarray) -> tuple[dict[str, float], float]:
    pred, ref = measurements(points), measurements(target)
    return {name: abs(pred[name] - ref[name]) * 10. for name in METRICS}, abs(
        pred["noseWidthOverInnerCanthal"] / ref["noseWidthOverInnerCanthal"] - 1) * 100


def main() -> None:
    dataset = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))
    tr = dataset["datasets"]["train"]["rows"]
    va = dataset["datasets"]["validation"]["rows"]
    x = np.asarray([r["positionsCm"] for r in tr], dtype=np.float64)
    y = np.asarray([r["targetPositionsCm"] for r in tr], dtype=np.float64)
    vx = np.asarray([r["positionsCm"] for r in va], dtype=np.float64)
    vy = np.asarray([r["targetPositionsCm"] for r in va], dtype=np.float64)
    subject = np.asarray([int(r["subject"]) for r in tr])
    template, faces = canonical_fs()
    # Subject-held-out coordinate-only ridge predictions; each identity is
    # predicted by a model that never saw its scan target.
    oof = np.zeros_like(y)
    for fold in range(5):
        fit, held = np.flatnonzero(subject % 5 != fold), np.flatnonzero(subject % 5 == fold)
        model = fit_model(x[fit], y[fit], np.zeros((len(fit), 468, 4)), RIDGE, "coordinates")
        oof[held] = predict(model, x[held], np.zeros((len(held), 468, 4)))

    # Explicit multi-metric selection: retain only settings within .25 mm of
    # the best OOF whole-face and nose-region errors; among them minimize the
    # mean metric MAE normalized by the no-local-blend OOF MAE.
    candidates = []
    baseline_metrics = np.asarray([[measure_error(oof[i], y[i])[0][m] for m in METRICS]
                                   for i in range(len(tr))])
    baseline_mae = {m: float(baseline_metrics[:, j].mean()) for j, m in enumerate(METRICS)}
    for sigma in SIGMAS_CM:
        mask = gaussian_nose_mask(template, sigma)
        region_weight = mask / np.maximum(mask.sum(), 1e-12)
        for retention in (0., *RETENTIONS):
            pred = oof.reshape(-1, 468, 3) + retention * mask[None, :, None] * (x.reshape(-1, 468, 3) - oof.reshape(-1, 468, 3))
            pred = pred.reshape(-1, 1404)
            whole = np.linalg.norm((pred - y).reshape(-1, 468, 3), axis=2).mean(axis=1) * 10.
            local = np.linalg.norm((pred - y).reshape(-1, 468, 3), axis=2) @ region_weight * 10.
            metric = np.asarray([[measure_error(pred[i], y[i])[0][m] for m in METRICS]
                                 for i in range(len(tr))])
            mae = {m: float(metric[:, j].mean()) for j, m in enumerate(METRICS)}
            normalized = float(np.mean([mae[m] / max(baseline_mae[m], 1e-8) for m in METRICS]))
            candidates.append({"sigmaCm": sigma, "rawMeshRetention": retention,
                               "meanWholeVertexErrorMm": float(whole.mean()),
                               "meanNoseWeightedVertexErrorMm": float(local.mean()),
                               "measurementMaeMm": mae,
                               "noseWidthRatioMappedTargetMapePercent": float(np.mean([
                                   measure_error(pred[i], y[i])[1] for i in range(len(tr))])),
                               "normalizedFourMetricMae": normalized})
    best_whole = min(c["meanWholeVertexErrorMm"] for c in candidates)
    best_nose = min(c["meanNoseWeightedVertexErrorMm"] for c in candidates)
    eligible = [c for c in candidates if c["meanWholeVertexErrorMm"] <= best_whole + .25 and
                c["meanNoseWeightedVertexErrorMm"] <= best_nose + .25]
    selected = min(eligible, key=lambda c: c["normalizedFourMetricMae"])

    final_model = fit_model(x, y, np.zeros((len(x), 468, 4)), RIDGE, "coordinates")
    corrected = predict(final_model, vx, np.zeros((len(vx), 468, 4))).reshape(-1, 468, 3)
    raw = vx.reshape(-1, 468, 3)
    validation_candidates = {}
    for key, config in (("geometrySelected", min(candidates, key=lambda c: c["meanWholeVertexErrorMm"])),
                        ("noseSelected", min(candidates, key=lambda c: c["meanNoseWeightedVertexErrorMm"])),
                        ("jointSelected", selected)):
        mask = gaussian_nose_mask(template, config["sigmaCm"])
        blend = corrected + config["rawMeshRetention"] * mask[None, :, None] * (raw - corrected)
        validation_candidates[key] = (blend / 1.).reshape(-1, 1404)

    out_dir = DATA / "realdenseface-smooth-nasal-blend-meshes"
    out_dir.mkdir(exist_ok=True)
    rows = []
    for i, row in enumerate(va):
        # Convert all cm-based mesh positions to the expected flat cm lists.
        vals = {k: validation_candidates[k][i].tolist() for k in validation_candidates}
        raw_m = measurements(row["positionsCm"])
        corrected_m = measurements(corrected[i])
        mapped = measurements(vy[i])
        p = out_dir / f"subject-{int(row['subject']):03d}.ply"
        write_ply(p, validation_candidates["jointSelected"][i], faces)
        rows.append({**row, "blendedPositionsCm": corrected[i].tolist(),
                     "geometrySelectedPositionsCm": vals["geometrySelected"],
                     "noseSelectedPositionsCm": vals["noseSelected"],
                     "jointSelectedPositionsCm": vals["jointSelected"],
                     "triangles": faces.tolist(), "meshPly": str(p.relative_to(DATA)),
                     "meshMeasurements": {"raw": raw_m, "visibilitySmoothBaseline": corrected_m,
                         "geometrySelected": measurements(vals["geometrySelected"]),
                         "nasalWeight": measurements(vals["noseSelected"]),
                         "jointSelected": measurements(vals["jointSelected"]),
                         "registeredTargetMappedToFaceStudioTopology": mapped}})
    result = {"dataset": "RealDenseFace-Ava256 held-out validation", "trainingSubjects": len(tr),
              "validationSubjects": len(va), "selected": selected,
              "geometrySelected": min(candidates, key=lambda c: c["meanWholeVertexErrorMm"]),
              "noseSelected": min(candidates, key=lambda c: c["meanNoseWeightedVertexErrorMm"]),
              "selectionProtocol": "Five-fold subject-held-out coordinate ridge-10 predictions are used for all ablation selection. Candidate must be within .25 mm of best whole-face and nose-weighted OOF error; select minimum mean normalized MAE over scan-mapped alar width, nose length, nasal height, and nose depth. The 11 official validation identities are never used in selection.",
              "baselineMappedMeasurementMaeMm": baseline_mae, "candidateScores": candidates,
              "rows": rows}
    OUT.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selected": selected,
                      "geometrySelected": result["geometrySelected"],
                      "noseSelected": result["noseSelected"], "baselineMappedMeasurementMaeMm": baseline_mae}, indent=2))


if __name__ == "__main__":
    main()
