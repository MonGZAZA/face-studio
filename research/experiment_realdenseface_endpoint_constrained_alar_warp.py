"""Train-select an RBF alar warp that pins nasal and eye endpoints.

The target is a scan-trained local ratio correction on top of frozen
normal-guided meshes. Unlike the previous Gaussian pair field, the radial
basis displacement is constrained to zero at the inner eye corners,
subnasale, nose tip, and nasal-height endpoint. This isolates the alar-width
edit from the main nasal dimensions. All settings are selected with
five-fold subject-held-out training ratios; the validation scans are scored
once after selection.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import experiment_normal_guided_local_alar_correction as base
from dense_ply_io import write_ply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
NORMAL = DATA / "skullptor-normal-estimator"
TRAIN_REPORT = NORMAL / "normal-guided-mesh-train-finalproj-area.json"
VALID_REPORT = NORMAL / "normal-guided-mesh-validation-finalproj-area.json"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
FS = DATA / "realdenseface-face-studio-meshes.json"
OUT = NORMAL / "endpoint-constrained-alar-warp.json"
MESH_DIR = NORMAL / "endpoint-constrained-alar-warp-meshes"

ALARS = np.array([129, 358], dtype=np.int64)
PINNED = np.array([133, 362, 168, 4, 2], dtype=np.int64)
SIGMAS = (0.15, 0.25, 0.35, 0.50)
BETAS = (0.5, 0.75, 1.0)
MIXES = tuple(float(v) for v in np.linspace(0.0, 1.0, 11))
NOSE = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327], dtype=np.int64)


def constrained_warp(points_mm: np.ndarray, target_ratio: float, sigma_iod: float) -> np.ndarray:
    """Minimum Gaussian-RBF scalar field with exact endpoint displacement constraints."""
    p = np.asarray(points_mm, dtype=np.float64).reshape(468, 3)
    width_vec = p[ALARS[0]] - p[ALARS[1]]
    width = float(np.linalg.norm(width_vec))
    eye = float(np.linalg.norm(p[133] - p[362]))
    axis = width_vec / max(width, 1e-12)
    desired_delta = target_ratio * eye - width

    centers = np.concatenate([ALARS, PINNED])
    center_xyz = p[centers]
    targets = np.zeros(len(centers), dtype=np.float64)
    targets[0] = 0.5 * desired_delta
    targets[1] = -0.5 * desired_delta

    sigma = max(float(sigma_iod) * eye, 1e-8)
    d2 = np.sum((center_xyz[:, None, :] - center_xyz[None, :, :]) ** 2, axis=2)
    kernel = np.exp(-0.5 * d2 / (sigma * sigma))
    coeff = np.linalg.solve(kernel + np.eye(len(centers)) * 1e-10, targets)
    all_d2 = np.sum((p[:, None, :] - center_xyz[None, :, :]) ** 2, axis=2)
    scalar_displacement = np.exp(-0.5 * all_d2 / (sigma * sigma)) @ coeff
    out = p + scalar_displacement[:, None] * axis[None, :]
    return out


def exact_metrics(points: np.ndarray) -> dict[str, float]:
    return base.measurements(points)


def main() -> None:
    train = json.loads(TRAIN_REPORT.read_text(encoding="utf-8"))["rows"]
    valid = json.loads(VALID_REPORT.read_text(encoding="utf-8"))["rows"]
    target_sets = json.loads(TARGETS.read_text(encoding="utf-8"))["datasets"]
    target_rows = {part: {int(r["subject"]): r for r in target_sets[part]["rows"]}
                   for part in ("train", "validation")}
    x = np.asarray([r["normal_guided_measurements"]["noseWidthOverInnerCanthal"] for r in train])
    y = np.asarray([target_rows["train"][int(r["subject"])]["referenceRatio"] for r in train])
    uv = np.asarray([r["competitors"]["UVFaceFusion"]["noseWidthOverInnerCanthal"] for r in train])
    vx = np.asarray([r["normal_guided_measurements"]["noseWidthOverInnerCanthal"] for r in valid])
    vy = np.asarray([target_rows["validation"][int(r["subject"])]["referenceRatio"] for r in valid])
    vuv = np.asarray([r["competitors"]["UVFaceFusion"]["noseWidthOverInnerCanthal"] for r in valid])

    fold_id = np.arange(len(train)) % 5
    oof_cal = np.zeros(len(train), dtype=np.float64)
    for fold in range(5):
        fit, hold = fold_id != fold, fold_id == fold
        coef = base.fit_linear(x[fit], y[fit])
        oof_cal[hold] = base.predict_linear(coef, x[hold])
    full_coef = base.fit_linear(x, y)
    val_cal = base.predict_linear(full_coef, vx)

    fs = json.loads(FS.read_text(encoding="utf-8"))
    faces = np.asarray(fs["triangles"], dtype=np.int64).reshape(-1, 3)
    # Registered scan meshes were mapped to the 468-point Face Studio
    # correspondence by the data-preparation pipeline. Align that target with
    # the recorded camera-to-scan anchors, then keep this frame fixed across
    # every candidate. This gives a cheap scan-derived correspondence geometry
    # objective for training selection without re-aligning each candidate.
    train_targets_world = []
    train_target_measurements = []
    train_baseline_measurements = []
    for row in train:
        sid = int(row["subject"])
        target_row = target_rows["train"][sid]
        source_mm = np.asarray(target_row["positionsCm"], dtype=np.float64).reshape(468, 3) * 10.0
        target_mm = np.asarray(target_row["targetPositionsCm"], dtype=np.float64).reshape(468, 3) * 10.0
        anchors_world = np.asarray(target_row["referencePointsWorld"], dtype=np.float64)
        rotation, scale, translation = base.similarity_transform(source_mm[base.ANCHORS], anchors_world)
        train_targets_world.append(scale * target_mm @ rotation + translation)
        train_target_measurements.append(row["mapped_scan_measurements"])
        normal_world = np.asarray(row["normalGuidedPositionsMm"], dtype=np.float64).reshape(468, 3)
        normal_canonical = (normal_world - translation) @ rotation.T / scale
        train_baseline_measurements.append(base.measurements(normal_canonical))
    train_targets_world = np.asarray(train_targets_world)

    sweep = []
    for sigma in SIGMAS:
        for beta in BETAS:
            for mix in MIXES:
                blended = mix * oof_cal + (1.0 - mix) * uv
                desired = x + beta * (blended - x)
                ape = []
                displacements = []
                whole_vertex_errors = []
                nose_vertex_errors = []
                measurement_errors = {k: [] for k in
                                      ("noseLengthMm", "nasalHeightMm", "tipProjectionMm")}
                quality = {k: 0 for k in ("degenerate", "orientationFlips", "areaRatioBelow0_1", "areaRatioAbove10")}
                for i, row in enumerate(train):
                    p = np.asarray(row["normalGuidedPositionsMm"], dtype=np.float64).reshape(468, 3)
                    q = constrained_warp(p, float(desired[i]), sigma)
                    ape.append(abs(base.ratio(q) / y[i] - 1.0) * 100.0)
                    displacements.append(np.linalg.norm(q - p, axis=1))
                    vertex_error = np.linalg.norm(q - train_targets_world[i], axis=1)
                    whole_vertex_errors.append(float(vertex_error.mean()))
                    nose_vertex_errors.append(float(vertex_error[NOSE].mean()))
                    target_m = train_target_measurements[i]
                    # Use the same fixed camera-to-scan similarity transform
                    # used to build the target mesh correspondence above.
                    target_row = target_rows["train"][int(row["subject"])]
                    source_mm = np.asarray(target_row["positionsCm"], dtype=np.float64).reshape(468, 3) * 10.0
                    anchors_world = np.asarray(target_row["referencePointsWorld"], dtype=np.float64)
                    rotation, scale, translation = base.similarity_transform(source_mm[base.ANCHORS], anchors_world)
                    q_canonical = (q - translation) @ rotation.T / scale
                    q_measure = base.measurements(q_canonical)
                    for key in measurement_errors:
                        measurement_errors[key].append(abs(q_measure[key] - target_m[key]))
                    for k, v in base.mesh_quality(p, q, faces).items():
                        quality[k] += v
                means = {"wholeVertexErrorMm": float(np.mean(whole_vertex_errors)),
                         "nose12VertexErrorMm": float(np.mean(nose_vertex_errors)),
                         "ratioMapePercent": float(np.mean(ape)),
                         "noseLengthMaeMm": float(np.mean(measurement_errors["noseLengthMm"])),
                         "nasalHeightMaeMm": float(np.mean(measurement_errors["nasalHeightMm"])),
                         "tipProjectionMaeMm": float(np.mean(measurement_errors["tipProjectionMm"]))}
                sweep.append({"sigmaIod": sigma, "correctionFraction": beta, "normalCalibratorMix": mix,
                              "oofRatioMapePercent": means["ratioMapePercent"],
                              **means,
                              "meanDisplacementMm": float(np.mean(displacements)),
                              "maxDisplacementMm": float(np.max(displacements)),
                              "quality": quality, "qualitySafe": not any(quality.values())})
    safe = [r for r in sweep if r["qualitySafe"]]
    if not safe:
        raise RuntimeError("No endpoint-constrained setting passed the training topology gate")
    # Normalize each scan-derived train metric by the unmodified normal-guided
    # baseline, then choose a balanced mean of whole geometry, nose geometry,
    # ratio, nose length, nasal height, and tip-projection relative errors.
    # The all-in-one objective is selected on training subjects only; AST is
    # held aside for the frozen transfer evaluation.
    baseline_whole = []
    baseline_nose = []
    for i, row in enumerate(train):
        p = np.asarray(row["normalGuidedPositionsMm"], dtype=np.float64).reshape(468, 3)
        err = np.linalg.norm(p - train_targets_world[i], axis=1)
        baseline_whole.append(float(err.mean()))
        baseline_nose.append(float(err[NOSE].mean()))
    baseline_measure_mae = {k: float(np.mean([
        abs(train_baseline_measurements[i][k] - train_target_measurements[i][k])
        for i in range(len(train))]))
        for k in ("noseLengthMm", "nasalHeightMm", "tipProjectionMm")}
    denominators = {"wholeVertexErrorMm": float(np.mean(baseline_whole)),
                    "nose12VertexErrorMm": float(np.mean(baseline_nose)),
                    "ratioMapePercent": float(np.mean(np.abs(x / y - 1.0) * 100.0)),
                    "noseLengthMaeMm": baseline_measure_mae["noseLengthMm"],
                    "nasalHeightMaeMm": baseline_measure_mae["nasalHeightMm"],
                    "tipProjectionMaeMm": baseline_measure_mae["tipProjectionMm"]}
    for row in safe:
        terms = [row[key] / max(denominators[key], 1e-12) for key in denominators]
        row["jointGeometryMeasurementScore"] = float(np.mean(terms))
        row["jointScoreTerms"] = {key: float(row[key] / max(denominators[key], 1e-12))
                                   for key in denominators}
    selected = min(safe, key=lambda r: (r["jointGeometryMeasurementScore"], r["meanDisplacementMm"]))

    mix, beta, sigma = (selected["normalCalibratorMix"], selected["correctionFraction"], selected["sigmaIod"])
    desired_val = vx + beta * (mix * val_cal + (1.0 - mix) * vuv - vx)
    candidates = {}
    baseline = {}
    for i, row in enumerate(valid):
        sid = int(row["subject"])
        p = np.asarray(row["normalGuidedPositionsMm"], dtype=np.float64).reshape(468, 3)
        candidates[sid] = constrained_warp(p, float(desired_val[i]), sigma)
        baseline[sid] = p
    valid_surfaces = base.load_surfaces(valid, target_rows["validation"], faces,
                                        np.load(base.ASSETS, allow_pickle=False)["key_region_faces"].astype(np.int64))
    surface_candidate = base.score_surfaces(valid, candidates, faces, valid_surfaces)
    surface_base = base.score_surfaces(valid, baseline, faces, valid_surfaces)

    val_ape = np.asarray([abs(base.ratio(candidates[int(r["subject"])]) / vy[i] - 1) * 100.0
                          for i, r in enumerate(valid)])
    base_ape = np.abs(vx / vy - 1.0) * 100.0
    uv_ape = np.abs(vuv / vy - 1.0) * 100.0
    candidate_m = []
    baseline_m = []
    pinned_error = []
    for row in valid:
        sid = int(row["subject"])
        target_row = target_rows["validation"][sid]
        canonical = np.asarray(target_row["positionsCm"], dtype=np.float64).reshape(468, 3) * 10.0
        anchors_world = np.asarray(target_row["referencePointsWorld"], dtype=np.float64)
        rotation, scale, translation = base.similarity_transform(canonical[base.ANCHORS], anchors_world)
        canonical_candidate = (candidates[sid] - translation) @ rotation.T / scale
        canonical_baseline = (baseline[sid] - translation) @ rotation.T / scale
        candidate_m.append(exact_metrics(canonical_candidate))
        baseline_m.append(exact_metrics(canonical_baseline))
        pinned_error.append(float(np.max(np.linalg.norm(
            canonical_candidate[PINNED] - canonical_baseline[PINNED], axis=1))))
    target_m = [r["mapped_scan_measurements"] for r in valid]
    measure_keys = ("alarWidthMm", "noseLengthMm", "nasalHeightMm", "tipProjectionMm")
    candidate_mae = {k: np.asarray([abs(candidate_m[i][k] - target_m[i][k]) for i in range(len(valid))])
                     for k in measure_keys}
    baseline_mae = {k: np.asarray([abs(baseline_m[i][k] - target_m[i][k]) for i in range(len(valid))])
                    for k in measure_keys}
    quality = {k: 0 for k in ("degenerate", "orientationFlips", "areaRatioBelow0_1", "areaRatioAbove10")}
    rows = []
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(valid):
        sid = int(row["subject"])
        for k, v in base.mesh_quality(baseline[sid], candidates[sid], faces).items():
            quality[k] += v
        path = MESH_DIR / f"validation-{sid:03d}.ply"
        write_ply(path, SimpleNamespace(vertices=candidates[sid], triangles=faces))
        rows.append({"subject": sid, "targetRatio": float(vy[i]), "inputRatio": float(vx[i]),
                     "uvRatio": float(vuv[i]), "outputRatio": float(base.ratio(candidates[sid])),
                     "inputMeasurements": baseline_m[i], "outputMeasurements": candidate_m[i],
                     "scanMeasurements": target_m[i], "meshPly": str(path.relative_to(DATA))})
    cand_whole = np.asarray([r["wholeSurface"]["mean_mm"] for r in surface_candidate])
    base_whole = np.asarray([r["wholeSurface"]["mean_mm"] for r in surface_base])
    cand_face = np.asarray([r["faceRegionSurface"]["mean_mm"] for r in surface_candidate])
    base_face = np.asarray([r["faceRegionSurface"]["mean_mm"] for r in surface_base])
    result = {
        "method": "train-calibrated ratio target with Gaussian RBF alar deformation constrained to pin eye and nasal dimension endpoints",
        "trainingSubjects": len(train), "validationSubjects": len(valid),
        "selectionProtocol": "Five-fold subject-held-out ratio calibration, then choose kernel scale, correction fraction, and UV/normal-calibrator blend by the equal-weight mean of six training-set relative errors: registered 468-point correspondence, 12-point nose correspondence, width/IOD MAPE, nose-length MAE, nasal-height MAE, and tip-projection MAE. Training registered scans are used for this development selection; validation and AST scans are not used. Candidate meshes must pass the topology gate.",
        "jointObjectiveDenominators": denominators,
        "pinnedVertexIds": PINNED.tolist(), "alarVertexIds": ALARS.tolist(),
        "selected": selected, "sweep": sweep,
        "validation": {
            "ratioMapePercent": {"candidate": float(val_ape.mean()), "normalGuided": float(base_ape.mean()),
                                 "uvFaceFusion": float(uv_ape.mean()),
                                 "candidateMinusNormalGuidedPp": base.paired_ci(val_ape, base_ape, 20261224),
                                 "candidateMinusUVFaceFusionPp": base.paired_ci(val_ape, uv_ape, 20261225)},
            "wholeSurfaceMm": {"candidate": float(cand_whole.mean()), "normalGuided": float(base_whole.mean()),
                               "candidateMinusNormalGuided": base.paired_ci(cand_whole, base_whole, 20261226)},
            "faceRegionSurfaceMm": {"candidate": float(cand_face.mean()), "normalGuided": float(base_face.mean()),
                                    "candidateMinusNormalGuided": base.paired_ci(cand_face, base_face, 20261227)},
            "measurementMaeMm": {k: {"candidate": float(candidate_mae[k].mean()),
                                     "normalGuided": float(baseline_mae[k].mean()),
                                     "candidateMinusNormalGuided": base.paired_ci(candidate_mae[k], baseline_mae[k], 20261230 + i)}
                                 for i, k in enumerate(measure_keys)},
            "meshQuality": quality, "maximumPinnedEndpointDisplacementMm": max(pinned_error), "rows": rows,
            "surfaceRows": surface_candidate,
        },
        "limitations": ["RealDenseFace validation identities have prior project use; this is not a pristine final test.",
                        "The correction changes alar width but does not add image evidence or improve the underlying reconstruction prior.",
                        "The RBF warp is selected on training folds and requires independent real-photo scan replication."]
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selected": selected,
                      "validation": {k: v for k, v in result["validation"].items()
                                     if k not in ("rows", "surfaceRows")}}, indent=2))


if __name__ == "__main__":
    main()
