"""Frozen transfer of the selected low-rank nasal residual to iBUG 3dMDLab."""
from __future__ import annotations

import json
import pickle
import argparse
from pathlib import Path

import numpy as np
import trimesh

from score_realdenseface_learned_local_nasal_residual import (
    DATA, TARGETS_PATH, OUT as TRAIN_PREDICTIONS, gaussian_mask, fit_residual_model,
    global_fit, predict_residual,
)
from score_realdenseface_dense_uv_correction import predict, measurements, write_ply
from score_3dmdlab_face_studio_surface import (
    COHORT, face_region_surface_error, nose_metric_errors, surface_error, uniform_surface,
    anchors,
)
from score_3dmdlab_surface import transform_mesh, read_obj
from topology_guard import topology_guard_blend

FS_INPUTS = DATA / "3dmdlab-face-studio-meshes.json"
FS_LANDMARKS = DATA / "3dmdlab-face-studio-landmarks.json"
SCAN_INDEX = Path(__file__).resolve().parents[1] / "research" / "external" / "itwmm" / "evaluation" / "lsfm_lms_indexes.pkl"
OUTPUT = DATA / "realdenseface-learned-local-nasal-residual-3dmdlab-transfer.json"
OUTPUT_MESHES = DATA / "realdenseface-learned-local-nasal-residual-3dmdlab-meshes"
STABLE_FS_IDS = (33, 133, 362, 263, 61, 291, 152)
STABLE_SCAN_IDS = (36, 39, 42, 45, 48, 54, 8)


def ratio(vertices: np.ndarray) -> float:
    return float(np.linalg.norm(vertices[129] - vertices[358]) /
                 max(np.linalg.norm(vertices[133] - vertices[362]), 1e-12))


def local_ratio_warp(vertices: np.ndarray, target_ratio: float, sigma_factor: float = 0.04) -> np.ndarray:
    points = np.asarray(vertices, dtype=np.float64).reshape(468, 3)
    right, left = points[129].copy(), points[358].copy()
    eye = float(np.linalg.norm(points[133] - points[362]))
    width = float(np.linalg.norm(right - left))
    scale = float(target_ratio) * eye / max(width, 1e-12)
    center = (right + left) * 0.5
    new_right = center + (right - center) * scale
    new_left = center + (left - center) * scale
    sigma = max(float(sigma_factor) * eye, 1e-8)
    w_right = np.exp(-np.sum((points - right) ** 2, axis=1) / (2 * sigma * sigma))[:, None]
    w_left = np.exp(-np.sum((points - left) ** 2, axis=1) / (2 * sigma * sigma))[:, None]
    return points + w_right * (new_right - right) + w_left * (new_left - left)


def subject_delta(rows: list[dict], field: str, method: str) -> dict:
    subjects = sorted({int(r["subject"]) for r in rows})
    delta = np.asarray([np.mean([float(r[field][method]) - float(r[field]["raw"])
                                for r in rows if int(r["subject"]) == sid]) for sid in subjects])
    boot = np.random.default_rng(482613).choice(delta, (30_000, len(delta)), replace=True).mean(axis=1)
    return {"candidateMinusRawMean": float(delta.mean()),
            "subjectDeltas": {str(s): float(v) for s, v in zip(subjects, delta, strict=True)},
            "subjectBootstrapCi95": [float(v) for v in np.quantile(boot, [.025, .975])],
            "subjectsImproved": int((delta < 0).sum()), "subjectsWorsened": int((delta > 0).sum()),
            "independentSubjects": len(subjects)}


def main(targets_path: Path = TARGETS_PATH, training_predictions_path: Path = TRAIN_PREDICTIONS,
         output_path: Path = OUTPUT) -> None:
    targets_path, training_predictions_path, output_path = (targets_path.resolve(),
        training_predictions_path.resolve(), output_path.resolve())
    targets = json.loads(targets_path.read_text(encoding="utf-8"))
    train_rows = targets["datasets"]["train"]["rows"]
    training_predictions = json.loads(training_predictions_path.read_text(encoding="utf-8"))
    selected = training_predictions["selected"]
    tip_index = int(training_predictions.get("selectionTipVertex", 4))
    if tip_index not in (4, 420):
        raise ValueError(f"Unsupported selected tip endpoint: {tip_index}")
    x = np.asarray([r["positionsCm"] for r in train_rows], dtype=np.float64)
    y = np.asarray([r["targetPositionsCm"] for r in train_rows], dtype=np.float64)
    subjects = np.asarray([int(r["subject"]) for r in train_rows], dtype=np.int64)

    # Recreate only the preselected full-train model. No 3dMDLab values are
    # passed to either fit. OOF residual targets prevent stage-two leakage.
    first_stage = global_fit(x, y)
    oof_base = np.zeros_like(y)
    for fold in range(5):
        tr, te = np.flatnonzero(subjects % 5 != fold), np.flatnonzero(subjects % 5 == fold)
        fold_model = global_fit(x[tr], y[tr])
        oof_base[te] = predict(fold_model, x[te], np.zeros((len(te), 468, 4)))
    mask = gaussian_mask(np.asarray(json.loads((DATA / "3dmdlab-face-studio-meshes.json").read_text(encoding="utf-8"))["canonicalTemplatePositionsCm"], dtype=float).reshape(-1, 3), float(selected["sigmaCm"]), tip_index)
    second_stage = fit_residual_model(x, y - oof_base, mask, int(selected["residualRank"]), float(selected["ridgePenalty"]))

    fs = json.loads(FS_INPUTS.read_text(encoding="utf-8"))
    landmarks = json.loads(FS_LANDMARKS.read_text(encoding="utf-8"))
    fs_by_id = {int(r["subject"]): r for r in fs["rows"]}
    landmark_by_id = {int(r["subject"]): sorted([v for v in landmarks["rows"] if int(v["subject"]) == int(r["subject"])], key=lambda v: v["view"]) for r in fs["rows"]}
    with SCAN_INDEX.open("rb") as f:
        scan_indices = np.asarray(pickle.load(f), dtype=np.int64)
    manifest = json.loads((COHORT / "input-manifest.json").read_text(encoding="utf-8"))
    faces = np.asarray(fs["canonicalTemplateTriangles"], dtype=np.int64).reshape(-1, 3)
    output_meshes = output_path.with_name(output_path.stem + "-meshes")
    output_meshes.mkdir(exist_ok=True)

    candidates = {}
    for sid, row in fs_by_id.items():
        inputs = landmark_by_id[sid]
        if tuple(row["inputSha256"]) != tuple(r["imageSha256"] for r in inputs):
            raise ValueError(f"Photo manifest mismatch for 3dMDLab subject {sid}")
        source = np.asarray(row["geometry"]["positionsCm"], dtype=np.float64).reshape(468, 3)
        base = predict(first_stage, source.reshape(1, -1), np.zeros((1, 468, 4)))[0].reshape(468, 3)
        residual = predict_residual(second_stage, source.reshape(1, -1)).reshape(468, 3)
        local_only = source + float(selected["correctionScale"]) * residual
        local_ratio_preserved = local_ratio_warp(local_only, ratio(source))
        output = base + float(selected["correctionScale"]) * residual
        guarded, guard_scale, guard_diagnostics = topology_guard_blend(source, output, faces)
        path = output_meshes / f"subject-{sid:02d}.ply"
        guarded_path = output_meshes / f"subject-{sid:02d}-topology-guarded.ply"
        write_ply(path, output, faces)
        write_ply(guarded_path, guarded, faces)
        base_path = output_meshes / f"subject-{sid:02d}-global-only.ply"
        local_path = output_meshes / f"subject-{sid:02d}-local-only.ply"
        ratio_preserved_path = output_meshes / f"subject-{sid:02d}-local-ratio-preserved.ply"
        write_ply(base_path, base, faces)
        write_ply(local_path, local_only, faces)
        write_ply(ratio_preserved_path, local_ratio_preserved, faces)
        candidates[sid] = {"positionsCm": output, "globalOnlyPositionsCm": base,
                           "localOnlyPositionsCm": local_only, "rawPositionsCm": source,
                           "localRatioPreservedPositionsCm": local_ratio_preserved,
                           "topologyGuardedPositionsCm": guarded,
                           "topologyGuardScale": guard_scale,
                           "topologyGuardDiagnostics": guard_diagnostics,
                           "ratio": ratio(output), "mesh": str(path.relative_to(DATA)),
                           "topologyGuardedMesh": str(guarded_path.relative_to(DATA)),
                           "globalOnlyMesh": str(base_path.relative_to(DATA)),
                           "localOnlyMesh": str(local_path.relative_to(DATA)),
                           "localRatioPreservedMesh": str(ratio_preserved_path.relative_to(DATA))}

    scores = []
    for person in manifest["rows"]:
        sid = int(person["subject"])
        fs_row, candidate = fs_by_id[sid], candidates[sid]
        raw = np.asarray(fs_row["geometry"]["positionsCm"], dtype=np.float64).reshape(468, 3)
        raw_ratio = ratio(raw)
        for scan_row in person["reference_scans"]:
            scan_path = COHORT / scan_row["scan"]
            scan_mesh = trimesh.load(scan_path, force="mesh", process=False)
            scan_vertices = np.asarray(scan_mesh.vertices, dtype=np.float64)
            scan_lm = read_obj(scan_path)[scan_indices]
            scan_ratio_marks = anchors(scan_lm, (31, 35, 39, 42))
            target_ratio = float(np.linalg.norm(scan_ratio_marks[0] - scan_ratio_marks[1]) /
                                 np.linalg.norm(scan_ratio_marks[2] - scan_ratio_marks[3]))
            iwd = float(np.linalg.norm(scan_lm[39] - scan_lm[42]))
            nose = scan_ratio_marks[:2].mean(axis=0)
            scan_sample = uniform_surface(scan_vertices, np.asarray(scan_mesh.faces), 7182 + sid)
            result = {"subject": sid, "captureKey": scan_row["capture_key"],
                      "ratioErrorPercent": {}, "surface": {}, "faceSurface": {}, "noseMeasurements": {},
                      "topologyGuardScale": candidate["topologyGuardScale"],
                      "topologyGuardDiagnostics": candidate["topologyGuardDiagnostics"]}
            for method, mesh in (("raw", raw), ("globalOnly", candidate["globalOnlyPositionsCm"]),
                                 ("localOnly", candidate["localOnlyPositionsCm"]),
                                 ("localOnlyRatioPreserved", candidate["localRatioPreservedPositionsCm"]),
                                 ("candidate", candidate["positionsCm"]),
                                 ("topologyGuarded", candidate["topologyGuardedPositionsCm"])):
                aligned = transform_mesh(mesh, anchors(mesh, STABLE_FS_IDS), anchors(scan_lm, STABLE_SCAN_IDS))
                sampled = uniform_surface(aligned, faces, 20261222 + sid)
                result["ratioErrorPercent"][method] = abs(ratio(mesh) / target_ratio - 1) * 100
                result["surface"][method] = surface_error(sampled, scan_sample, nose, iwd)
                result["faceSurface"][method] = face_region_surface_error(sampled, scan_sample, scan_lm, iwd)
                result["noseMeasurements"][method] = nose_metric_errors(aligned[np.asarray((168, tip_index, 2))], scan_lm, iwd)
            scores.append(result)

    method_map = {"ratio": ("ratioErrorPercent", None),
                  "noseSurface": ("surface", "symmetricChamferMeanPercentIwd"),
                  "faceSurface": ("faceSurface", "symmetricChamferMeanPercentIwd"),
                  "noseLength": ("noseMeasurements", "noseLength"),
                  "nasalHeight": ("noseMeasurements", "nasalHeight"),
                  "tipProtrusion": ("noseMeasurements", "tipProtrusion")}
    comparisons = {}
    for metric, (field, subkey) in method_map.items():
        comparisons[metric] = {}
        for comparison_name, baseline_name, candidate_name in (("globalOnlyMinusRaw", "raw", "globalOnly"),
                                                                ("localOnlyMinusRaw", "raw", "localOnly"),
                                                                ("localOnlyRatioPreservedMinusRaw", "raw", "localOnlyRatioPreserved"),
                                                                ("fullCandidateMinusRaw", "raw", "candidate"),
                                                                ("topologyGuardedMinusRaw", "raw", "topologyGuarded"),
                                                                ("localStageMinusGlobalOnly", "globalOnly", "candidate"),
                                                                ("fullCandidateMinusLocalOnly", "localOnly", "candidate")):
            values = []
            for row in scores:
                base = row[field][baseline_name] if subkey is None else row[field][baseline_name][subkey]
                cand = row[field][candidate_name] if subkey is None else row[field][candidate_name][subkey]
                values.append({"subject": row["subject"], "baseline": float(base), "candidate": float(cand)})
            by_subject = sorted({r["subject"] for r in values})
            delta = np.asarray([np.mean([r["candidate"] - r["baseline"] for r in values if r["subject"] == sid]) for sid in by_subject])
            boot = np.random.default_rng(93811).choice(delta, (30_000, len(delta)), replace=True).mean(axis=1)
            comparisons[metric][comparison_name] = {"baselineMean": float(np.mean([r["baseline"] for r in values])),
                "candidateMean": float(np.mean([r["candidate"] for r in values])),
                "candidateMinusBaselineMean": float(delta.mean()),
                "subjectBootstrapCi95": [float(v) for v in np.quantile(boot, [.025, .975])],
                "subjectsImproved": int((delta < 0).sum()), "subjectsWorsened": int((delta > 0).sum()),
                "independentSubjects": len(by_subject)}

    output = {"dataset": "iBUG 3dMDLab real", "trainingDataset": "RealDenseFace-Ava256 official train split",
        "trainingSubjects": len(train_rows), "trainingViewCount": targets.get("viewCount"),
        "selectedConfiguration": selected,
        "selectedTipVertex": tip_index,
        "protocol": f"Frozen low-rank local nasal residual selected by five-fold RealDenseFace train OOF, with tip endpoint vertex {tip_index}. Two-view Face Studio mesh is the only inference input. Scan landmarks are used for evaluation alignment and scan-derived ratio/measurement scoring only.",
        "comparisons": comparisons, "perScan": scores,
        "meshPathsBySubject": {str(s): {"globalOnly": r["globalOnlyMesh"], "localOnly": r["localOnlyMesh"],
                                         "localRatioPreserved": r["localRatioPreservedMesh"],
                                         "candidate": r["mesh"], "topologyGuarded": r["topologyGuardedMesh"]}
                           for s, r in candidates.items()},
        "topologyGuardProtocol": "For each input mesh, scan a fixed 201-point linear blend from raw to frozen correction. Select the largest blend with no triangle orientation reversal and all triangle areas between 0.1 and 10 times the raw area. Uses no scan data or accuracy labels.",
        "limitations": ["Four independent subjects and eight scans.", "The 3dMDLab pilot has been used in other development analyses; this transfer is frozen but not a fresh untouched cohort.", "Custom sampled-surface metrics are not official ITWMM scores.", "No 3dMDLab values were used in fitting or selection."]}
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output_path.relative_to(DATA)), "selected": selected,
                      "comparisons": comparisons}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=Path, default=TARGETS_PATH)
    parser.add_argument("--training-predictions", type=Path, default=TRAIN_PREDICTIONS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    main(args.targets, args.training_predictions, args.output)
