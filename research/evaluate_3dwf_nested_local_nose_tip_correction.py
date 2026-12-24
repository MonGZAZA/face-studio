"""Nested scan-supervised local nose-tip correction for 3DWF sensor meshes.

The reference is 3DWF's paired low-resolution Kinect 2K point cloud plus its
five sensor landmarks, not the high-resolution Faro scans. Selection uses
subject-disjoint inner folds; final metric values are exact outer-fold scores.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from dense_ply_io import write_ply
from evaluate_3dwf_nested_sensor_shape_correction import (
    ALPHAS, ARCHIVE, DATA, FACE_TOPOLOGY, MESH_FILE, anchors,
    estimate_template_residual, fold_for, score, similarity, transform,
)
from evaluate_3dwf_nested_surface_nose_tradeoff import selection_score
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks

OUT = DATA / "3dwf-nested-local-nose-tip-correction.json"
MESH_DIR = DATA / "3dwf-nested-local-nose-tip-meshes"
SIGMAS_IOD = (0.08, 0.16, 0.32)
TIP_AMPLITUDES = (0.25, 0.5, 1.0)
LAMBDA_TIP = 1.0


def direct_tip_residual(ids, records, landmarks) -> np.ndarray:
    residuals = []
    for sid in ids:
        vertices = records[sid]["vertices"]
        sim = similarity(anchors(vertices), landmarks[sid][[0, 1, 3]])
        aligned = transform(vertices, sim)
        world_delta = landmarks[sid][2] - aligned[1]
        scale, rotation, _ = sim
        residuals.append(world_delta @ rotation.T / max(scale, 1e-12))
    return np.median(np.stack(residuals), axis=0)


def local_field(vertices: np.ndarray, sigma_iod: float) -> np.ndarray:
    tip = vertices[1]
    iod = float(np.linalg.norm(anchors(vertices)[0] - anchors(vertices)[1]))
    distance = np.linalg.norm(vertices - tip, axis=1)
    return np.exp(-0.5 * (distance / max(sigma_iod * iod, 1e-12)) ** 2)


def apply_tip(vertices: np.ndarray, delta: np.ndarray, sigma: float, amplitude: float) -> np.ndarray:
    field = local_field(vertices, sigma)
    return vertices + float(amplitude) * field[:, None] * delta[None, :]


def mesh_quality(before: np.ndarray, after: np.ndarray, faces: np.ndarray) -> dict:
    a, b = before[faces], after[faces]
    n0 = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    n1 = np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0])
    area0, area1 = np.linalg.norm(n0, axis=1), np.linalg.norm(n1, axis=1)
    ratios = area1 / np.maximum(area0, 1e-12)
    return {"degenerate": int(np.sum(area1 < 1e-10)),
            "orientationFlips": int(np.sum(np.sum(n0 * n1, axis=1) < 0)),
            "areaRatioBelow0_1": int(np.sum(ratios < .1)),
            "areaRatioAbove10": int(np.sum(ratios > 10))}


def summarize(rows, baseline_rows, metric, rng):
    by = {r["subject"]: r[metric] for r in rows}
    base = {r["subject"]: r[metric] for r in baseline_rows}
    ids = sorted(by)
    delta = np.asarray([by[sid] - base[sid] for sid in ids])
    boot = rng.choice(delta, size=(20_000, len(delta)), replace=True).mean(axis=1)
    return {"baselineMean": float(np.mean([base[sid] for sid in ids])),
            "candidateMean": float(np.mean([by[sid] for sid in ids])),
            "candidateMinusBaseline": float(delta.mean()),
            "subjectBootstrap95": [float(x) for x in np.quantile(boot, [.025, .975])],
            "subjectsImproved": int(np.sum(delta < 0)), "subjectsWorsened": int(np.sum(delta > 0))}


def main() -> None:
    mesh_data = json.loads(MESH_FILE.read_text(encoding="utf-8"))
    topology = json.loads(FACE_TOPOLOGY.read_text(encoding="utf-8"))
    faces = np.asarray(topology["rows"][0]["triangles"], dtype=np.int64).reshape(-1, 3)
    records = {int(r["subject"]): {"vertices": np.asarray(r["positionsCm"], dtype=np.float64).reshape(-1, 3)}
               for r in mesh_data["rows"]}
    clouds, landmarks = {}, {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for sid in records:
            clouds[sid] = parse_cloud(archive, sid)
            landmarks[sid] = parse_landmarks(archive, sid)
    folds = {k: sorted(sid for sid in records if fold_for(sid) == k) for k in range(5)}
    baseline_data = json.loads((DATA / "3dwf-nested-sensor-shape-correction.json").read_text(encoding="utf-8"))
    baseline = {int(sid): row for sid, row in baseline_data["baselinePerSubject"].items()}
    surface_only_data = json.loads((DATA / "3dwf-nested-surface-nose-tradeoff.json").read_text(encoding="utf-8"))
    surface_only = {int(r["subject"]): r for r in surface_only_data["rowsByWeight"]["0.0"]}
    if set(baseline) != set(records) or set(surface_only) != set(records):
        raise ValueError("Frozen 3DWF subject sets do not match current records")

    rows, fold_reports = [], []
    configs = [(sigma, amp) for sigma in SIGMAS_IOD for amp in TIP_AMPLITUDES]
    for outer in range(5):
        test_ids = folds[outer]
        validation_fold = (outer + 1) % 5
        validation_ids = folds[validation_fold]
        inner_train_ids = [sid for fold, ids in folds.items() if fold not in (outer, validation_fold) for sid in ids]
        inner_surface_residual, _ = estimate_template_residual(inner_train_ids, records, clouds, landmarks)
        inner_tip_delta = direct_tip_residual(inner_train_ids, records, landmarks)
        val_metrics = {config: [] for config in configs}
        val_base_metrics = []
        for sid in validation_ids:
            base_mesh = records[sid]["vertices"] + inner_surface_residual
            val_base_metrics.append(selection_score(base_mesh, faces, clouds[sid], landmarks[sid], sid))
            for sigma, amplitude in configs:
                candidate = apply_tip(base_mesh, inner_tip_delta, sigma, amplitude)
                val_metrics[(sigma, amplitude)].append(selection_score(candidate, faces, clouds[sid], landmarks[sid], sid))
        base_surface = float(np.mean([r["symmetricMeanPercentIod"] for r in val_base_metrics]))
        base_tip = float(np.mean([r["noseTipErrorPercentIod"] for r in val_base_metrics]))
        objectives = {}
        for config, candidates in val_metrics.items():
            surface = float(np.mean([r["symmetricMeanPercentIod"] for r in candidates]))
            tip = float(np.mean([r["noseTipErrorPercentIod"] for r in candidates]))
            objectives[config] = surface / max(base_surface, 1e-9) + LAMBDA_TIP * tip / max(base_tip, 1e-9)
        selected = min(configs, key=lambda cfg: (objectives[cfg], cfg[1], cfg[0]))

        outer_train_ids = [sid for fold, ids in folds.items() if fold != outer for sid in ids]
        surface_residual, _ = estimate_template_residual(outer_train_ids, records, clouds, landmarks)
        tip_delta = direct_tip_residual(outer_train_ids, records, landmarks)
        sigma, amplitude = selected
        for sid in test_ids:
            base_mesh = records[sid]["vertices"] + surface_residual
            candidate = apply_tip(base_mesh, tip_delta, sigma, amplitude)
            metric = score(candidate, faces, clouds[sid], landmarks[sid], sid)
            quality = mesh_quality(base_mesh, candidate, faces)
            path = MESH_DIR / f"subject-{sid:03d}.ply"
            path.parent.mkdir(parents=True, exist_ok=True)
            write_ply(path, SimpleNamespace(vertices=candidate, triangles=faces))
            rows.append({"subject": sid, "outerFold": outer, "selectedSigmaIod": sigma,
                         "selectedTipAmplitude": amplitude, "learnedTipDeltaCanonical": tip_delta.tolist(),
                         "surfaceOnly": {k: v for k, v in surface_only[sid].items()
                                         if k in ("symmetricMeanPercentIod", "scanToMeshMeanPercentIod",
                                                  "meshToScanMeanPercentIod", "noseTipErrorPercentIod",
                                                  "oppositeMouthCornerErrorPercentIod")},
                         "candidate": metric, "meshQuality": quality,
                         "meshPly": str(path.relative_to(DATA))})
        fold_reports.append({"outerFold": outer, "testSubjects": test_ids,
                             "validationFold": validation_fold, "innerTrainSubjects": len(inner_train_ids),
                             "selectedSigmaIod": sigma, "selectedTipAmplitude": amplitude,
                             "innerValidationObjective": {f"sigma={k[0]},amplitude={k[1]}": float(v)
                                                          for k, v in objectives.items()}})

    candidate_rows = [{"subject": r["subject"], **r["candidate"]} for r in rows]
    surface_rows = [{"subject": r["subject"], **r["surfaceOnly"]} for r in rows]
    baseline_rows = [{"subject": sid, **values} for sid, values in baseline.items()]
    rng = np.random.default_rng(20261223)
    metrics = ("symmetricMeanPercentIod", "scanToMeshMeanPercentIod", "meshToScanMeanPercentIod",
               "noseTipErrorPercentIod", "oppositeMouthCornerErrorPercentIod")
    summary = {metric: {"vsRawFaceStudio": summarize(candidate_rows, baseline_rows, metric, rng),
                        "vsSurfaceOnlyResidual": summarize(candidate_rows, surface_rows, metric, rng)}
               for metric in metrics}
    quality_totals = {key: int(sum(r["meshQuality"][key] for r in rows)) for key in rows[0]["meshQuality"]}
    result = {
        "dataset": "3DWF paired RGB and low-resolution Kinect 2K point clouds",
        "method": "Training-fold median direct nose-tip landmark residual applied as a Gaussian local field to a nested surface-residual-corrected mesh",
        "n": len(rows), "outerFolds": fold_reports,
        "selectionProtocol": "Nested five-fold subject split. Inner-fold objective is equal-weight relative sampled-surface error plus relative nose-tip error. Tip support sigma and amplitude selected only on the inner validation fold. Outer folds scored by exact triangle-distance metric.",
        "innerSurfaceSelectionProxy": "Deterministic 16,000 area-uniform surface samples; same proxy for the surface-residual base and each tip-correction candidate.",
        "tipCorrectionGrid": {"sigmaIOD": list(SIGMAS_IOD), "amplitude": list(TIP_AMPLITUDES), "lambdaTip": LAMBDA_TIP},
        "summary": summary, "meshQualityTotals": quality_totals, "rows": rows,
        "limitations": [
            "The 2K Kinect point clouds and sensor landmarks are coarse references, not high-resolution Faro scans.",
            "No scan-defined alar-width labels are available; the mesh-derived alar ratio is not an accuracy result.",
            "Tip correction is a cohort-level median residual; the experiment does not demonstrate cross-dataset transfer.",
            "The result is nested out-of-fold development evidence, not a frozen external-model leaderboard result.",
        ],
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selected": [{k: f[k] for k in
                      ("outerFold", "selectedSigmaIod", "selectedTipAmplitude")} for f in fold_reports],
                      "summary": summary, "meshQualityTotals": quality_totals}, indent=2))


if __name__ == "__main__":
    main()
