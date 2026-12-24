"""Diagnostic alpha sweep for a frozen RealDenseFace mesh corrector.

All alpha values are reported; the four-person 3dMDLab cohort is not used to
select a candidate. The scan is used only for the shared seven-anchor
alignment and final metric calculation. Outputs compare with the saved,
same-image Face Studio, UVFaceFusion, and VGGTFace reference scores.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import trimesh

from score_3dmdlab_face_studio_surface import (
    face_region_surface_error, surface_error, uniform_surface,
)
from score_3dmdlab_surface import read_obj, transform_mesh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TRANSFER = DATA / "skullptor-normal-estimator" / "3dmdlab-global-image-surface-corrector.json"
BASE_SCORE = DATA / "dense-benchmark" / "3dmdlab-face-studio-surface-comparison.json"
MANIFEST = DATA / "3dmdlab-real" / "input-manifest.json"
OUTPUT = DATA / "skullptor-normal-estimator" / "global-image-surface-residual-shrinkage-sweep-3dmdlab.json"
ALPHAS = (0., .125, .25, .375, .5, .625, .75, .875, 1.)
STABLE_FS = np.asarray((33, 133, 362, 263, 61, 291, 152), dtype=np.int64)
STABLE_SCAN = np.asarray((36, 39, 42, 45, 48, 54, 8), dtype=np.int64)
RATIO_IDS = np.asarray((31, 35, 39, 42), dtype=np.int64)


def paired_ci(candidate: dict[int, float], baseline: dict[int, float], seed: int) -> dict:
    ids = sorted(candidate)
    delta = np.asarray([candidate[s] - baseline[s] for s in ids], dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = rng.choice(delta, (50_000, len(delta)), replace=True).mean(axis=1)
    return {
        "candidateMinusBaseline": float(delta.mean()),
        "ci95": [float(x) for x in np.quantile(samples, [.025, .975])],
        "subjectsImproved": int((delta < 0).sum()),
        "subjectsWorsened": int((delta > 0).sum()),
    }


def mean_by_subject(rows: list[dict], method: str, metric: str, source: str) -> dict[int, float]:
    values: dict[int, list[float]] = {}
    for row in rows:
        subject = int(row["subject"])
        if source in ("candidate", "baseline"):
            key = metric if source == "candidate" else "baseline" + metric[0].upper() + metric[1:]
            value = float(row[key])
        elif metric == "ratioMapePercent":
            value = float(row["ratioErrorsPercent"][method])
        else:
            key = "surface" if metric == "noseSurfacePercentIwd" else "faceSurface"
            value = float(row[key][method]["symmetricChamferMeanPercentIwd"])
        values.setdefault(subject, []).append(value)
    return {subject: float(np.mean(items)) for subject, items in values.items()}


def main() -> None:
    transfer = json.loads(TRANSFER.read_text(encoding="utf-8"))
    baseline_report = json.loads(BASE_SCORE.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    scan_rows = {(int(row["subject"]), scan["capture_key"]): scan
                 for row in manifest["rows"] for scan in row["reference_scans"]}
    with (ROOT / "research" / "external" / "itwmm" / "evaluation" /
          "lsfm_lms_indexes.pkl").open("rb") as stream:
        lsfm = np.asarray(pickle.load(stream), dtype=np.int64)

    alpha_rows: dict[float, list[dict]] = {alpha: [] for alpha in ALPHAS}
    for pred in transfer["rows"]:
        subject, capture = int(pred["subject"]), str(pred["captureKey"])
        scan_row = scan_rows[(subject, capture)]
        mesh_record = transfer["predictedMeshes"][str(subject)]
        faces = np.asarray(mesh_record["faces"], dtype=np.int64)
        baseline_cm = np.asarray(mesh_record["baselineCm"], dtype=np.float64)
        predicted_cm = np.asarray(mesh_record["refinedCm"], dtype=np.float64)
        baseline_mm = baseline_cm * 10.
        delta_mm = (predicted_cm - baseline_cm) * 10.
        scan_path = DATA / "3dmdlab-real" / scan_row["scan"]
        scan_vertices = read_obj(scan_path)
        scan_mesh = trimesh.load(scan_path, force="mesh", process=False)
        scan_marks = scan_vertices[lsfm]
        target_anchors = scan_marks[STABLE_SCAN]
        ratio_marks = scan_marks[RATIO_IDS]
        eye_width = float(np.linalg.norm(ratio_marks[2] - ratio_marks[3]))
        nose_center = ratio_marks[:2].mean(axis=0)
        baseline_aligned = transform_mesh(baseline_mm, baseline_mm[STABLE_FS], target_anchors)
        target_surface = uniform_surface(np.asarray(scan_mesh.vertices), np.asarray(scan_mesh.faces),
                                         7182 + subject)
        baseline_surface = uniform_surface(baseline_aligned, faces, 20261222 + subject)
        reference_ratio = float(scan_row["ratio"])
        baseline_ratio = float(np.linalg.norm(baseline_mm[129] - baseline_mm[358]) /
                               np.linalg.norm(baseline_mm[133] - baseline_mm[362]))
        for alpha in ALPHAS:
            candidate = baseline_mm + alpha * delta_mm
            aligned = transform_mesh(candidate, candidate[STABLE_FS], target_anchors)
            # Use the same deterministic surface-sampling seed at every alpha.
            candidate_surface = uniform_surface(aligned, faces, 20261222 + subject)
            score = {
                "noseSurfacePercentIwd": surface_error(
                    candidate_surface, target_surface, nose_center, eye_width
                )["symmetricChamferMeanPercentIwd"],
                "faceSurfacePercentIwd": face_region_surface_error(
                    candidate_surface, target_surface, scan_marks, eye_width
                )["symmetricChamferMeanPercentIwd"],
            }
            ratio = float(np.linalg.norm(candidate[129] - candidate[358]) /
                          np.linalg.norm(candidate[133] - candidate[362]))
            alpha_rows[alpha].append({
                "subject": subject, "captureKey": capture,
                "noseSurfacePercentIwd": float(score["noseSurfacePercentIwd"]),
                "faceSurfacePercentIwd": float(score["faceSurfacePercentIwd"]),
                "ratioMapePercent": abs(ratio / reference_ratio - 1.) * 100.,
                "baselineNoseSurfacePercentIwd": float(surface_error(
                    baseline_surface, target_surface, nose_center, eye_width
                )["symmetricChamferMeanPercentIwd"]),
                "baselineFaceSurfacePercentIwd": float(face_region_surface_error(
                    baseline_surface, target_surface, scan_marks, eye_width
                )["symmetricChamferMeanPercentIwd"]),
                "baselineRatioMapePercent": abs(baseline_ratio / reference_ratio - 1.) * 100.,
            })

    references = baseline_report["rows"]
    output_rows = []
    for alpha in ALPHAS:
        rows = alpha_rows[alpha]
        candidate = {
            metric: mean_by_subject(rows, "", metric, "candidate")
            for metric in ("noseSurfacePercentIwd", "faceSurfacePercentIwd", "ratioMapePercent")
        }
        comparisons = {}
        for method in ("Face Studio", "UVFaceFusion", "VGGTFace"):
            comparisons[method] = {}
            for metric in candidate:
                if method == "Face Studio":
                    baseline = mean_by_subject(rows, method, metric, "baseline")
                else:
                    baseline = mean_by_subject(references, method, metric, "competitor")
                comparisons[method][metric] = paired_ci(
                    candidate[metric], baseline, 202612230 + int(alpha * 1000) + len(comparisons)
                )
        output_rows.append({
            "alpha": alpha,
            "mean": {metric: float(np.mean(list(values.values())))
                     for metric, values in candidate.items()},
            "pairedComparisons": comparisons,
            "perSubject": rows,
        })

    output = {
        "method": "linear residual shrinkage of the frozen RealDenseFace surface-loss corrector",
        "alphas": list(ALPHAS), "independentSubjects": 4, "scanReferences": 8,
        "selection": "none; report the full alpha sweep as a diagnostic, do not select on 3dMDLab",
        "alignment": "same seven non-nasal anchors and same scorer as the existing external pilot",
        "baselineComparisons": "Same-input official Face Studio, UVFaceFusion, and VGGTFace metrics from the existing matched benchmark report",
        "results": output_rows,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "results": [
        {"alpha": r["alpha"], "mean": r["mean"], "vsFaceStudio": r["pairedComparisons"]["Face Studio"],
         "vsUVFaceFusion": r["pairedComparisons"]["UVFaceFusion"]} for r in output_rows
    ]}, indent=2))


if __name__ == "__main__":
    main()
