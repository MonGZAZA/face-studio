"""Paired RealDenseFace validation comparison of frozen 3/5-view correctors."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from dense_ply_io import read_ply
from experiment_normal_guided_local_alar_correction import load_surfaces, score_surfaces
from score_realdenseface_shape_correction_surface import similarity_transform

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT_DIR = DATA / "skullptor-normal-estimator"
FIVE = OUT_DIR / "surface-aware-projected-corrector-area-guard5.json"
THREE = OUT_DIR / "surface-aware-projected-corrector-area-guard3.json"
FIVE_MESH = OUT_DIR / "surface-aware-projected-corrector-area-guard5-meshes"
THREE_MESH = OUT_DIR / "surface-aware-projected-corrector-area-guard3-meshes"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
ASSETS = DATA / "dense-weights/realdenseface-flame-assets.npz"
BASE_REPORT = OUT_DIR / "generic-dinov2-normal-guided-mesh-validation.json"


def paired(candidate: np.ndarray, baseline: np.ndarray, seed: int) -> dict:
    delta = np.asarray(candidate, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    draws = np.random.default_rng(seed).choice(delta, (50_000, len(delta)), replace=True).mean(axis=1)
    return {"candidateMinusFiveViewMean": float(delta.mean()),
            "ci95": [float(x) for x in np.quantile(draws, [.025, .975])],
            "subjectsThreeViewBetter": int(np.sum(delta < 0)),
            "subjectsThreeViewWorse": int(np.sum(delta > 0))}


def world_mesh(path: Path, reference: np.ndarray) -> np.ndarray:
    mesh, _ = read_ply(path)
    mesh = mesh.astype(np.float64) * 10.  # stored PLYs are in cm; registrations are in mm
    anchors = np.asarray([129, 358, 133, 362], dtype=np.int64)
    rotation, scale, translation = similarity_transform(mesh[anchors], reference)
    return scale * mesh @ rotation + translation


def main() -> None:
    five = json.loads(FIVE.read_text(encoding="utf-8"))
    three = json.loads(THREE.read_text(encoding="utf-8"))
    if five["trainingSubjects"] != three["trainingSubjects"] or five["validationSubjects"] != three["validationSubjects"]:
        raise ValueError("3/5-view correctors do not share the same identity splits")
    baseline = json.loads(BASE_REPORT.read_text(encoding="utf-8"))
    baseline_rows = {int(row["subject"]): row for row in baseline["rows"]}
    targets = json.loads(TARGETS.read_text(encoding="utf-8"))["datasets"]["validation"]["rows"]
    target_rows = {int(row["subject"]): row for row in targets}
    subject_ids = sorted(int(s) for s in five["validationMetrics"]["perSubject"])
    region_faces = np.load(ASSETS, allow_pickle=False)["key_region_faces"].astype(np.int64)
    faces = np.asarray(json.loads((DATA / "realdenseface-face-studio-meshes.json").read_text(encoding="utf-8"))["triangles"], dtype=np.int64).reshape(-1, 3)
    base_rows = [baseline_rows[s] for s in subject_ids]
    surfaces = load_surfaces(base_rows, target_rows, faces, region_faces)
    mesh3, mesh5 = {}, {}
    for subject in subject_ids:
        refs = np.asarray(target_rows[subject]["referencePointsWorld"], dtype=np.float64)
        mesh3[subject] = world_mesh(THREE_MESH / f"validation-{subject:03d}.ply", refs)
        mesh5[subject] = world_mesh(FIVE_MESH / f"validation-{subject:03d}.ply", refs)
    score3 = {int(row["subject"]): row for row in score_surfaces(base_rows, mesh3, faces, surfaces)}
    score5 = {int(row["subject"]): row for row in score_surfaces(base_rows, mesh5, faces, surfaces)}
    rows = []
    metrics = {"wholeSurfaceMeanMm": [], "faceRegionSurfaceMeanMm": [],
               "correspondingVertexMeanMm": [], "noseLengthMaeMm": [],
               "nasalHeightMaeMm": [], "tipProjectionMaeMm": [],
               "alarWidthMaeMm": [], "ratioApePercent": []}
    three_metrics = three["validationMetrics"]["perSubject"]
    five_metrics = five["validationMetrics"]["perSubject"]
    for s in subject_ids:
        row = {"subject": s,
               "threeView": {**three_metrics[str(s)],
                             "wholeSurfaceMeanMm": score3[s]["wholeSurface"]["mean_mm"],
                             "faceRegionSurfaceMeanMm": score3[s]["faceRegionSurface"]["mean_mm"]},
               "fiveView": {**five_metrics[str(s)],
                            "wholeSurfaceMeanMm": score5[s]["wholeSurface"]["mean_mm"],
                            "faceRegionSurfaceMeanMm": score5[s]["faceRegionSurface"]["mean_mm"]}}
        rows.append(row)
        for metric in metrics:
            metrics[metric].append((row["threeView"][metric], row["fiveView"][metric]))
    metrics_out = {}
    for i, (name, pairs) in enumerate(metrics.items()):
        a, b = np.asarray(pairs, dtype=np.float64).T
        metrics_out[name] = {"threeViewMean": float(a.mean()), "fiveViewMean": float(b.mean()),
                             **paired(a, b, 20261240 + i)}
    result = {"dataset": "RealDenseFace-Ava256 registered-scan validation; exploratory reused cohort",
              "subjects": len(subject_ids),
              "comparison": "Same scan identities and scan references; five-view checkpoint versus a checkpoint trained with random three-of-five view subsets and selected on fixed views 0,2,4.",
              "trainingSubjectCount": three["trainingSubjects"],
              "earlyStopSubjectCount": three["earlyStopSubjects"],
              "threeViewBestEpoch": three["bestEpoch"], "fiveViewBestEpoch": five["bestEpoch"],
              "meshQuality": {"threeView": three["meshQuality"], "fiveView": five["meshQuality"]},
              "metrics": metrics_out, "rows": rows,
              "limitations": ["This validation cohort has extensive prior project use and is exploratory, not an untouched final test.",
                              "Both mesh predictions are produced from five-view Face Studio baseline meshes; the experiment varies available correction views, not base-mesh reconstruction inputs.",
                              "The face-region score is not a nose-only surface score; nose-specific landmarks and measurements are separately reported."]}
    out = OUT_DIR / "surface-aware-corrector-three-vs-five-view-validation.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "subjects": len(subject_ids), "metrics": metrics_out,
                      "meshQuality": result["meshQuality"]}, indent=2))


if __name__ == "__main__":
    main()
