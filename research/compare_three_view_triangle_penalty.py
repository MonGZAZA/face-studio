"""Paired validation ablation of the three-view mesh triangle-validity loss."""
from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np

from dense_ply_io import read_ply
from experiment_normal_guided_local_alar_correction import load_surfaces, score_surfaces
from score_realdenseface_shape_correction_surface import similarity_transform

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT_DIR = DATA / "skullptor-normal-estimator"
BASE = OUT_DIR / "surface-aware-projected-corrector-area-guard3.json"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
ASSETS = DATA / "dense-weights/realdenseface-flame-assets.npz"
BASE_REPORT = OUT_DIR / "generic-dinov2-normal-guided-mesh-validation.json"


def aligned_mesh(path: Path, reference: np.ndarray) -> np.ndarray:
    vertices, _ = read_ply(path)
    anchors = np.asarray([129, 358, 133, 362], dtype=np.int64)
    rotation, scale, translation = similarity_transform(vertices[anchors].astype(np.float64) * 10., reference)
    return scale * (vertices.astype(np.float64) * 10.) @ rotation + translation


def paired(candidate: np.ndarray, baseline: np.ndarray, seed: int) -> dict:
    delta = np.asarray(candidate, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    draws = np.random.default_rng(seed).choice(delta, (50_000, len(delta)), replace=True).mean(axis=1)
    return {
        "candidateMean": float(np.mean(candidate)),
        "baselineMean": float(np.mean(baseline)),
        "candidateMinusBaselineMean": float(delta.mean()),
        "pairedBootstrapCI95": [float(x) for x in np.quantile(draws, [.025, .975])],
        "candidateBetterSubjects": int(np.sum(delta < 0)),
        "candidateWorseSubjects": int(np.sum(delta > 0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-report", type=Path, default=BASE)
    parser.add_argument("--baseline-mesh-dir", type=Path,
                        default=OUT_DIR / "surface-aware-projected-corrector-area-guard3-meshes")
    parser.add_argument("--candidate-report", type=Path,
                        default=OUT_DIR / "surface-aware-projected-corrector-area-guard3-triangle10.json")
    parser.add_argument("--candidate-mesh-dir", type=Path,
                        default=OUT_DIR / "surface-aware-projected-corrector-area-guard3-triangle10-meshes")
    parser.add_argument("--output", type=Path,
                        default=OUT_DIR / "surface-aware-corrector-three-view-triangle-penalty-ablation.json")
    args = parser.parse_args()
    base = json.loads(args.baseline_report.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate_report.read_text(encoding="utf-8"))
    for key in ("trainingSubjects", "earlyStopSubjects", "validationSubjects"):
        if base[key] != candidate[key]:
            raise ValueError(f"runs differ in {key}")
    base_report = json.loads(BASE_REPORT.read_text(encoding="utf-8"))
    base_rows = {int(row["subject"]): row for row in base_report["rows"]}
    targets = json.loads(TARGETS.read_text(encoding="utf-8"))["datasets"]["validation"]["rows"]
    target_rows = {int(row["subject"]): row for row in targets}
    subjects = sorted(int(s) for s in base["validationMetrics"]["perSubject"])
    region_faces = np.load(ASSETS, allow_pickle=False)["key_region_faces"].astype(np.int64)
    faces = np.asarray(json.loads((DATA / "realdenseface-face-studio-meshes.json").read_text(encoding="utf-8"))["triangles"], dtype=np.int64).reshape(-1, 3)
    rows_for_surface = [base_rows[s] for s in subjects]
    surfaces = load_surfaces(rows_for_surface, target_rows, faces, region_faces)
    mesh_base, mesh_candidate = {}, {}
    for subject in subjects:
        reference = np.asarray(target_rows[subject]["referencePointsWorld"], dtype=np.float64)
        mesh_base[subject] = aligned_mesh(args.baseline_mesh_dir / f"validation-{subject:03d}.ply", reference)
        mesh_candidate[subject] = aligned_mesh(args.candidate_mesh_dir / f"validation-{subject:03d}.ply", reference)
    surface_base = {int(r["subject"]): r for r in score_surfaces(rows_for_surface, mesh_base, faces, surfaces)}
    surface_candidate = {int(r["subject"]): r for r in score_surfaces(rows_for_surface, mesh_candidate, faces, surfaces)}
    metric_names = ["wholeSurfaceMeanMm", "faceRegionSurfaceMeanMm", "correspondingVertexMeanMm",
                    "noseLengthMaeMm", "nasalHeightMaeMm", "tipProjectionMaeMm", "alarWidthMaeMm", "ratioApePercent"]
    metrics = {}
    for index, name in enumerate(metric_names):
        left, right = [], []
        for subject in subjects:
            if name == "wholeSurfaceMeanMm":
                left.append(surface_base[subject]["wholeSurface"]["mean_mm"])
                right.append(surface_candidate[subject]["wholeSurface"]["mean_mm"])
            elif name == "faceRegionSurfaceMeanMm":
                left.append(surface_base[subject]["faceRegionSurface"]["mean_mm"])
                right.append(surface_candidate[subject]["faceRegionSurface"]["mean_mm"])
            else:
                left.append(base["validationMetrics"]["perSubject"][str(subject)][name])
                right.append(candidate["validationMetrics"]["perSubject"][str(subject)][name])
        metrics[name] = paired(np.asarray(right), np.asarray(left), 20261250 + index)
    output = {
        "dataset": "RealDenseFace-Ava256 registered-scan validation; exploratory reused cohort",
        "subjects": len(subjects),
        "comparison": "Paired three-view correctors with identical data split, view sampling policy, initialization, losses, and training schedule; candidate uses a different triangle-validity penalty setting.",
        "triangleValidity": {
            "baseline": {"weight": base["triangleValidityWeight"], "topFraction": base.get("triangleValidityTopFraction", 0.0)},
            "candidate": {"weight": candidate["triangleValidityWeight"], "topFraction": candidate.get("triangleValidityTopFraction", 0.0)}
        },
        "bestEpoch": {"baseline": base["bestEpoch"], "candidate": candidate["bestEpoch"]},
        "meshQuality": {
            "baseline": {"triangleValidity": output_settings(base), "counts": base["meshQuality"]},
            "candidate": {"triangleValidity": output_settings(candidate), "counts": candidate["meshQuality"]}
        },
        "metrics": metrics,
        "limitations": [
            "Only 11 validation identities; this cohort has been used repeatedly for project development and is not a final test set.",
            "Results are for correction of existing five-view Face Studio baseline meshes, not a new end-to-end reconstruction model.",
            "A single training seed was used for each setting; this ablation does not estimate training-seed variance."
        ]
    }
    out = args.output
    out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "subjects": len(subjects), "metrics": metrics,
                      "meshQuality": output["meshQuality"]}, indent=2))


def output_settings(report: dict) -> dict:
    return {"weight": report["triangleValidityWeight"],
            "topFraction": report.get("triangleValidityTopFraction", 0.0)}


if __name__ == "__main__":
    main()
