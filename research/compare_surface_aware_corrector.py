"""Score the surface-aware candidate and compare it with matched baselines."""
from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np

import experiment_normal_guided_local_alar_correction as alar
from dense_ply_io import read_ply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT_DIR = DATA / "skullptor-normal-estimator"
PREDICTION = OUT_DIR / "surface-aware-projected-corrector-area-guard5.json"
MESH_DIR = OUT_DIR / "surface-aware-projected-corrector-area-guard5-meshes"
BASE_REPORT = OUT_DIR / "generic-dinov2-normal-guided-mesh-validation.json"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
FS = DATA / "realdenseface-face-studio-meshes.json"
ASSETS = DATA / "dense-weights" / "realdenseface-flame-assets.npz"
OUTPUT = OUT_DIR / "surface-aware-projected-corrector-area-guard5-competitor-comparison.json"


def paired(candidate, competitor, seed):
    delta = np.asarray(candidate) - np.asarray(competitor)
    draws = np.random.default_rng(seed).choice(delta, (50_000, len(delta)), replace=True).mean(1)
    return {"candidateMinusCompetitor": float(delta.mean()),
            "ci95": [float(x) for x in np.quantile(draws, [.025, .975])],
            "candidateBetter": int((delta < 0).sum()), "candidateWorse": int((delta > 0).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, default=PREDICTION)
    parser.add_argument("--mesh-dir", type=Path, default=MESH_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    prediction_path = args.prediction if args.prediction.is_absolute() else ROOT / args.prediction
    mesh_dir = args.mesh_dir if args.mesh_dir.is_absolute() else ROOT / args.mesh_dir
    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    candidate = json.loads(prediction_path.read_text(encoding="utf-8"))
    baseline = json.loads(BASE_REPORT.read_text(encoding="utf-8"))["rows"]
    bmap = {int(r["subject"]): r for r in baseline}
    target_rows = json.loads(TARGETS.read_text(encoding="utf-8"))["datasets"]["validation"]["rows"]
    tmap = {int(r["subject"]): r for r in target_rows}
    fs = json.loads(FS.read_text(encoding="utf-8"))
    faces = np.asarray(fs["triangles"], dtype=np.int64).reshape(-1, 3)
    region_faces = np.load(ASSETS, allow_pickle=False)["key_region_faces"].astype(np.int64)
    subject_map = candidate.get("validationMetrics", {}).get("perSubject", candidate.get("qualityBySubject", {}))
    ids = sorted(map(int, subject_map))
    rows = [bmap[s] for s in ids]
    targets = {s: tmap[s] for s in ids}
    surfaces = alar.load_surfaces(rows, targets, faces, region_faces)
    mesh_scores, surface_candidates = {}, {}
    for subject in ids:
        vertices, mesh_faces = read_ply(mesh_dir / f"validation-{subject:03d}.ply")
        if not np.array_equal(mesh_faces, faces):
            raise ValueError(f"Topology mismatch for subject {subject}")
        points = vertices.astype(np.float64) * 10.
        rot, scale, trans = alar.similarity_transform(
            points[alar.ANCHORS], np.asarray(tmap[subject]["referencePointsWorld"], dtype=np.float64))
        surface_candidates[subject] = scale * points @ rot + trans
        candidate_ratio = (np.linalg.norm(points[129] - points[358]) /
                           np.linalg.norm(points[133] - points[362]))
        reference = float(tmap[subject]["referenceRatio"])
        competitor_scores = bmap[subject]["competitors"]
        mesh_scores[str(subject)] = {
            "faceSurfaceMm": None,
            "ratioApePercent": abs(float(candidate_ratio) / reference - 1) * 100,
            "competitors": {
                name: {"faceSurfaceMm": float(competitor_scores[name]["faceRegionSurface"]["mean_mm"]),
                       "ratioApePercent": abs(float(competitor_scores[name]["noseWidthOverInnerCanthal"]) / reference - 1) * 100}
                for name in ("UVFaceFusion", "VGGTFace")
            },
        }
    surface_rows = alar.score_surfaces(rows, surface_candidates, faces, surfaces)
    for row in surface_rows:
        mesh_scores[str(row["subject"])]["faceSurfaceMm"] = float(row["faceRegionSurface"]["mean_mm"])
    comparisons = {}
    for idx, name in enumerate(("UVFaceFusion", "VGGTFace")):
        face = np.asarray([mesh_scores[str(s)]["faceSurfaceMm"] for s in ids])
        other_face = np.asarray([mesh_scores[str(s)]["competitors"][name]["faceSurfaceMm"] for s in ids])
        ratio = np.asarray([mesh_scores[str(s)]["ratioApePercent"] for s in ids])
        other_ratio = np.asarray([mesh_scores[str(s)]["competitors"][name]["ratioApePercent"] for s in ids])
        comparisons[name] = {
            "faceRegionSurface": {"candidateMeanMm": float(face.mean()), "competitorMeanMm": float(other_face.mean()),
                                  "paired": paired(face, other_face, 20281370 + idx)},
            "ratioMape": {"candidateMeanPercent": float(ratio.mean()), "competitorMeanPercent": float(other_ratio.mean()),
                          "paired": paired(ratio, other_ratio, 20281380 + idx)},
        }
    output = {"method": "surface-aware projected-vertex feature correction; same-subject comparison",
              "subjects": ids, "candidateMeanFaceRegionSurfaceMm": float(np.mean([mesh_scores[str(s)]["faceSurfaceMm"] for s in ids])),
              "comparisons": comparisons, "perSubject": mesh_scores,
              "protocol": "same scan-derived referenceRatio, same fixed surface sampling/alignment, paired subject bootstrap"}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
