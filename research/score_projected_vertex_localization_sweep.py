"""Explore spatially limiting a projected-vertex correction around the face.

This is a validation-set diagnostic on an already trained predictor. Results
are exploratory because the 11 validation identities have informed prior
method choices. A follow-up must select the localization scale on training
identities and evaluate on an untouched cohort.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import experiment_normal_guided_local_alar_correction as alar
from dense_ply_io import read_ply
from train_realdenseface_projected_vertex_feature_corrector import mesh_metrics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
BASE_REPORT = DATA / "skullptor-normal-estimator" / "generic-dinov2-normal-guided-mesh-validation.json"
TARGETS_PATH = DATA / "realdenseface-shape-correction-targets.json"
FS_PATH = DATA / "realdenseface-face-studio-meshes.json"
ASSETS = DATA / "dense-weights" / "realdenseface-flame-assets.npz"


def paired(candidate: np.ndarray, baseline: np.ndarray, seed: int) -> dict:
    delta = np.asarray(candidate) - np.asarray(baseline)
    draws = np.random.default_rng(seed).choice(delta, (50_000, len(delta)), replace=True).mean(axis=1)
    return {"mean": float(delta.mean()),
            "ci95": [float(v) for v in np.quantile(draws, [.025, .975])],
            "improved": int((delta < 0).sum()), "worsened": int((delta > 0).sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-mesh-dir", type=Path, required=True)
    parser.add_argument("--sigmas-iod", type=float, nargs="+", default=[.5, .75, 1., 1.5, 2., 3., 1000.])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base_report = json.loads(BASE_REPORT.read_text(encoding="utf-8"))
    base_rows = {int(r["subject"]): r for r in base_report["rows"]}
    targets = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))["datasets"]["validation"]["rows"]
    target_rows = {int(r["subject"]): r for r in targets}
    fs = json.loads(FS_PATH.read_text(encoding="utf-8"))
    raw_base = {int(r["subject"]): np.asarray(r["positionsCm"], dtype=np.float64).reshape(468, 3) * 10.
                for r in fs["rows"]}
    faces = np.asarray(fs["triangles"], dtype=np.int64).reshape(-1, 3)
    key_faces = np.load(ASSETS, allow_pickle=False)["key_region_faces"].astype(np.int64)
    val_rows = [base_rows[s] for s in sorted(base_rows)]
    target_map = {s: target_rows[s] for s in base_rows}
    surfaces = alar.load_surfaces(val_rows, target_map, faces, key_faces)
    baseline_world = {s: np.asarray(r["faceStudioPositionsMm"], dtype=np.float64).reshape(468, 3)
                      for s, r in base_rows.items()}
    candidates = {}
    for subject in sorted(base_rows):
        vertices, mesh_faces = read_ply(args.candidate_mesh_dir / f"validation-{subject:03d}.ply")
        if not np.array_equal(mesh_faces, faces):
            raise ValueError(f"Topology mismatch for subject {subject}")
        candidates[subject] = vertices.astype(np.float64) * 10.

    outputs = []
    for sigma_iod in args.sigmas_iod:
        candidate_world, metric_rows, quality = {}, [], {"orientationFlips": 0, "areaRatioBelow0_1": 0}
        for subject in sorted(base_rows):
            target = target_map[subject]
            base, pred = raw_base[subject], candidates[subject]
            center = (base[129] + base[358] + base[133] + base[362]) / 4.
            eye = np.linalg.norm(base[133] - base[362])
            dist = np.linalg.norm(base - center[None, :], axis=1)
            weight = np.exp(-.5 * (dist / max(sigma_iod * eye, 1e-6)) ** 2)
            local = base + weight[:, None] * (pred - base)
            rot, scale, trans = alar.similarity_transform(
                local[alar.ANCHORS], np.asarray(target["referencePointsWorld"], dtype=np.float64))
            candidate_world[subject] = scale * local @ rot + trans
            metric_rows.append({"subject": subject, **mesh_metrics(local, np.asarray(target["targetPositionsCm"], dtype=np.float64).reshape(468, 3) * 10.,
                                                                         float(target["referenceRatio"]))})
            q = alar.mesh_quality(base, local, faces)
            quality["orientationFlips"] += q["orientationFlips"]
            quality["areaRatioBelow0_1"] += q["areaRatioBelow0_1"]
        surface = alar.score_surfaces(val_rows, candidate_world, faces, surfaces)
        baseline_surface = alar.score_surfaces(val_rows, baseline_world, faces, surfaces)
        whole = paired(np.asarray([r["wholeSurface"]["mean_mm"] for r in surface]),
                       np.asarray([r["wholeSurface"]["mean_mm"] for r in baseline_surface]), 20281231)
        face = paired(np.asarray([r["faceRegionSurface"]["mean_mm"] for r in surface]),
                      np.asarray([r["faceRegionSurface"]["mean_mm"] for r in baseline_surface]), 20281232)
        outputs.append({"sigmaIod": sigma_iod,
                        "meanRatioApePercent": float(np.mean([r["ratioApePercent"] for r in metric_rows])),
                        "meanNoseLengthMaeMm": float(np.mean([r["noseLengthMaeMm"] for r in metric_rows])),
                        "meanNasalHeightMaeMm": float(np.mean([r["nasalHeightMaeMm"] for r in metric_rows])),
                        "wholeSurfaceDeltaMm": whole, "faceRegionDeltaMm": face,
                        "meshQuality": quality})
    output = {"status": "exploratory validation-set localization sweep",
              "unit": "sigma in multiples of baseline inner-canthal distance",
              "method": "Gaussian attenuation of learned per-vertex residual around the four nasal/inner-canthal anchors",
              "candidateMeshDir": str(args.candidate_mesh_dir), "rows": outputs}
    out_path = args.output if args.output.is_absolute() else ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
