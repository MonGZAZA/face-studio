"""Select projected-corrector spatial attenuation on subject-disjoint train identities.

The frozen vertex corrector was fit on subjects whose IDs are not divisible by
five. This script predicts the complementary early-stop subjects and selects a
Gaussian correction radius using their registered scan surfaces and ratios.
The 11 validation identities are not read for selection.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import experiment_normal_guided_local_alar_correction as alar
from train_realdenseface_generic_dinov2_camera_normal_predictor import FEATURES
from train_realdenseface_projected_vertex_feature_corrector import (
    OUT_DIR, SCALE_MM, VertexViewCorrector, load_records, mesh_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TARGETS_PATH = DATA / "realdenseface-shape-correction-targets.json"
FS_PATH = DATA / "realdenseface-face-studio-meshes.json"
TRAIN_REPORT = OUT_DIR / "normal-guided-mesh-train-finalproj-area.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=OUT_DIR / "projected-vertex-feature-corrector-best.pt")
    parser.add_argument("--sigmas-iod", type=float, nargs="+",
                        default=[.5, .75, 1., 1.25, 1.5, 1.75, 2., 2.5, 3., 1000.])
    parser.add_argument("--output", type=Path,
                        default=OUT_DIR / "projected-vertex-training-localization-selection.json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Projected vertex feature experiment requires CUDA")
    records, _, _, _ = load_records()
    indices = np.asarray([i for i, row in enumerate(records)
                          if row["split"] == "train" and row["subject"] % 5 == 0], dtype=np.int64)
    feature_map = np.load(FEATURES, mmap_mode="r")
    from train_realdenseface_projected_vertex_feature_corrector import ProjectedSubjects
    dataset = ProjectedSubjects(records, feature_map, indices)
    loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)
    model = VertexViewCorrector().to(device)
    checkpoint = args.checkpoint if args.checkpoint.is_absolute() else ROOT / args.checkpoint
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()
    raw = {}
    with torch.inference_mode():
        for batch in loader:
            feature, grid, visible, direction, position, base, target, subject_ids = batch
            delta = model(feature.to(device), grid.to(device), visible.to(device),
                          direction.to(device), position.to(device)).cpu().numpy() * SCALE_MM
            for j, subject in enumerate(subject_ids):
                raw[int(subject)] = {"candidate": base.numpy()[j] + delta[j],
                                     "baseline": base.numpy()[j],
                                     "target": target.numpy()[j],
                                     "referenceRatio": records[int(indices[len(raw)])]["reference_ratio"]}

    report = json.loads(TRAIN_REPORT.read_text(encoding="utf-8"))
    report_rows = {int(row["subject"]): row for row in report["rows"]}
    subjects = sorted(set(raw).intersection(report_rows))
    target_rows_all = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))["datasets"]["train"]["rows"]
    target_rows = {int(row["subject"]): row for row in target_rows_all if int(row["subject"]) in subjects}
    fs = json.loads(FS_PATH.read_text(encoding="utf-8"))
    faces = np.asarray(fs["triangles"], dtype=np.int64).reshape(-1, 3)
    key_faces = np.load(alar.ASSETS, allow_pickle=False)["key_region_faces"].astype(np.int64)
    rows = [report_rows[s] for s in subjects]
    surfaces = alar.load_surfaces(rows, target_rows, faces, key_faces)
    baseline_world = {s: np.asarray(report_rows[s]["faceStudioPositionsMm"], dtype=np.float64).reshape(468, 3)
                      for s in subjects}
    baseline_surface = alar.score_surfaces(rows, baseline_world, faces, surfaces)

    results = []
    for sigma in args.sigmas_iod:
        candidates_world, ratio_ape, nose_length, nasal_height, quality = {}, [], [], [], {
            "orientationFlips": 0, "areaRatioBelow0_1": 0,
        }
        for subject in subjects:
            base = raw[subject]["baseline"]
            pred = raw[subject]["candidate"]
            center = (base[129] + base[358] + base[133] + base[362]) / 4.
            eye = np.linalg.norm(base[133] - base[362])
            distance = np.linalg.norm(base - center[None, :], axis=1)
            weight = np.exp(-.5 * (distance / max(sigma * eye, 1e-6)) ** 2)
            local = base + weight[:, None] * (pred - base)
            target_row = target_rows[subject]
            rot, scale, trans = alar.similarity_transform(
                local[alar.ANCHORS], np.asarray(target_row["referencePointsWorld"], dtype=np.float64))
            candidates_world[subject] = scale * local @ rot + trans
            metrics = mesh_metrics(local, raw[subject]["target"], raw[subject]["referenceRatio"])
            ratio_ape.append(metrics["ratioApePercent"])
            nose_length.append(metrics["noseLengthMaeMm"])
            nasal_height.append(metrics["nasalHeightMaeMm"])
            q = alar.mesh_quality(base, local, faces)
            for key in quality:
                quality[key] += q[key]
        candidate_surface = alar.score_surfaces(rows, candidates_world, faces, surfaces)
        whole_delta = np.asarray([c["wholeSurface"]["mean_mm"] - b["wholeSurface"]["mean_mm"]
                                  for c, b in zip(candidate_surface, baseline_surface, strict=True)])
        face_delta = np.asarray([c["faceRegionSurface"]["mean_mm"] - b["faceRegionSurface"]["mean_mm"]
                                 for c, b in zip(candidate_surface, baseline_surface, strict=True)])
        def summarize(values, seed):
            draws = np.random.default_rng(seed).choice(values, (50_000, len(values)), replace=True).mean(1)
            return {"mean": float(values.mean()),
                    "ci95": [float(x) for x in np.quantile(draws, [.025, .975])],
                    "improved": int((values < 0).sum()), "worsened": int((values > 0).sum())}
        results.append({"sigmaIod": sigma,
                        "wholeSurfaceDeltaMm": summarize(whole_delta, 20281241),
                        "faceRegionDeltaMm": summarize(face_delta, 20281242),
                        "ratioMapePercent": float(np.mean(ratio_ape)),
                        "noseLengthMaeMm": float(np.mean(nose_length)),
                        "nasalHeightMaeMm": float(np.mean(nasal_height)),
                        "meshQuality": quality})
    output = {"status": "training early-stop subject localization selection; validation identities excluded",
              "fitSubjects": 186, "earlyStopSubjectsAvailable": len(indices),
              "earlyStopSubjectsScored": len(subjects),
              "bootstrapUnit": "subject", "unit": "sigma in inner-canthal distances",
              "results": results}
    out = args.output if args.output.is_absolute() else ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "fitSubjects": 186,
                      "earlyStopSubjectsScored": len(subjects), "results": results}, indent=2))


if __name__ == "__main__":
    main()
