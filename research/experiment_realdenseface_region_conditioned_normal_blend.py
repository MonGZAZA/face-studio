"""Train-select facial-region and remaining-surface correction strengths."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import experiment_normal_guided_local_alar_correction as alar
import experiment_realdenseface_spatial_normal_blend as spatial
from dense_ply_io import read_ply, write_ply

BASE = spatial.BASE
TRAIN_REPORT = spatial.TRAIN_REPORT
VAL_REPORT = spatial.VAL_REPORT
TARGETS_PATH = spatial.TARGETS_PATH
OUT = BASE / "generic-dinov2-region-conditioned-blend.json"
MESH_DIR = BASE / "generic-dinov2-region-conditioned-blend-meshes"
FACE_ALPHA = (0.50, 0.70, 0.85, 1.0)
OTHER_ALPHA = (0.0, 0.25, 0.50, 0.75, 0.85)


def load_records(report, targets, directory: Path, split: str):
    out = []
    for row in report:
        sid = int(row["subject"])
        filename = f"realdenseface-{split}-{sid:03d}.ply"
        corrected = spatial.read_vertices(directory / filename)
        out.append(spatial.make_record(row, targets[sid], corrected))
    return out


def build_candidates(records, vertex_mask, face_alpha, other_alpha):
    alpha = np.where(vertex_mask, face_alpha, other_alpha)
    return {r["subject"]: r["base"] + alpha[:, None] * r["delta"] for r in records}


def metrics(report, candidates, targets, surfaces):
    rows = alar.score_surfaces(report, candidates, spatial.FACES, surfaces)
    whole = np.asarray([r["wholeSurface"]["mean_mm"] for r in rows])
    region = np.asarray([r["faceRegionSurface"]["mean_mm"] for r in rows])
    ratio = np.asarray([abs(alar.ratio(candidates[int(r["subject"])]) /
                           targets[int(r["subject"])]["referenceRatio"] - 1) * 100 for r in report])
    return {"rows": rows, "whole": whole, "region": region, "ratio": ratio,
            "means": {"wholeSurfaceMm": float(whole.mean()), "faceRegionMm": float(region.mean()),
                      "ratioMapePercent": float(ratio.mean())}}


def make_training_face_mask(records, targets, surfaces):
    membership = []
    for rec in records:
        target, _ = spatial.source.target_in_world(targets[rec["subject"]])
        face_surface = surfaces[rec["subject"]][1]
        membership.append(cKDTree(face_surface).query(target, workers=-1)[0] <= 2.0)
    return np.mean(np.stack(membership), axis=0) >= 0.75


def score_cv(records, report, targets, surfaces, face_alpha, other_alpha, folds):
    candidates = {}
    for fold in range(5):
        fit = [r for r in records if folds[r["subject"]] != fold]
        held = [r for r in records if folds[r["subject"]] == fold]
        mask = make_training_face_mask(fit, targets, surfaces)
        candidates.update(build_candidates(held, mask, face_alpha, other_alpha))
    result = metrics(report, candidates, targets, surfaces)
    return candidates, result


def main() -> None:
    train_report = json.loads(TRAIN_REPORT.read_text(encoding="utf-8"))["rows"]
    val_report = json.loads(VAL_REPORT.read_text(encoding="utf-8"))["rows"]
    target_sets = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))["datasets"]
    train_targets = {int(r["subject"]): r for r in target_sets["train"]["rows"]}
    val_targets = {int(r["subject"]): r for r in target_sets["validation"]["rows"]}
    train_records = load_records(train_report, train_targets,
        BASE / "generic-dinov2-ratio-recalibrated-train-meshes", "train")
    val_records = load_records(val_report, val_targets,
        BASE / "generic-dinov2-ratio-recalibrated-meshes", "validation")
    train_surfaces = alar.load_surfaces(train_report, train_targets, spatial.FACES, spatial.REGION_FACES)
    val_surfaces = alar.load_surfaces(val_report, val_targets, spatial.FACES, spatial.REGION_FACES)
    mask = make_training_face_mask(train_records, train_targets, train_surfaces)
    train_fs = metrics(train_report, {r["subject"]: r["base"] for r in train_records},
                       train_targets, train_surfaces)["means"]
    folds = {r["subject"]: i % 5 for i, r in enumerate(train_records)}
    sweep = []
    best = None
    for fa in FACE_ALPHA:
        for oa in OTHER_ALPHA:
            candidates, result = score_cv(train_records, train_report, train_targets,
                                          train_surfaces, fa, oa, folds)
            quality = {k: 0 for k in ("degenerate", "orientationFlips", "areaRatioBelow0_1", "areaRatioAbove10")}
            for r in train_records:
                for k, v in alar.mesh_quality(r["base"], candidates[r["subject"]], spatial.FACES).items():
                    quality[k] += v
            score = float(np.mean([result["means"]["wholeSurfaceMm"] / train_fs["wholeSurfaceMm"],
                                   result["means"]["faceRegionMm"] / train_fs["faceRegionMm"],
                                   result["means"]["ratioMapePercent"] / train_fs["ratioMapePercent"]]))
            row = {"faceRegionAlpha": fa, "remainingAlpha": oa, **result["means"],
                   "balancedRelativeScore": score, "quality": quality, "qualitySafe": not any(quality.values())}
            sweep.append(row)
            if row["qualitySafe"] and (best is None or score < best["balancedRelativeScore"]): best = row
    val_candidates = build_candidates(val_records, mask, best["faceRegionAlpha"], best["remainingAlpha"])
    val = metrics(val_report, val_candidates, val_targets, val_surfaces)
    fs = metrics(val_report, {r["subject"]: r["base"] for r in val_records}, val_targets, val_surfaces)
    global85 = metrics(val_report, build_candidates(val_records, np.ones(468,dtype=bool), .85, .85),
                       val_targets, val_surfaces)
    quality = {k: 0 for k in ("degenerate", "orientationFlips", "areaRatioBelow0_1", "areaRatioAbove10")}
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    for r in val_records:
        mesh = val_candidates[r["subject"]]
        for k, v in alar.mesh_quality(r["base"], mesh, spatial.FACES).items(): quality[k] += v
        write_ply(MESH_DIR / f"validation-{r['subject']:03d}.ply",
                  type("Mesh", (), {"vertices": mesh, "triangles": spatial.FACES})())
    out = {"method": "two-region normal-refinement blend, with scan-supported face-region and remaining-mesh strengths",
           "trainingSubjects": len(train_records), "validationSubjects": len(val_records),
           "faceRegionVertexCount": int(mask.sum()),
           "selectionProtocol": "Five-fold subject-held-out training scan selection; equal relative whole-surface, face-region and ratio MAPE objective against FaceStudio; validation excluded.",
           "selected": best, "sweep": sweep,
           "validation": {"FaceStudio": fs["means"], "globalBlend085": global85["means"],
                          "regionConditioned": val["means"], "quality": quality,
                          "surfaceRows": val["rows"]}}
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selected": best,
                      "validation": out["validation"]}, indent=2))


if __name__ == "__main__":
    main()
