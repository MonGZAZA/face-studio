"""Train-only spatial shrinkage for generic-DINO normal-guided mesh corrections."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import experiment_normal_guided_local_alar_correction as alar
import experiment_realdenseface_pose_support_normal_residual as source
from dense_ply_io import read_ply, write_ply

BASE = source.BASE
TRAIN_REPORT = source.TRAIN_REPORT
VAL_REPORT = source.VAL_REPORT
TARGETS_PATH = source.TARGETS_PATH
FS = json.loads(source.FS.read_text(encoding="utf-8"))
FACES = np.asarray(FS["triangles"], dtype=np.int64).reshape(-1, 3)
REGION_FACES = np.load(alar.ASSETS, allow_pickle=False)["key_region_faces"].astype(np.int64)
OUT = BASE / "generic-dinov2-spatial-normal-blend.json"
MESH_DIR = BASE / "generic-dinov2-spatial-normal-blend-meshes"
SHRINK_GRID = (0., 1., 5., 20., 100.)
SMOOTH_GRID = (0, 1, 3, 8)


def read_vertices(path: Path) -> np.ndarray:
    vertices, faces = read_ply(path)
    if not np.array_equal(faces, FACES):
        raise ValueError(f"Mesh topology mismatch: {path}")
    return vertices.astype(np.float64)


def estimate_alpha(records: list[dict], prior_strength: float) -> np.ndarray:
    labels = np.stack([r["label"] for r in records])
    weights = np.stack([r["weights"] for r in records])
    prior = float(np.sum(labels * weights) / np.maximum(weights.sum(), 1e-9))
    alpha = (np.sum(labels * weights, axis=0) + prior_strength * prior) / (
        np.sum(weights, axis=0) + prior_strength)
    return np.clip(alpha, 0, 1)


def smooth(alpha: np.ndarray, adjacency, degree: np.ndarray, passes: int) -> np.ndarray:
    out = alpha.copy()
    for _ in range(passes):
        out = .5 * out + .5 * adjacency @ out / np.maximum(degree, 1)
    return np.clip(out, 0, 1)


def evaluate(records: list[dict], report: list[dict], targets: dict,
             surfaces, alpha: np.ndarray) -> dict:
    candidate = {r["subject"]: r["base"] + alpha[:, None] * r["delta"] for r in records}
    rows = alar.score_surfaces(report, candidate, FACES, surfaces)
    whole = np.asarray([r["wholeSurface"]["mean_mm"] for r in rows])
    region = np.asarray([r["faceRegionSurface"]["mean_mm"] for r in rows])
    ratio = np.asarray([abs(alar.ratio(candidate[int(r["subject"])]) /
                           targets[int(r["subject"])]["referenceRatio"] - 1) * 100 for r in report])
    return {"candidate": candidate, "rows": rows, "whole": whole, "region": region,
            "ratio": ratio, "means": {"wholeSurfaceMm": float(whole.mean()),
            "faceRegionMm": float(region.mean()), "ratioMapePercent": float(ratio.mean())}}


def make_record(row: dict, target_row: dict, corrected: np.ndarray) -> dict:
    base = np.asarray(row["faceStudioPositionsMm"], dtype=np.float64).reshape(468, 3)
    target, _ = source.target_in_world(target_row)
    canonical = np.asarray(target_row["positionsCm"], dtype=np.float64).reshape(468, 3) * 10.
    iod = max(float(np.linalg.norm(canonical[133] - canonical[362])), 1e-6)
    delta = corrected - base
    residual = target - base
    mag2 = np.sum(delta * delta, axis=1)
    label = np.clip(np.sum(residual * delta, axis=1) / np.maximum(mag2, 1e-8), 0, 1)
    weights = np.clip(np.sqrt(mag2) / iod, .02, .5)
    return {"subject": int(row["subject"]), "base": base, "delta": delta,
            "label": label, "weights": weights, "iodMm": iod}


def main() -> None:
    train_report = json.loads(TRAIN_REPORT.read_text(encoding="utf-8"))["rows"]
    val_report = json.loads(VAL_REPORT.read_text(encoding="utf-8"))["rows"]
    target_sets = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))["datasets"]
    train_targets = {int(r["subject"]): r for r in target_sets["train"]["rows"]}
    val_targets = {int(r["subject"]): r for r in target_sets["validation"]["rows"]}
    records = []
    for row in train_report:
        sid = int(row["subject"])
        corrected = read_vertices(source.BASE / "generic-dinov2-ratio-recalibrated-train-meshes" /
                                  f"realdenseface-train-{sid:03d}.ply")
        records.append(make_record(row, train_targets[sid], corrected))
    val_records = []
    for row in val_report:
        sid = int(row["subject"])
        corrected = read_vertices(source.BASE / "generic-dinov2-ratio-recalibrated-meshes" /
                                  f"realdenseface-validation-{sid:03d}.ply")
        val_records.append(make_record(row, val_targets[sid], corrected))

    edge = np.unique(np.sort(np.concatenate((FACES[:, [0, 1]], FACES[:, [1, 2]], FACES[:, [2, 0]])), axis=0), axis=0)
    from scipy import sparse
    i, j = edge[:, 0], edge[:, 1]
    adjacency = sparse.coo_matrix((np.ones(2 * len(edge)), (np.r_[i, j], np.r_[j, i])),
                                  shape=(468, 468)).tocsr()
    degree = np.asarray(adjacency.sum(1)).ravel()
    train_surfaces = alar.load_surfaces(train_report, train_targets, FACES, REGION_FACES)
    val_surfaces = alar.load_surfaces(val_report, val_targets, FACES, REGION_FACES)
    folds = {r["subject"]: i % 5 for i, r in enumerate(records)}
    sweep = []
    for shrink in SHRINK_GRID:
        for passes in SMOOTH_GRID:
            oof = {}
            for fold in range(5):
                fit = [r for r in records if folds[r["subject"]] != fold]
                held = [r for r in records if folds[r["subject"]] == fold]
                alpha = smooth(estimate_alpha(fit, shrink), adjacency, degree, passes)
                oof.update({r["subject"]: r["base"] + alpha[:, None] * r["delta"] for r in held})
            rows = alar.score_surfaces(train_report, oof, FACES, train_surfaces)
            whole = float(np.mean([r["wholeSurface"]["mean_mm"] for r in rows]))
            region = float(np.mean([r["faceRegionSurface"]["mean_mm"] for r in rows]))
            ratio = float(np.mean([abs(alar.ratio(oof[int(r["subject"])]) /
                                       train_targets[int(r["subject"])]["referenceRatio"] - 1) * 100
                                   for r in train_report]))
            quality = {k: 0 for k in ("degenerate", "orientationFlips", "areaRatioBelow0_1", "areaRatioAbove10")}
            for r in records:
                for k, v in alar.mesh_quality(r["base"], oof[r["subject"]], FACES).items():
                    quality[k] += v
            sweep.append({"priorShrinkage": shrink, "smoothingPasses": passes,
                          "wholeSurfaceMm": whole, "faceRegionMm": region,
                          "ratioMapePercent": ratio, "quality": quality,
                          "qualitySafe": not any(quality.values()), "oof": oof})

    fs_train = {r["subject"]: r["base"] for r in records}
    fs_rows = alar.score_surfaces(train_report, fs_train, FACES, train_surfaces)
    fs_metrics = {"wholeSurfaceMm": float(np.mean([r["wholeSurface"]["mean_mm"] for r in fs_rows])),
                  "faceRegionMm": float(np.mean([r["faceRegionSurface"]["mean_mm"] for r in fs_rows])),
                  "ratioMapePercent": float(np.mean([abs(alar.ratio(fs_train[int(r["subject"])]) /
                    train_targets[int(r["subject"])]["referenceRatio"] - 1) * 100 for r in train_report]))}
    for result in sweep:
        result["balancedRelativeScore"] = float(np.mean([result["wholeSurfaceMm"] / fs_metrics["wholeSurfaceMm"],
            result["faceRegionMm"] / fs_metrics["faceRegionMm"], result["ratioMapePercent"] / fs_metrics["ratioMapePercent"]]))
    selected = min((r for r in sweep if r["qualitySafe"]), key=lambda r: r["balancedRelativeScore"])
    alpha = smooth(estimate_alpha(records, selected["priorShrinkage"]), adjacency, degree, selected["smoothingPasses"])
    val = evaluate(val_records, val_report, val_targets, val_surfaces, alpha)
    val_fs = evaluate(val_records, val_report, val_targets, val_surfaces, np.zeros(468))
    val_global = evaluate(val_records, val_report, val_targets, val_surfaces, np.full(468, .85))
    quality = {k: 0 for k in ("degenerate", "orientationFlips", "areaRatioBelow0_1", "areaRatioAbove10")}
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    for rec in val_records:
        mesh = val["candidate"][rec["subject"]]
        for k, v in alar.mesh_quality(rec["base"], mesh, FACES).items(): quality[k] += v
        write_ply(MESH_DIR / f"validation-{rec['subject']:03d}.ply",
                  type("Mesh", (), {"vertices": mesh, "triangles": FACES})())
    out = {"method": "fold-selected shared per-vertex blend map with scan-label shrinkage and mesh smoothing",
           "trainingSubjects": len(records), "validationSubjects": len(val_records),
           "selection": {"protocol": "Five-fold subject-held-out scan scoring; choose shrinkage and Laplacian smoothing on training folds only, balancing whole surface, face region and ratio MAPE against FaceStudio.",
                         "baselineTrain": fs_metrics,
                         "selected": {k: v for k, v in selected.items() if k != "oof"},
                         "sweep": [{k: v for k, v in r.items() if k != "oof"} for r in sweep]},
           "validation": {"FaceStudio": val_fs["means"],
                          "frozenGlobal0.85": val_global["means"], "spatialMap": val["means"],
                          "quality": quality,
                          "surfaceRows": val["rows"]},
           "alphaMap": alpha.tolist()}
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selected": out["selection"]["selected"],
                      "validation": out["validation"]}, indent=2))


if __name__ == "__main__":
    main()
