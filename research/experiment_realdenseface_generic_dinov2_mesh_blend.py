"""Train-select a balanced blend of FaceStudio and corrected generic-DINOv2 meshes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import experiment_normal_guided_local_alar_correction as alar
import experiment_normal_guided_image_crop_blend as exp
from dense_ply_io import read_ply, write_ply
from score_realdenseface_shape_correction_surface import similarity_transform


BASE = exp.BASE
TRAIN = BASE / "generic-dinov2-normal-guided-mesh-train-44.json"
VALIDATION = BASE / "generic-dinov2-normal-guided-mesh-validation.json"
CORRECTED_TRAIN = BASE / "generic-dinov2-ratio-recalibrated-train-meshes"
CORRECTED_VAL = BASE / "generic-dinov2-ratio-recalibrated-meshes"
TARGETS = json.loads(exp.TARGETS.read_text(encoding="utf-8"))["datasets"]
TRAIN_TARGETS = {int(row["subject"]): row for row in TARGETS["train"]["rows"]}
VAL_TARGETS = {int(row["subject"]): row for row in TARGETS["validation"]["rows"]}
FS = json.loads(exp.FS.read_text(encoding="utf-8"))
FACES = np.asarray(FS["triangles"], dtype=np.int64).reshape(-1, 3)
REGION_FACES = np.load(alar.ASSETS, allow_pickle=False)["key_region_faces"].astype(np.int64)
ALPHAS = np.linspace(0., 1., 21)
OUT = BASE / "generic-dinov2-face-studio-mesh-blend.json"
MESH_DIR = BASE / "generic-dinov2-face-studio-mesh-blend-meshes"


def rows(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["rows"]


def read_corrected(directory: Path, prefix: str, subject: int) -> np.ndarray:
    path = directory / f"realdenseface-{prefix}-{subject:03d}.ply"
    vertices, faces = read_ply(path)
    if not np.array_equal(faces, FACES):
        raise ValueError(f"Mesh topology mismatch: {path}")
    return vertices.astype(np.float64)


def bootstrap(candidate, baseline, seed: int) -> dict:
    delta = np.asarray(candidate, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    draws = np.random.default_rng(seed).choice(delta, (50_000, len(delta)), replace=True).mean(axis=1)
    return {"candidateMinusBaseline": float(delta.mean()),
            "ci95": [float(value) for value in np.quantile(draws, [.025, .975])],
            "candidateBetter": int((delta < 0).sum()), "candidateWorse": int((delta > 0).sum())}


def main() -> None:
    train_rows, val_rows = rows(TRAIN), rows(VALIDATION)
    train_ids = [int(row["subject"]) for row in train_rows]
    val_ids = [int(row["subject"]) for row in val_rows]
    train_base = {int(row["subject"]): np.asarray(row["faceStudioPositionsMm"], dtype=np.float64) for row in train_rows}
    val_base = {int(row["subject"]): np.asarray(row["faceStudioPositionsMm"], dtype=np.float64) for row in val_rows}
    train_correction = {sid: read_corrected(CORRECTED_TRAIN, "train", sid) for sid in train_ids}
    val_correction = {sid: read_corrected(CORRECTED_VAL, "validation", sid) for sid in val_ids}
    train_surfaces = alar.load_surfaces(train_rows, TRAIN_TARGETS, FACES, REGION_FACES)
    val_surfaces = alar.load_surfaces(val_rows, VAL_TARGETS, FACES, REGION_FACES)

    sweep = []
    for alpha in ALPHAS:
        candidate = {sid: (1. - alpha) * train_base[sid] + alpha * train_correction[sid] for sid in train_ids}
        surface_rows = alar.score_surfaces(train_rows, candidate, FACES, train_surfaces)
        whole = np.asarray([row["wholeSurface"]["mean_mm"] for row in surface_rows])
        region = np.asarray([row["faceRegionSurface"]["mean_mm"] for row in surface_rows])
        ratio_ape = np.asarray([abs(alar.ratio(candidate[sid]) / TRAIN_TARGETS[sid]["referenceRatio"] - 1) * 100
                                for sid in train_ids])
        quality = {key: 0 for key in ("degenerate", "orientationFlips", "areaRatioBelow0_1", "areaRatioAbove10")}
        for sid in train_ids:
            q = alar.mesh_quality(train_base[sid], candidate[sid], FACES)
            for key in quality:
                quality[key] += q[key]
        sweep.append({"genericCorrectionBlendWeight": float(alpha), "wholeSurfaceMeanMm": float(whole.mean()),
                      "faceRegionMeanMm": float(region.mean()), "ratioMapePercent": float(ratio_ape.mean()),
                      "quality": quality, "qualitySafe": not any(quality.values())})
    base = sweep[0]
    safe = [row for row in sweep if row["qualitySafe"]]
    for row in safe:
        row["balancedRelativeScore"] = float(np.mean([
            row["wholeSurfaceMeanMm"] / base["wholeSurfaceMeanMm"],
            row["faceRegionMeanMm"] / base["faceRegionMeanMm"],
            row["ratioMapePercent"] / max(base["ratioMapePercent"], 1e-9),
        ]))
    selected = min(safe, key=lambda row: (row["balancedRelativeScore"], row["genericCorrectionBlendWeight"]))
    alpha = selected["genericCorrectionBlendWeight"]
    candidate = {sid: (1. - alpha) * val_base[sid] + alpha * val_correction[sid] for sid in val_ids}
    surface_rows = alar.score_surfaces(val_rows, candidate, FACES, val_surfaces)
    whole = np.asarray([row["wholeSurface"]["mean_mm"] for row in surface_rows])
    region = np.asarray([row["faceRegionSurface"]["mean_mm"] for row in surface_rows])
    truth = np.asarray([VAL_TARGETS[sid]["referenceRatio"] for sid in val_ids])
    ratio = np.asarray([alar.ratio(candidate[sid]) for sid in val_ids])
    ratio_ape = np.abs(ratio / truth - 1) * 100
    # Rescore the FaceStudio baseline with the same deterministic surface
    # sampler used for the candidate. The stored report used a different seed
    # for its baseline mesh, which added avoidable Monte Carlo error to pairs.
    base_surface_rows = alar.score_surfaces(val_rows, val_base, FACES, val_surfaces)
    base_whole = np.asarray([row["wholeSurface"]["mean_mm"] for row in base_surface_rows])
    base_region = np.asarray([row["faceRegionSurface"]["mean_mm"] for row in base_surface_rows])
    base_ape = np.asarray([row["face_studio_nose_width_ratio_ape_percent"] for row in val_rows])
    uv_ape = np.asarray([abs(row["competitors"]["UVFaceFusion"]["noseWidthOverInnerCanthal"] /
                             VAL_TARGETS[int(row["subject"])]["referenceRatio"] - 1) * 100 for row in val_rows])
    quality = {key: 0 for key in ("degenerate", "orientationFlips", "areaRatioBelow0_1", "areaRatioAbove10")}
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    for sid in val_ids:
        q = alar.mesh_quality(val_base[sid], candidate[sid], FACES)
        for key in quality:
            quality[key] += q[key]
        write_ply(MESH_DIR / f"realdenseface-validation-{sid:03d}.ply",
                  type("Mesh", (), {"vertices": candidate[sid], "triangles": FACES})())
    result = {
        "method": "training-selected convex blend of the raw FaceStudio mesh and ratio-calibrated generic-DINOv2 normal refinement",
        "selection": {"trainingSubjects": len(train_ids),
                      "protocol": "Blend weight chosen on training scans using equal relative weights for whole-surface mean, face-region mean, and actual mesh-derived alar/IOD ratio MAPE, with a zero triangle-quality-violation gate.",
                      "selectedBlendWeight": alpha, "balancedRelativeScore": selected["balancedRelativeScore"],
                      "trainSweep": sweep},
        "validation": {"subjects": len(val_ids), "blendWeight": alpha,
            "wholeSurfaceMeanMm": float(whole.mean()), "faceStudioWholeSurfaceMeanMm": float(base_whole.mean()),
            "wholeSurfaceMinusFaceStudio": bootstrap(whole, base_whole, 20281341),
            "faceRegionMeanMm": float(region.mean()), "faceStudioFaceRegionMeanMm": float(base_region.mean()),
            "faceRegionMinusFaceStudio": bootstrap(region, base_region, 20281342),
            "ratioMapePercent": float(ratio_ape.mean()), "faceStudioRatioMapePercent": float(base_ape.mean()),
            "uvFaceFusionRatioMapePercent": float(uv_ape.mean()),
            "ratioMinusFaceStudioPp": bootstrap(ratio_ape, base_ape, 20281343),
            "ratioMinusUvFaceFusionPp": bootstrap(ratio_ape, uv_ape, 20281344),
            "quality": quality, "surfaceRows": surface_rows},
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selection": result["selection"],
                      "validation": {key: value for key, value in result["validation"].items()
                                     if key != "surfaceRows"}}, indent=2))


if __name__ == "__main__":
    main()
