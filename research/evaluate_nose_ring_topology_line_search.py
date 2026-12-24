"""Evaluate per-mesh displacement scaling to remove triangle flips."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dense_ply_io import read_ply
from experiment_normal_guided_local_alar_correction import load_surfaces, mesh_quality, score_surfaces
from score_realdenseface_shape_correction_surface import similarity_transform

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT_DIR = DATA / "skullptor-normal-estimator"
MODEL_REPORT = OUT_DIR / "surface-aware-projected-corrector-area-guard3-top1-nose-ring1.json"
MODEL_MESH = OUT_DIR / "surface-aware-projected-corrector-area-guard3-top1-nose-ring1-meshes"
BASE_REPORT = OUT_DIR / "generic-dinov2-normal-guided-mesh-validation.json"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
ASSETS = DATA / "dense-weights/realdenseface-flame-assets.npz"
OUT = OUT_DIR / "nose-ring1-topology-line-search.json"


def main() -> None:
    model = json.loads(MODEL_REPORT.read_text(encoding="utf-8"))
    baseline = json.loads(BASE_REPORT.read_text(encoding="utf-8"))
    fs_meshes = json.loads((DATA / "realdenseface-face-studio-meshes.json").read_text(encoding="utf-8"))
    baseline_rows = {int(r["subject"]): r for r in baseline["rows"]}
    fs_rows = {int(r["subject"]): r for r in fs_meshes["rows"]}
    target_rows = {int(r["subject"]): r for r in json.loads(TARGETS.read_text(encoding="utf-8"))["datasets"]["validation"]["rows"]}
    subjects = sorted(int(s) for s in model["validationMetrics"]["perSubject"])
    region_faces = np.load(ASSETS, allow_pickle=False)["key_region_faces"].astype(np.int64)
    faces = np.asarray(json.loads((DATA / "realdenseface-face-studio-meshes.json").read_text(encoding="utf-8"))["triangles"], dtype=np.int64).reshape(-1, 3)
    rows = [baseline_rows[s] for s in subjects]
    surfaces = load_surfaces(rows, target_rows, faces, region_faces)
    base_meshes, original_meshes, guarded_meshes = {}, {}, {}
    scales = {}
    for subject in subjects:
        base = np.asarray(fs_rows[subject]["positionsCm"], dtype=np.float64).reshape(468, 3)
        candidate, _ = read_ply(MODEL_MESH / f"validation-{subject:03d}.ply")
        delta = candidate.astype(np.float64) - base
        low, high = 0.0, 1.0
        for _ in range(32):
            alpha = (low + high) / 2
            quality = mesh_quality(base, base + alpha * delta, faces)
            if quality["orientationFlips"] == 0 and quality["degenerate"] == 0:
                low = alpha
            else:
                high = alpha
        guarded = base + low * delta
        refs = np.asarray(target_rows[subject]["referencePointsWorld"], dtype=np.float64)
        rot, scale, trans = similarity_transform(guarded[[129, 358, 133, 362]] * 10., refs)
        guarded_world = scale * guarded * 10. @ rot + trans
        rot0, scale0, trans0 = similarity_transform(candidate[[129, 358, 133, 362]] * 10., refs)
        original_world = scale0 * candidate * 10. @ rot0 + trans0
        baseline_world = np.asarray(rows[subjects.index(subject)]["faceStudioPositionsMm"], dtype=np.float64).reshape(468, 3)
        base_meshes[subject] = baseline_world
        original_meshes[subject] = original_world
        guarded_meshes[subject] = guarded_world
        scales[subject] = {"alpha": float(low), "quality": mesh_quality(base, guarded, faces)}
    score_base = {int(r["subject"]): r for r in score_surfaces(rows, base_meshes, faces, surfaces)}
    score_original = {int(r["subject"]): r for r in score_surfaces(rows, original_meshes, faces, surfaces)}
    score_guarded = {int(r["subject"]): r for r in score_surfaces(rows, guarded_meshes, faces, surfaces)}
    result = {"dataset": "RealDenseFace-Ava256 reused 11-subject registered-scan validation", "subjects": len(subjects),
              "method": "per-subject largest scalar displacement from Face Studio baseline with zero orientation flips and zero degenerate triangles; 32-step binary search",
              "perSubject": {}, "means": {}}
    for subject in subjects:
        result["perSubject"][str(subject)] = {"alpha": scales[subject]["alpha"], "meshQuality": scales[subject]["quality"],
            "baselineWholeMm": score_base[subject]["wholeSurface"]["mean_mm"],
            "originalWholeMm": score_original[subject]["wholeSurface"]["mean_mm"],
            "guardedWholeMm": score_guarded[subject]["wholeSurface"]["mean_mm"],
            "baselineFaceMm": score_base[subject]["faceRegionSurface"]["mean_mm"],
            "originalFaceMm": score_original[subject]["faceRegionSurface"]["mean_mm"],
            "guardedFaceMm": score_guarded[subject]["faceRegionSurface"]["mean_mm"]}
    for key in ("baselineWholeMm", "originalWholeMm", "guardedWholeMm", "baselineFaceMm", "originalFaceMm", "guardedFaceMm", "alpha"):
        vals = [r[key] for r in result["perSubject"].values()]
        result["means"][key] = float(np.mean(vals))
    result["limitations"] = ["The safeguard only scales the learned correction globally per mesh; it cannot relocate a local correction.",
                             "Validation cohort is reused for development and is not an untouched final test."]
    result["baselineSource"] = "realdenseface-face-studio-meshes.json rows.positionsCm, matching ProjectedSubjects.validation_base used during training"
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "means": result["means"], "alphas": scales}, indent=2))


if __name__ == "__main__":
    main()
