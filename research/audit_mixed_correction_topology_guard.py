"""Apply a scan-free per-mesh topology guard and score mixed correction on RDFC validation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_realdenseface_shape_correction_surface import (  # noqa: E402
    ANCHOR_IDS, DATA, FLAME_ASSETS, REGISTRATIONS, SAMPLE_COUNT,
    ratio, sample_surface, similarity_transform, surface_metrics,
)
from score_3dmdlab_face_studio_surface import apply_ratio_to_mesh  # noqa: E402

PREDICTIONS = DATA / "realdenseface-shape-correction-mixed-predictions.json"
UV_RATIOS = DATA / "realdenseface-shape-correction-mixed-surface-score.json"
OUT = DATA / "realdenseface-shape-correction-mixed-topology-guard.json"
PRED_FACE_SOURCE = DATA / "realdenseface-prior-surface-predictions.json"


def select_topology_alpha(base: np.ndarray, candidate: np.ndarray, faces: np.ndarray) -> tuple[float, dict]:
    tri_base = base[faces]
    normal_base = np.cross(tri_base[:, 1] - tri_base[:, 0], tri_base[:, 2] - tri_base[:, 0])
    area_base = np.linalg.norm(normal_base, axis=1)
    selected = 0.0
    diagnostics = {"flips": None, "areaRatioMin": None, "areaRatioMax": None}
    # Search descending alpha using only input and candidate mesh geometry.
    for alpha in np.linspace(1.0, 0.0, 201):
        proposed = base + alpha * (candidate - base)
        tri = proposed[faces]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        signed = np.einsum("ij,ij->i", normal_base, normal)
        area_ratio = np.linalg.norm(normal, axis=1) / np.maximum(area_base, 1e-12)
        flips = int(np.sum(signed <= 0))
        if flips == 0 and np.all((area_ratio >= 0.1) & (area_ratio <= 10.0)):
            selected = float(alpha)
            diagnostics = {"flips": flips, "areaRatioMin": float(area_ratio.min()),
                           "areaRatioMax": float(area_ratio.max())}
            break
    return selected, diagnostics


def point_error(prediction: np.ndarray, target: np.ndarray, ids: np.ndarray | None = None) -> float:
    use = np.arange(468) if ids is None else ids
    return float(np.linalg.norm(prediction[use] - target[use], axis=1).mean() * 10.0)


def bootstrap(delta: np.ndarray, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    draws = rng.choice(delta, (50_000, len(delta)), replace=True).mean(axis=1)
    return {"meanDelta": float(delta.mean()), "ci95": [float(x) for x in np.quantile(draws, [.025, .975])],
            "subjectsImproved": int(np.sum(delta < 0)), "subjectsWorse": int(np.sum(delta > 0))}


def main() -> None:
    model = json.loads(PREDICTIONS.read_text(encoding="utf-8"))
    assets = np.load(FLAME_ASSETS, allow_pickle=False)
    scan_faces = assets["faces"].astype(np.int64)
    roi_faces = assets["key_region_faces"].astype(np.int64)
    pred_faces = np.asarray(json.loads(PRED_FACE_SOURCE.read_text(encoding="utf-8"))["triangles"], dtype=np.int64).reshape(-1, 3)
    uv_ratio_rows = json.loads(UV_RATIOS.read_text(encoding="utf-8"))["rows"]
    uv_ratio_by_subject = {int(r["subject"]): float(r["UVFaceFusion"]["ratio"]) for r in uv_ratio_rows}
    uv_score_by_subject = {int(r["subject"]): r["UVFaceFusion"] for r in uv_ratio_rows}
    rows = []
    for item in model["rows"]:
        base = np.asarray(item["positionsCm"], dtype=np.float64).reshape(468, 3)
        candidate = np.asarray(item["correctedPositionsCm"], dtype=np.float64).reshape(468, 3)
        registration = np.load(REGISTRATIONS / f"{item['sourceSubject']}.npz", allow_pickle=False)
        frame = np.flatnonzero(registration["frame_ids"].astype(str) == str(item["sourceFrame"]))
        if len(frame) != 1:
            raise ValueError(f"Missing/non-unique target frame for subject {item['subject']}")
        target_vertices = registration["vertices_world"][int(frame[0])].astype(np.float64)
        target_anchors = np.asarray(item["referencePointsWorld"], dtype=np.float64)
        alpha, quality = select_topology_alpha(base, candidate, pred_faces)
        guarded = base + alpha * (candidate - base)
        ratio_proposal = apply_ratio_to_mesh(guarded, uv_ratio_by_subject[int(item["subject"])])
        ratio_alpha, ratio_quality = select_topology_alpha(base, ratio_proposal, pred_faces)
        ratio_hybrid = base + ratio_alpha * (ratio_proposal - base)
        targets = {
            "raw": base,
            "correction": candidate,
            "topologyGuard": guarded,
            "ratioHybrid": ratio_hybrid,
        }
        target_surface = sample_surface(target_vertices, scan_faces, 20261250 + int(item["subject"]))
        target_roi = sample_surface(target_vertices, roi_faces, 20261251 + int(item["subject"]))
        scores = {}
        for name, mesh in targets.items():
            mesh_mm = mesh * 10.0
            rotation, scale, translation = similarity_transform(mesh_mm[ANCHOR_IDS], target_anchors)
            aligned = scale * mesh_mm @ rotation + translation
            pred_surface = sample_surface(aligned, pred_faces, 20261260 + int(item["subject"]))
            pred_roi = sample_surface(aligned, pred_faces, 20261260 + int(item["subject"]))
            scores[name] = {
                "surface": surface_metrics(pred_surface, target_surface),
                "faceRegionSurface": surface_metrics(pred_roi, target_roi),
                "ratio": ratio(mesh_mm / 10.0),
            }
        target_shape = np.asarray(item["targetPositionsCm"], dtype=np.float64).reshape(468, 3)
        rows.append({"subject": item["subject"], "alpha": alpha, "topology": quality,
                     "uvFaceFusionRatioTarget": uv_ratio_by_subject[int(item["subject"])],
                     "UVFaceFusion": uv_score_by_subject[int(item["subject"])],
                     "ratioHybridAlpha": ratio_alpha, "ratioHybridTopology": ratio_quality,
                     "baselineWholePointMaeMm": point_error(base, target_shape),
                     "correctedWholePointMaeMm": point_error(candidate, target_shape),
                     "guardedWholePointMaeMm": point_error(guarded, target_shape),
                     "ratioHybridWholePointMaeMm": point_error(ratio_hybrid, target_shape),
                     "baselineNose12MaeMm": point_error(base, target_shape, np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327])),
                     "correctedNose12MaeMm": point_error(candidate, target_shape, np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327])),
                     "guardedNose12MaeMm": point_error(guarded, target_shape, np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327])),
                     "ratioHybridNose12MaeMm": point_error(ratio_hybrid, target_shape, np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327])),
                     **scores})

    metric_keys = ("surface", "faceRegionSurface")
    methods = ("raw", "correction", "topologyGuard", "ratioHybrid")
    summary = {method: (
        {key: float(np.mean([r[method][key]["mean_mm"] for r in rows])) for key in metric_keys}
        | {"ratioMapePercent": float(np.mean([
            abs(r[method]["ratio"] / model["rows"][i]["referenceRatio"] - 1) * 100
            for i, r in enumerate(rows)]))}
    ) for method in methods}
    paired = {}
    for candidate_name in ("correction", "topologyGuard", "ratioHybrid"):
        paired[candidate_name] = {}
        for baseline_name in ("raw",):
            paired[candidate_name][baseline_name] = {
                "surface": bootstrap(np.asarray([r[candidate_name]["surface"]["mean_mm"] - r[baseline_name]["surface"]["mean_mm"] for r in rows]), 20261291),
                "faceRegionSurface": bootstrap(np.asarray([r[candidate_name]["faceRegionSurface"]["mean_mm"] - r[baseline_name]["faceRegionSurface"]["mean_mm"] for r in rows]), 20261292),
                "ratioMapePp": bootstrap(np.asarray([
                    abs(r[candidate_name]["ratio"] / model["rows"][i]["referenceRatio"] - 1) * 100 -
                    abs(r[baseline_name]["ratio"] / model["rows"][i]["referenceRatio"] - 1) * 100
                    for i, r in enumerate(rows)]), 20261293),
            }
    paired["ratioHybridVsUVFaceFusion"] = {
        "surface": bootstrap(np.asarray([r["ratioHybrid"]["surface"]["mean_mm"] - r["UVFaceFusion"]["surface"]["mean_mm"] for r in rows]), 20261320),
        "ratioMapePp": bootstrap(np.asarray([
            abs(r["ratioHybrid"]["ratio"] / model["rows"][i]["referenceRatio"] - 1) * 100 -
            abs(r["UVFaceFusion"]["ratio"] / model["rows"][i]["referenceRatio"] - 1) * 100
            for i, r in enumerate(rows)]), 20261322),
    }
    for metric in ("WholePointMaeMm", "Nose12MaeMm"):
        paired.setdefault("pointError", {})[metric] = bootstrap(np.asarray([
            r[f"guarded{metric}"] - r[f"baseline{metric}"] for r in rows]), 20261300 + len(metric))
        paired["pointError"][f"ratioHybrid{metric}"] = bootstrap(np.asarray([
            r[f"ratioHybrid{metric}"] - r[f"baseline{metric}"] for r in rows]), 20261330 + len(metric))
    paired["ratioHybridVsTopologyGuard"] = {
        "surface": bootstrap(np.asarray([r["ratioHybrid"]["surface"]["mean_mm"] - r["topologyGuard"]["surface"]["mean_mm"] for r in rows]), 20261310),
        "faceRegionSurface": bootstrap(np.asarray([r["ratioHybrid"]["faceRegionSurface"]["mean_mm"] - r["topologyGuard"]["faceRegionSurface"]["mean_mm"] for r in rows]), 20261311),
        "ratioMapePp": bootstrap(np.asarray([
            abs(r["ratioHybrid"]["ratio"] / model["rows"][i]["referenceRatio"] - 1) * 100 -
            abs(r["topologyGuard"]["ratio"] / model["rows"][i]["referenceRatio"] - 1) * 100
            for i, r in enumerate(rows)]), 20261312),
    }
    result = {
        "dataset": model["dataset"], "subjects": len(rows),
        "guard": "per subject select the largest alpha on a fixed 201-point [0,1] blend grid for which every triangle retains orientation and area ratio stays in [0.1,10]; selection reads no scan data or accuracy targets",
        "ratioHybrid": "apply the same-input UVFaceFusion ratio to the topology-guarded mixed mesh with a local Gaussian alar warp, then reapply the input-only topology guard; the ratio target is not scan truth",
        "summary": summary,
        "pairedVsRaw": paired,
        "meanAlpha": float(np.mean([r["alpha"] for r in rows])),
        "alphaRange": [float(min(r["alpha"] for r in rows)), float(max(r["alpha"] for r in rows))],
        "meshQualityAfterGuard": {"subjectsWithAnyFlip": int(sum(r["topology"]["flips"] != 0 for r in rows)),
                                  "minimumTriangleAreaRatio": float(min(r["topology"]["areaRatioMin"] for r in rows)),
                                  "maximumTriangleAreaRatio": float(max(r["topology"]["areaRatioMax"] for r in rows))},
        "meshQualityAfterRatioHybridGuard": {"subjectsWithAnyFlip": int(sum(r["ratioHybridTopology"]["flips"] != 0 for r in rows)),
                                             "minimumTriangleAreaRatio": float(min(r["ratioHybridTopology"]["areaRatioMin"] for r in rows)),
                                             "maximumTriangleAreaRatio": float(max(r["ratioHybridTopology"]["areaRatioMax"] for r in rows))},
        "rows": rows,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
