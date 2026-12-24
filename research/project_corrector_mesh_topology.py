"""Apply scan-independent local residual contraction to a predicted mesh.

The operation finds triangles whose signed area ratio to the input mesh falls
outside [0.1, 10], then halves only the residuals of their incident vertices.
It uses no scan data and falls back to the input mesh if 100 passes do not
produce valid topology. Used here as a diagnostic postprocess for the surface-
aware corrector, not as a learned model or a production change.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from dense_ply_io import read_ply, write_ply
import experiment_normal_guided_local_alar_correction as alar
from score_realdenseface_shape_correction_surface import similarity_transform
from train_realdenseface_topology_regularized_corrector import BASE_REPORT, FS_PATH, TARGETS_PATH, OUT_DIR

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = OUT_DIR
ANCHORS = np.asarray([129, 358, 133, 362], dtype=np.int64)


def contract(base: np.ndarray, candidate: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, dict]:
    base_tri = base[faces]
    base_cross = np.cross(base_tri[:, 1] - base_tri[:, 0], base_tri[:, 2] - base_tri[:, 0])
    base_area2 = np.linalg.norm(base_cross, axis=1).clip(1e-12)
    base_normal = base_cross / base_area2[:, None]
    delta = candidate - base
    history = []
    for pass_id in range(101):
        tri = (base + delta)[faces]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        ratio = np.einsum("ij,ij->i", cross, base_normal) / base_area2
        area_ratio = np.linalg.norm(cross, axis=1) / base_area2
        bad = (ratio < 0.1) | (ratio > 10.) | (area_ratio < 0.1) | (area_ratio > 10.)
        if not bad.any():
            return base + delta, {"passes": pass_id, "badTrianglesBefore": history[0] if history else 0,
                                  "badTrianglesAfter": 0, "fallback": False}
        history.append(int(bad.sum()))
        if pass_id == 100:
            return base.copy(), {"passes": pass_id, "badTrianglesBefore": history[0],
                                 "badTrianglesAfter": int(bad.sum()), "fallback": True}
        ids = np.unique(faces[bad].reshape(-1))
        delta[ids] *= 0.5
    raise AssertionError("unreachable")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path,
                   default=OUT / "surface-aware-projected-corrector-two-view-meshes")
    p.add_argument("--output", type=Path,
                   default=OUT / "surface-aware-projected-corrector-two-view-projected")
    p.add_argument("--report", type=Path,
                   default=OUT / "surface-aware-projected-corrector-two-view-topology-projected.json")
    p.add_argument("--candidate-report", type=Path,
                   default=OUT / "surface-aware-projected-corrector-two-view.json")
    p.add_argument("--external-transfer", type=Path, default=None,
                   help="Optionally project the refined meshes in a frozen 3dMDLab transfer JSON too")
    p.add_argument("--external-output", type=Path,
                   default=OUT / "3dmdlab-surface-aware-two-view-topology-projected.json")
    a = p.parse_args()
    src = a.source if a.source.is_absolute() else ROOT / a.source
    dst = a.output if a.output.is_absolute() else ROOT / a.output
    report_path = a.report if a.report.is_absolute() else ROOT / a.report
    candidate_report_path = a.candidate_report if a.candidate_report.is_absolute() else ROOT / a.candidate_report
    report = json.loads(candidate_report_path.read_text())
    base_report = json.loads(BASE_REPORT.read_text())
    targets = json.loads(TARGETS_PATH.read_text())["datasets"]["validation"]["rows"]
    target_map = {int(r["subject"]): r for r in targets}
    base_map = {int(r["subject"]): r for r in base_report["rows"]}
    fs_topology = json.loads(FS_PATH.read_text())
    faces = np.asarray(fs_topology["triangles"], dtype=np.int64).reshape(-1, 3)
    fs_meshes = {int(r["subject"]): np.asarray(r["positionsCm"], dtype=np.float64).reshape(468, 3) * 10.
                 for r in fs_topology["rows"]}
    region_faces = np.load(DATA / "dense-weights" / "realdenseface-flame-assets.npz", allow_pickle=False)["key_region_faces"].astype(np.int64)
    subject_keys = report.get("validationMetrics", {}).get("perSubject", report.get("meshQuality", {}))
    rows = [base_map[int(s)] for s in sorted(int(x) for x in subject_keys)]
    surfaces = alar.load_surfaces(rows, target_map, faces, region_faces)
    whole_candidates, baseline_world, quality = {}, {}, {}
    dst.mkdir(parents=True, exist_ok=True)
    for row in rows:
        sid = int(row["subject"])
        base = fs_meshes[sid]
        pred, ply_faces = read_ply(src / f"validation-{sid:03d}.ply")
        if not np.array_equal(ply_faces, faces):
            raise ValueError(f"Topology mismatch for {sid}")
        candidate = pred.astype(np.float64) * 10.
        projected, diag = contract(base, candidate, faces)
        quality[str(sid)] = {**diag, **alar.mesh_quality(base, projected, faces)}
        anchors = np.asarray(target_map[sid]["referencePointsWorld"], dtype=np.float64)
        rot, scale, trans = similarity_transform(projected[ANCHORS], anchors)
        whole_candidates[sid] = scale * projected @ rot + trans
        rot0, scale0, trans0 = similarity_transform(base[ANCHORS], anchors)
        baseline_world[sid] = scale0 * base @ rot0 + trans0
        write_ply(dst / f"validation-{sid:03d}.ply", SimpleNamespace(vertices=projected / 10., triangles=faces))
    whole_rows = alar.score_surfaces(rows, whole_candidates, faces, surfaces)
    baseline_rows = alar.score_surfaces(rows, baseline_world, faces, surfaces)
    result = {"method": "surface-aware two-view correction plus scan-independent local topology contraction",
              "sourceReport": str(candidate_report_path),
              "qualityBySubject": quality,
              "wholeSurface": {"candidateMeanMm": float(np.mean([r["wholeSurface"]["mean_mm"] for r in whole_rows])),
                               "baselineMeanMm": float(np.mean([r["wholeSurface"]["mean_mm"] for r in baseline_rows])),
                               "pairedVsBaseline": alar.paired_ci(np.asarray([r["wholeSurface"]["mean_mm"] for r in whole_rows]),
                                                                 np.asarray([r["wholeSurface"]["mean_mm"] for r in baseline_rows]), 202612241)},
              "faceRegion": {"candidateMeanMm": float(np.mean([r["faceRegionSurface"]["mean_mm"] for r in whole_rows])),
                             "baselineMeanMm": float(np.mean([r["faceRegionSurface"]["mean_mm"] for r in baseline_rows])),
                             "perSubject": {str(r["subject"]): r["faceRegionSurface"]["mean_mm"] for r in whole_rows}},
              "limitations": ["The 11-person validation cohort has been repeatedly reused.",
                              "The local contraction is a deterministic diagnostic postprocess; no production inference code changed."]}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(report_path), "wholeSurface": result["wholeSurface"],
                      "faceRegionMeanMm": result["faceRegion"]["candidateMeanMm"],
                      "totalFlips": sum(x["orientationFlips"] for x in quality.values()),
                      "fallbacks": sum(bool(x["fallback"]) for x in quality.values())}, indent=2))
    if a.external_transfer is not None:
        transfer_path = a.external_transfer if a.external_transfer.is_absolute() else ROOT / a.external_transfer
        external_output = a.external_output if a.external_output.is_absolute() else ROOT / a.external_output
        transfer = json.loads(transfer_path.read_text(encoding="utf-8"))
        external_quality = {}
        for sid, mesh in transfer["predictedMeshes"].items():
            base = np.asarray(mesh["baselineCm"], dtype=np.float64) * 10.
            candidate = np.asarray(mesh["refinedCm"], dtype=np.float64) * 10.
            ext_faces = np.asarray(mesh["faces"], dtype=np.int64)
            fixed, diag = contract(base, candidate, ext_faces)
            mesh["refinedCm"] = (fixed / 10.).tolist()
            mesh["topologyProjection"] = {**diag, **alar.mesh_quality(base, fixed, ext_faces)}
            external_quality[sid] = mesh["topologyProjection"]
        transfer["method"] += "; scan-independent local topology contraction postprocess"
        transfer["topologyProjectionBySubject"] = external_quality
        external_output.parent.mkdir(parents=True, exist_ok=True)
        external_output.write_text(json.dumps(transfer, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"externalOutput": str(external_output),
                          "externalFlips": sum(v["orientationFlips"] for v in external_quality.values()),
                          "externalFallbacks": sum(bool(v["fallback"]) for v in external_quality.values())}, indent=2))


if __name__ == "__main__":
    main()
