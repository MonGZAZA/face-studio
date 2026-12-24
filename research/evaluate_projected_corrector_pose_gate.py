"""Evaluate a training-derived pose-support abstention gate for a mesh corrector.

Below the 10th-percentile training pose span, return the original Face Studio
mesh. The cutoff is computed only from RealDenseFace training camera metadata.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import experiment_normal_guided_local_alar_correction as alar
from dense_ply_io import read_ply
from score_realdenseface_shape_correction_surface import similarity_transform

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = DATA / "skullptor-normal-estimator"
TRAIN_MANIFEST = DATA / "realdenseface-av256-train" / "input-manifest.json"
VAL_REFS = DATA / "realdenseface-av256-validation" / "reference-ratios.json"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
FS = DATA / "realdenseface-face-studio-meshes.json"
BASE = OUT / "generic-dinov2-normal-guided-mesh-validation.json"
EXTERNAL_POSES = DATA / "3dmdlab-camera-pose-from-facestudio.json"
ANCHORS = np.asarray([129, 358, 133, 362], dtype=np.int64)


def max_pair_span(rotations) -> float:
    axes = []
    for rotation in rotations:
        r = np.asarray(rotation, dtype=np.float64)[:3, :3]
        axis = r.T[:, 2]
        axes.append(axis / max(np.linalg.norm(axis), 1e-12))
    angles = [np.rad2deg(np.arccos(np.clip(np.dot(axes[i], axes[j]), -1., 1.)))
              for i in range(len(axes)) for j in range(i + 1, len(axes))]
    return float(max(angles)) if angles else 0.


def metric_summary(baseline, candidate, gated) -> dict:
    baseline, candidate, gated = map(np.asarray, (baseline, candidate, gated))
    return {"baselineMean": float(baseline.mean()), "candidateMean": float(candidate.mean()),
            "gatedMean": float(gated.mean()),
            "candidateMinusBaseline": alar.paired_ci(candidate, baseline, 202612250),
            "gatedMinusBaseline": alar.paired_ci(gated, baseline, 202612251)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mesh-dir", type=Path,
                   default=OUT / "surface-aware-projected-corrector-two-view-projected")
    p.add_argument("--output", type=Path,
                   default=OUT / "surface-aware-projected-corrector-two-view-pose-gate.json")
    p.add_argument("--external-score", type=Path,
                   default=OUT / "3dmdlab-surface-aware-two-view-topology-projected-score.json")
    p.add_argument("--mesh-units", choices=("cm", "mm", "world-mm"), default="cm",
                   help="Coordinate convention in candidate PLYs; world-mm meshes are already registered")
    a = p.parse_args()
    mesh_dir = a.mesh_dir if a.mesh_dir.is_absolute() else ROOT / a.mesh_dir
    output_path = a.output if a.output.is_absolute() else ROOT / a.output
    external_path = a.external_score if a.external_score.is_absolute() else ROOT / a.external_score

    train_rows = json.loads(TRAIN_MANIFEST.read_text(encoding="utf-8"))["rows"]
    train_spans = {int(r["subject"]): max_pair_span([r["photos"][0]["extrinsics"],
                                                     r["photos"][4]["extrinsics"]])
                   for r in train_rows}
    cutoff = float(np.quantile(list(train_spans.values()), .10))
    references = json.loads(VAL_REFS.read_text(encoding="utf-8"))["subjects"]
    camera_db = json.loads((DATA / "RealDenseFace-Ava256" / "metadata" / "cameras.json").read_text(encoding="utf-8"))
    val_spans = {int(sid): max_pair_span([camera_db[row["source_subject"]][str(row["camera_views"][0]["camera_id"])]["R"],
                                          camera_db[row["source_subject"]][str(row["camera_views"][4]["camera_id"])]["R"]])
                 for sid, row in references.items()}
    target_rows = json.loads(TARGETS.read_text(encoding="utf-8"))["datasets"]["validation"]["rows"]
    target_map = {int(r["subject"]): r for r in target_rows}
    fs = json.loads(FS.read_text(encoding="utf-8"))
    faces = np.asarray(fs["triangles"], dtype=np.int64).reshape(-1, 3)
    fs_rows = {int(r["subject"]): r for r in fs["rows"]}
    base_report = json.loads(BASE.read_text(encoding="utf-8"))["rows"]
    base_report_map = {int(r["subject"]): r for r in base_report}
    ids = sorted(set(val_spans) & set(fs_rows) & set(base_report_map) & set(target_map))
    surface_inputs, baseline_world, candidate_world = [], {}, {}
    baseline_ratio, candidate_ratio, truth_ratio = [], [], []
    gate_pass = []
    for sid in ids:
        base = np.asarray(fs_rows[sid]["positionsCm"], dtype=np.float64).reshape(468, 3) * 10.
        mesh_path = mesh_dir / f"validation-{sid:03d}.ply"
        if not mesh_path.exists():
            mesh_path = mesh_dir / str(sid) / "normal-guided.ply"
        pred, pred_faces = read_ply(mesh_path)
        if not np.array_equal(pred_faces, faces):
            raise ValueError(f"Topology mismatch for subject {sid}")
        pred = pred.astype(np.float64) * (10. if a.mesh_units == "cm" else 1.)
        target = target_map[sid]
        # Match the mesh-refinement experiment: Face Studio's stored reference
        # points define the fixed-anchor alignment. The validation target row's
        # points use a different registration frame and must not be mixed here.
        anchors = np.asarray(references[str(sid)]["reference_points_world"], dtype=np.float64)
        rot, scale, trans = similarity_transform(base[ANCHORS], anchors)
        baseline_world[sid] = scale * base @ rot + trans
        if a.mesh_units == "world-mm":
            candidate_world[sid] = pred
        else:
            rot, scale, trans = similarity_transform(pred[ANCHORS], anchors)
            candidate_world[sid] = scale * pred @ rot + trans
        baseline_ratio.append(np.linalg.norm(base[129] - base[358]) / np.linalg.norm(base[133] - base[362]))
        candidate_ratio.append(np.linalg.norm(pred[129] - pred[358]) / np.linalg.norm(pred[133] - pred[362]))
        truth_ratio.append(float(target["referenceRatio"]))
        gate_pass.append(val_spans[sid] >= cutoff)
        surface_inputs.append(base_report_map[sid])
    assets = np.load(DATA / "dense-weights" / "realdenseface-flame-assets.npz", allow_pickle=False)
    region_faces = assets["key_region_faces"].astype(np.int64)
    scan_faces = assets["faces"].astype(np.int64)
    surfaces = alar.load_surfaces(surface_inputs, target_map, faces, region_faces, target_faces=scan_faces)
    base_scores = alar.score_surfaces(surface_inputs, baseline_world, faces, surfaces)
    candidate_scores = alar.score_surfaces(surface_inputs, candidate_world, faces, surfaces)
    select = np.asarray(gate_pass, dtype=bool)

    def metric(rows, name):
        return np.asarray([r[name]["mean_mm"] for r in rows], dtype=np.float64)

    b_whole, c_whole = metric(base_scores, "wholeSurface"), metric(candidate_scores, "wholeSurface")
    b_face, c_face = metric(base_scores, "faceRegionSurface"), metric(candidate_scores, "faceRegionSurface")
    b_ratio = np.abs(np.asarray(baseline_ratio) / truth_ratio - 1) * 100
    c_ratio = np.abs(np.asarray(candidate_ratio) / truth_ratio - 1) * 100
    ext_spans = json.loads(EXTERNAL_POSES.read_text(encoding="utf-8"))["views"]
    external_subjects = sorted({int(v["subject"]) for v in ext_spans})
    external_span = {sid: max_pair_span([v["R"] for v in ext_spans if int(v["subject"]) == sid])
                     for sid in external_subjects}
    external_gate = {str(sid): external_span[sid] >= cutoff for sid in external_subjects}
    external = json.loads(external_path.read_text(encoding="utf-8"))["summary"]
    output = {
        "method": "10th-percentile fixed outer-view pair pose-span gate; raw Face Studio fallback below support",
        "cutoffDegrees": cutoff,
        "trainSpanQuantiles": {str(q): float(np.quantile(list(train_spans.values()), q))
                               for q in (0., .1, .5, .9, 1.)},
        "validation": {"subjects": len(ids), "passed": int(select.sum()),
                       "spansDegrees": {str(s): val_spans[s] for s in ids},
                       "wholeSurfaceMm": metric_summary(b_whole, c_whole, np.where(select, c_whole, b_whole)),
                       "faceRegionSurfaceMm": metric_summary(b_face, c_face, np.where(select, c_face, b_face)),
                       "ratioMapePercent": metric_summary(b_ratio, c_ratio, np.where(select, c_ratio, b_ratio)),
                       "perSubjectPass": {str(s): bool(g) for s, g in zip(ids, gate_pass, strict=True)}},
        "external3dMDLab": {"subjects": len(external_subjects), "passed": int(sum(external_gate.values())),
            "spansDegrees": {str(s): external_span[s] for s in external_subjects},
            "gatePass": external_gate,
            "ungatedCandidate": {k: v["candidateMean"] for k, v in external.items()},
            "gatedUses": "FaceStudio baseline for every out-of-support identity"},
        "limitations": ["The validation cohort has been repeatedly used and is diagnostic.",
                        "The four-person 3dMDLab pilot has already informed prior model experiments.",
                        "The gate uses fixed outer views 0 and 4 for RealDenseFace scoring.",
                        "Pose span is a support heuristic; it does not identify all appearance or calibration shifts."]}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output_path), "cutoffDegrees": cutoff,
                      "validationPassed": int(select.sum()), "validationSubjects": len(ids),
                      "validationGatedWholeDelta": output["validation"]["wholeSurfaceMm"]["gatedMinusBaseline"]["candidateMinusBaseline"],
                      "validationGatedFaceDelta": output["validation"]["faceRegionSurfaceMm"]["gatedMinusBaseline"]["candidateMinusBaseline"],
                      "externalPassed": int(sum(external_gate.values())), "externalSubjects": len(external_subjects)}, indent=2))


if __name__ == "__main__":
    main()
