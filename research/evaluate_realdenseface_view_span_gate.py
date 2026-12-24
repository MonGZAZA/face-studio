"""Audit a train-derived pose-span support gate for normal mesh refinement.

The cutoff is fixed from the 10th percentile of the 243 training subjects'
maximum camera-axis span. The 3dMDLab scans are never used to set the cutoff.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dense_ply_io import read_ply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TRAIN_MANIFEST = DATA / "realdenseface-av256-train" / "input-manifest.json"
VAL_REFS = DATA / "realdenseface-av256-validation" / "reference-ratios.json"
VAL_NORMAL = DATA / "skullptor-normal-estimator" / "generic-dinov2-normal-guided-mesh-validation.json"
VAL_BLEND = DATA / "skullptor-normal-estimator" / "generic-dinov2-face-studio-mesh-blend.json"
VAL_TARGETS = DATA / "realdenseface-shape-correction-targets.json"
MESH_DIR = DATA / "skullptor-normal-estimator" / "generic-dinov2-face-studio-mesh-blend-meshes"
EXTERNAL = DATA / "skullptor-normal-estimator" / "3dmdlab-generic-dinov2-calibrated-transfer-score.json"
EXTERNAL_POSES = DATA / "3dmdlab-camera-pose-from-facestudio.json"


def max_pair_span(rotations) -> float:
    axes = []
    for rotation in rotations:
        r = np.asarray(rotation, dtype=np.float64)[:3, :3]
        axis = r.T[:, 2]
        axes.append(axis / max(np.linalg.norm(axis), 1e-12))
    angles = [np.rad2deg(np.arccos(np.clip(np.dot(axes[i], axes[j]), -1., 1.)))
              for i in range(len(axes)) for j in range(i + 1, len(axes))]
    return float(max(angles)) if angles else 0.


def main():
    train_manifest = json.loads(TRAIN_MANIFEST.read_text(encoding="utf-8"))
    train_spans = {int(r["subject"]): max_pair_span([p["extrinsics"] for p in r["photos"]])
                   for r in train_manifest["rows"]}
    threshold = float(np.quantile(list(train_spans.values()), .10))
    val_refs = json.loads(VAL_REFS.read_text(encoding="utf-8"))["subjects"]
    camera_db = json.loads((DATA / "RealDenseFace-Ava256" / "metadata" / "cameras.json").read_text(encoding="utf-8"))
    val_spans = {int(sid): max_pair_span([camera_db[row["source_subject"]][v["camera_id"]]["R"]
                                          for v in row["camera_views"]])
                 for sid, row in val_refs.items()}
    normal = json.loads(VAL_NORMAL.read_text(encoding="utf-8"))["rows"]
    blend = json.loads(VAL_BLEND.read_text(encoding="utf-8"))["validation"]["surfaceRows"]
    targets = json.loads(VAL_TARGETS.read_text(encoding="utf-8"))["datasets"]["validation"]["rows"]
    target_map = {int(r["subject"]): float(r["referenceRatio"]) for r in targets}
    blend_map = {int(r["subject"]): r for r in blend}
    val_rows = []
    for row in normal:
        sid = int(row["subject"])
        vertices, _ = read_ply(MESH_DIR / f"realdenseface-validation-{sid:03d}.ply")
        ratio = float(np.linalg.norm(vertices[129]-vertices[358]) /
                      np.linalg.norm(vertices[133]-vertices[362]))
        baseline_ratio = float(row["face_studio_measurements"]["noseWidthOverInnerCanthal"])
        candidate_ratio_error = abs(ratio / target_map[sid]-1)*100
        base_ratio_error = abs(baseline_ratio / target_map[sid]-1)*100
        span = val_spans[sid]
        passed = span >= threshold
        candidate = blend_map[sid]
        val_rows.append({"subject": sid, "spanDegrees": span, "gatePass": passed,
            "baseline": {"wholeMm": float(row["face_studio_baseline"]["mean_mm"]),
                         "faceRegionMm": float(row["face_studio_face_region"]["mean_mm"]),
                         "ratioApePercent": base_ratio_error},
            "candidate": {"wholeMm": float(candidate["wholeSurface"]["mean_mm"]),
                          "faceRegionMm": float(candidate["faceRegionSurface"]["mean_mm"]),
                          "ratioApePercent": candidate_ratio_error},
            "gated": ({"wholeMm": float(candidate["wholeSurface"]["mean_mm"]),
                       "faceRegionMm": float(candidate["faceRegionSurface"]["mean_mm"]),
                       "ratioApePercent": candidate_ratio_error} if passed else
                      {"wholeMm": float(row["face_studio_baseline"]["mean_mm"]),
                       "faceRegionMm": float(row["face_studio_face_region"]["mean_mm"]),
                       "ratioApePercent": base_ratio_error})})
    summaries = {}
    for metric in ("wholeMm", "faceRegionMm", "ratioApePercent"):
        deltas = np.asarray([r["gated"][metric]-r["baseline"][metric] for r in val_rows])
        draws = np.random.default_rng(20281225).choice(deltas, (50_000, len(deltas)), replace=True).mean(axis=1)
        summaries[metric] = {"meanCandidateMinusBaseline": float(deltas.mean()),
            "subjectBootstrap95": [float(v) for v in np.quantile(draws,[.025,.975])],
            "subjectsImproved": int((deltas<0).sum()), "subjectsWorsened": int((deltas>0).sum())}
    ext = json.loads(EXTERNAL.read_text(encoding="utf-8"))
    direct = json.loads((DATA / "skullptor-normal-estimator" /
                         "3dmdlab-generic-dinov2-normal-transfer.json").read_text(encoding="utf-8"))
    poses = json.loads(EXTERNAL_POSES.read_text(encoding="utf-8"))["views"]
    ext_spans = {sid: max_pair_span([v["R"] for v in poses if int(v["subject"]) == sid])
                 for sid in sorted({int(v["subject"]) for v in poses})}
    external_gate = {"subjects": len(ext_spans), "passed": int(sum(x >= threshold for x in ext_spans.values())),
                     "spansDegrees": {str(k): v for k,v in ext_spans.items()},
                     "gatedPrediction": "FaceStudio fallback for every subject" if all(x < threshold for x in ext_spans.values()) else "mixed"}
    output = {"method": "hard gate on maximum pairwise camera-axis span; below cutoff use unmodified FaceStudio mesh",
        "cutoffSelection": {"trainingSubjects": len(train_spans), "quantile": .10,
            "thresholdDegrees": threshold, "trainingSpanQuantilesDegrees":
                {str(q): float(np.quantile(list(train_spans.values()),q)) for q in (.0,.1,.5,.9,1.)}},
        "validation": {"subjects": len(val_rows), "gatePassed": sum(r["gatePass"] for r in val_rows),
            "spanDegrees": {str(k):v for k,v in val_spans.items()}, "summary": summaries, "rows": val_rows},
        "external3dMDLab": {**external_gate, "independentPeople": len(ext_spans),
            "inputPoseRmsPx": 14.8569,
            "interpretation": "The support gate abstains outside the five-view pose-span training range. It avoids transferring the candidate but cannot claim an external accuracy gain.",
            "directCandidateSurfaceDeltaPercentIwd": direct["summary"]["surface"]["candidateMinusBaselineMean"],
            "calibratedCandidateSurfaceDeltaPercentIwd": ext["summary"]["surface"]["candidateMinusFaceStudioMean"]}}
    out = DATA / "skullptor-normal-estimator" / "generic-dinov2-view-span-gate.json"
    out.write_text(json.dumps(output, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "cutoff": output["cutoffSelection"],
                      "validation": {"gatePassed": output["validation"]["gatePassed"], "summary": summaries},
                      "external": external_gate}, indent=2))


if __name__ == "__main__":
    main()
