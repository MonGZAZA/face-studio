"""Score saved normal-guided mesh transfers against the iBUG 3dMDLab scans.

Predictions are frozen in the input transfer JSON. Scans are used only for the
established seven-anchor alignment and final metrics. Bootstrap units are the
four independent people, not their two expression scans.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import trimesh

from score_3dmdlab_face_studio_surface import (
    face_region_surface_error, surface_error, uniform_surface,
)
from score_3dmdlab_surface import read_obj, transform_mesh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
MANIFEST = DATA / "3dmdlab-real" / "input-manifest.json"
STABLE_FS = np.asarray((33, 133, 362, 263, 61, 291, 152), dtype=np.int64)
STABLE_SCAN = np.asarray((36, 39, 42, 45, 48, 54, 8), dtype=np.int64)
RATIO_IDS = np.asarray((31, 35, 39, 42), dtype=np.int64)


def bootstrap_subject_mean(values: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, (50_000, len(values)), replace=True).mean(axis=1)
    return [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    transfer_path = args.transfer if args.transfer.is_absolute() else ROOT / args.transfer
    transfer = json.loads(transfer_path.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    scan_rows = {(int(row["subject"]), scan["capture_key"]): scan
                 for row in manifest["rows"] for scan in row["reference_scans"]}
    with (ROOT / "research" / "external" / "itwmm" / "evaluation" /
          "lsfm_lms_indexes.pkl").open("rb") as stream:
        lsfm = np.asarray(pickle.load(stream), dtype=np.int64)

    rows = []
    for pred in transfer["rows"]:
        subject, capture = int(pred["subject"]), str(pred["captureKey"])
        scan_row = scan_rows[(subject, capture)]
        mesh_record = transfer["predictedMeshes"][str(subject)]
        faces = np.asarray(mesh_record["faces"], dtype=np.int64)
        baseline = np.asarray(mesh_record["baselineCm"], dtype=np.float64) * 10.
        candidate = np.asarray(mesh_record["refinedCm"], dtype=np.float64) * 10.
        scan_path = DATA / "3dmdlab-real" / scan_row["scan"]
        scan_vertices = read_obj(scan_path)
        scan_mesh = trimesh.load(scan_path, force="mesh", process=False)
        scan_marks = scan_vertices[lsfm]
        target_anchors = scan_marks[STABLE_SCAN]
        ratio_marks = scan_marks[RATIO_IDS]
        eye_width = float(np.linalg.norm(ratio_marks[2] - ratio_marks[3]))
        nose_center = ratio_marks[:2].mean(axis=0)
        baseline_aligned = transform_mesh(baseline, baseline[STABLE_FS], target_anchors)
        candidate_aligned = transform_mesh(candidate, candidate[STABLE_FS], target_anchors)
        target_surface = uniform_surface(np.asarray(scan_mesh.vertices),
                                         np.asarray(scan_mesh.faces), 7182 + subject)
        baseline_surface = uniform_surface(baseline_aligned, faces, 20261222 + subject)
        candidate_surface = uniform_surface(candidate_aligned, faces, 20261222 + subject)
        reference_ratio = float(scan_row["ratio"])
        baseline_ratio = float(np.linalg.norm(baseline[129] - baseline[358]) /
                               np.linalg.norm(baseline[133] - baseline[362]))
        candidate_ratio = float(np.linalg.norm(candidate[129] - candidate[358]) /
                                np.linalg.norm(candidate[133] - candidate[362]))
        score_pair = {}
        for name, sample in (("faceStudio", baseline_surface), ("candidate", candidate_surface)):
            score_pair[name] = {
                "noseSurfacePercentIwd": surface_error(sample, target_surface,
                                                       nose_center, eye_width)["symmetricChamferMeanPercentIwd"],
                "faceSurfacePercentIwd": face_region_surface_error(
                    sample, target_surface, scan_marks, eye_width)["symmetricChamferMeanPercentIwd"],
            }
        rows.append({"subject": subject, "captureKey": capture,
                     "referenceRatio": reference_ratio,
                     "faceStudioRatio": baseline_ratio, "candidateRatio": candidate_ratio,
                     "faceStudioRatioApePercent": abs(baseline_ratio / reference_ratio - 1.) * 100.,
                     "candidateRatioApePercent": abs(candidate_ratio / reference_ratio - 1.) * 100.,
                     **score_pair})

    subjects = sorted({row["subject"] for row in rows})
    per_subject = {}
    for subject in subjects:
        subset = [row for row in rows if row["subject"] == subject]
        per_subject[str(subject)] = {
            metric: {
                method: float(np.mean([row[method][metric] for row in subset]))
                for method in ("faceStudio", "candidate")
            }
            for metric in ("noseSurfacePercentIwd", "faceSurfacePercentIwd")
        }
        per_subject[str(subject)]["ratioMapePercent"] = {
            method: float(np.mean([row[f"{method}RatioApePercent"] for row in subset]))
            for method in ("faceStudio", "candidate")
        }

    summary = {}
    for idx, metric in enumerate(("noseSurfacePercentIwd", "faceSurfacePercentIwd", "ratioMapePercent")):
        deltas = np.asarray([
            per_subject[str(subject)][metric]["candidate"] -
            per_subject[str(subject)][metric]["faceStudio"] for subject in subjects
        ], dtype=np.float64)
        summary[metric] = {
            "faceStudioMean": float(np.mean([per_subject[str(s)][metric]["faceStudio"] for s in subjects])),
            "candidateMean": float(np.mean([per_subject[str(s)][metric]["candidate"] for s in subjects])),
            "candidateMinusFaceStudioMean": float(deltas.mean()),
            "subjectBootstrap95": bootstrap_subject_mean(deltas, 20281220 + idx),
            "subjectsImproved": int((deltas < 0).sum()),
            "subjectsWorsened": int((deltas > 0).sum()),
            "perSubjectDeltas": deltas.tolist(),
        }
    output = {
        "method": "saved frozen normal-guided predictions; scan used only for seven-anchor alignment and evaluation",
        "transferJson": str(transfer_path.relative_to(ROOT)) if transfer_path.is_relative_to(ROOT) else str(transfer_path),
        "independentSubjects": len(subjects), "expressionScans": len(rows),
        "bootstrapUnit": "subject (two expression scans averaged within each subject)",
        "summary": summary, "perSubject": per_subject, "rows": rows,
    }
    out_path = args.output or (DATA / "skullptor-normal-estimator" /
                               f"{transfer_path.stem}-score.json")
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out_path), "independentSubjects": len(subjects),
                      "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
