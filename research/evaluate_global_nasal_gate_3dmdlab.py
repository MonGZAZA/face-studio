"""Evaluate the training-selected nasal spatial gate on the reused pilot.

Gate radius is frozen at 1.0 IOD from RealDenseFace early-stop identities.
The 3dMDLab scans are used only for alignment and scoring, never selection.
This is diagnostic because the pilot has already informed prior experiments.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import trimesh

from score_3dmdlab_face_studio_surface import (
    face_region_surface_error, surface_error, uniform_surface,
)
from score_3dmdlab_surface import read_obj, transform_mesh
from score_3dmdlab_normal_guided_transfer import bootstrap_subject_mean

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
DIR = DATA / "skullptor-normal-estimator"
GENERAL = DIR / "3dmdlab-global-image-surface-corrector.json"
NASAL = DIR / "3dmdlab-global-image-surface-nose-corrector.json"
MANIFEST = DATA / "3dmdlab-real" / "input-manifest.json"
OUT = DIR / "3dmdlab-global-nasal-region-gate-score.json"
STABLE_FS = np.asarray((33, 133, 362, 263, 61, 291, 152), dtype=np.int64)
STABLE_SCAN = np.asarray((36, 39, 42, 45, 48, 54, 8), dtype=np.int64)
RATIO_IDS = np.asarray((31, 35, 39, 42), dtype=np.int64)
RADIUS_IOD = 1.0


def main() -> None:
    general = json.loads(GENERAL.read_text(encoding="utf-8"))
    nasal = json.loads(NASAL.read_text(encoding="utf-8"))
    g_rows = {(int(r["subject"]), str(r["captureKey"])) for r in general["rows"]}
    n_rows = {(int(r["subject"]), str(r["captureKey"])) for r in nasal["rows"]}
    if g_rows != n_rows:
        raise ValueError("General and nasal transfers do not cover identical captures")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    scans = {(int(r["subject"]), s["capture_key"]): s
             for r in manifest["rows"] for s in r["reference_scans"]}
    with (ROOT / "research" / "external" / "itwmm" / "evaluation" /
          "lsfm_lms_indexes.pkl").open("rb") as f:
        lsfm = np.asarray(pickle.load(f), dtype=np.int64)

    rows = []
    for pred in general["rows"]:
        sid, capture = int(pred["subject"]), str(pred["captureKey"])
        g = general["predictedMeshes"][str(sid)]
        n = nasal["predictedMeshes"][str(sid)]
        base_cm = np.asarray(g["baselineCm"], dtype=np.float64)
        if not np.allclose(base_cm, np.asarray(n["baselineCm"]), atol=1e-7):
            raise ValueError(f"Baseline mesh mismatch for subject {sid}")
        base = base_cm * 10.
        gd = (np.asarray(g["refinedCm"]) - base_cm) * 10.
        nd = (np.asarray(n["refinedCm"]) - base_cm) * 10.
        iod = float(np.linalg.norm(base[133] - base[362]))
        dist = np.linalg.norm(base - base[4][None, :], axis=1)
        gate = np.exp(-.5 * (dist / max(RADIUS_IOD * iod, 1e-6)) ** 2)[:, None]
        candidate = base + gd + gate * (nd - gd)
        faces = np.asarray(g["faces"], dtype=np.int64)
        scan = scans[(sid, capture)]
        scan_path = DATA / "3dmdlab-real" / scan["scan"]
        scan_vertices = read_obj(scan_path)
        scan_mesh = trimesh.load(scan_path, force="mesh", process=False)
        marks = scan_vertices[lsfm]
        target_anchors = marks[STABLE_SCAN]
        ratio_marks = marks[RATIO_IDS]
        eye_width = float(np.linalg.norm(ratio_marks[2] - ratio_marks[3]))
        nose_center = ratio_marks[:2].mean(axis=0)
        base_aligned = transform_mesh(base, base[STABLE_FS], target_anchors)
        candidate_aligned = transform_mesh(candidate, candidate[STABLE_FS], target_anchors)
        target_surface = uniform_surface(np.asarray(scan_mesh.vertices),
                                         np.asarray(scan_mesh.faces), 7182 + sid)
        base_surface = uniform_surface(base_aligned, faces, 20261222 + sid)
        cand_surface = uniform_surface(candidate_aligned, faces, 20261222 + sid)
        ref_ratio = float(scan["ratio"])
        ratios = [float(np.linalg.norm(m[129] - m[358]) /
                        np.linalg.norm(m[133] - m[362])) for m in (base, candidate)]
        metrics = {}
        for name, sample in (("faceStudio", base_surface), ("candidate", cand_surface)):
            metrics[name] = {
                "noseSurfacePercentIwd": surface_error(
                    sample, target_surface, nose_center, eye_width)["symmetricChamferMeanPercentIwd"],
                "faceSurfacePercentIwd": face_region_surface_error(
                    sample, target_surface, marks, eye_width)["symmetricChamferMeanPercentIwd"],
            }
        rows.append({"subject": sid, "captureKey": capture,
                     "faceStudio": metrics["faceStudio"], "candidate": metrics["candidate"],
                     "faceStudioRatioMapePercent": abs(ratios[0] / ref_ratio - 1.) * 100.,
                     "candidateRatioMapePercent": abs(ratios[1] / ref_ratio - 1.) * 100.})

    subject_ids = sorted({r["subject"] for r in rows})
    per_subject = {}
    for sid in subject_ids:
        subset = [r for r in rows if r["subject"] == sid]
        per_subject[str(sid)] = {}
        for metric in ("noseSurfacePercentIwd", "faceSurfacePercentIwd"):
            per_subject[str(sid)][metric] = {
                method: float(np.mean([r[method][metric] for r in subset]))
                for method in ("faceStudio", "candidate")}
        for method in ("faceStudio", "candidate"):
            key = f"{method}RatioMapePercent"
            per_subject[str(sid)][f"{method}RatioMapePercent"] = float(
                np.mean([r[key] for r in subset]))
    summary = {}
    for i, metric in enumerate(("noseSurfacePercentIwd", "faceSurfacePercentIwd",
                                "faceStudioRatioMapePercent")):
        if metric == "faceStudioRatioMapePercent":
            bkey, ckey = "faceStudioRatioMapePercent", "candidateRatioMapePercent"
            bvals = np.asarray([per_subject[str(s)][bkey] for s in subject_ids])
            cvals = np.asarray([per_subject[str(s)][ckey] for s in subject_ids])
            label = "ratioMapePercent"
        else:
            bvals = np.asarray([per_subject[str(s)][metric]["faceStudio"] for s in subject_ids])
            cvals = np.asarray([per_subject[str(s)][metric]["candidate"] for s in subject_ids])
            label = metric
        delta = cvals - bvals
        summary[label] = {"faceStudioMean": float(bvals.mean()), "candidateMean": float(cvals.mean()),
                          "candidateMinusFaceStudioMean": float(delta.mean()),
                          "subjectBootstrap95": bootstrap_subject_mean(delta, 202612240 + i),
                          "subjectsImproved": int((delta < 0).sum()),
                          "subjectsWorsened": int((delta > 0).sum()),
                          "perSubjectDeltas": delta.tolist()}
    output = {"method": "frozen 1.0-IOD Gaussian gate between general-surface and nasal-surface correctors",
              "selection": "radius selected only on 46 RealDenseFace early-stop identities",
              "diagnosticCohort": "reused iBUG 3dMDLab pilot; four people, eight scans; not independent confirmation",
              "gate": "exp(-0.5 * (distance from baseline nose-tip vertex 4 / (1.0 * baseline IOD))^2)",
              "scanUse": "scans used only for shared seven-anchor alignment and scoring",
              "independentSubjects": len(subject_ids), "expressionScans": len(rows),
              "bootstrapUnit": "subject; two expressions averaged within subject",
              "summary": summary, "perSubject": per_subject, "rows": rows}
    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
