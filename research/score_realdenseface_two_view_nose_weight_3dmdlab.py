from __future__ import annotations

import json
from pathlib import Path
import pickle

import numpy as np
import trimesh

from dense_ply_io import read_ply
from score_3dmdlab_face_studio_surface import (
    COHORT, ANCHOR_IDS, MP_ANCHORS, anchors, face_region_surface_error,
    nose_metric_errors, paired_delta, surface_error, transform_mesh, uniform_surface,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
PREDICTION = DATA / "realdenseface-two-view-nose-weight-sweep.json"
BASELINE = DATA / "dense-benchmark" / "3dmdlab-face-studio-surface-comparison.json"
OUT = DATA / "realdenseface-two-view-nose-weight-3dmdlab-score.json"


def main() -> None:
    frozen = json.loads(PREDICTION.read_text(encoding="utf-8"))
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    by_subject = {int(row["subject"]): row for row in frozen["external3dmdlab"]["rows"]}
    baseline_by_key = {(int(r["subject"]), r["captureKey"]): r for r in baseline["rows"]}
    manifest = json.loads((COHORT / "input-manifest.json").read_text(encoding="utf-8"))
    with (ROOT / "research" / "external" / "itwmm" / "evaluation" / "lsfm_lms_indexes.pkl").open("rb") as f:
        lsfm = np.asarray(pickle.load(f), dtype=np.int64)
    rows = []
    for subject_row in manifest["rows"]:
        subject = int(subject_row["subject"])
        predrow = by_subject[subject]
        vertices = np.asarray(predrow["positionsCm"], dtype=np.float64).reshape(-1, 3)
        candidate_mesh = trimesh.load(DATA / predrow["meshPly"], force="mesh", process=False)
        faces = np.asarray(candidate_mesh.faces)
        for scanrow in subject_row["reference_scans"]:
            scan_path = COHORT / scanrow["scan"]
            scan_mesh = trimesh.load(scan_path, force="mesh", process=False)
            scan_vertices = np.asarray(scan_mesh.vertices)
            landmarks = scan_vertices[lsfm]
            stable_ids = (33, 133, 362, 263, 61, 291, 152)
            scan_ids = (36, 39, 42, 45, 48, 54, 8)
            aligned = transform_mesh(vertices, anchors(vertices, stable_ids), anchors(landmarks, scan_ids))
            # iBUG/68 inner canthi are indices 39 and 42. Keep this identical
            # to the shared scorer's ratio-anchor definition.
            iwd = float(np.linalg.norm(landmarks[39] - landmarks[42]))
            nose = (landmarks[31] + landmarks[35]) * 0.5
            scan_sample = uniform_surface(scan_vertices, np.asarray(scan_mesh.faces), seed=7182 + subject)
            pred_sample = uniform_surface(aligned, faces, seed=20261229 + subject)
            nosepoints = aligned[np.asarray((168, 4, 2))]
            base = baseline_by_key[(subject, scanrow["capture_key"])]
            scan_ratio = float(base["scanRatio"])
            candidate_ratio = float(predrow["ratio"])
            methods = {
                "two-view nose-weighted correction": {
                    "ratioErrorPercent": abs(candidate_ratio / scan_ratio - 1) * 100,
                    "surface": surface_error(pred_sample, scan_sample, nose, iwd),
                    "faceSurface": face_region_surface_error(pred_sample, scan_sample, landmarks, iwd),
                    "nose": nose_metric_errors(nosepoints, landmarks, iwd),
                },
                "Face Studio": {
                    "ratioErrorPercent": base["ratioErrorsPercent"]["Face Studio"],
                    "surface": base["surface"]["Face Studio"],
                    "faceSurface": base["faceSurface"]["Face Studio"],
                    "nose": base["noseMetricErrorsPercentIwd"]["Face Studio"],
                },
                "UVFaceFusion": {
                    "ratioErrorPercent": base["ratioErrorsPercent"]["UVFaceFusion"],
                    "surface": base["surface"]["UVFaceFusion"],
                    "faceSurface": base["faceSurface"]["UVFaceFusion"],
                    "nose": base["noseMetricErrorsPercentIwd"]["UVFaceFusion"],
                },
            }
            rows.append({"subject": subject, "captureKey": scanrow["capture_key"], "methods": methods})

    summary = {}
    for method in rows[0]["methods"]:
        subj = sorted({r["subject"] for r in rows})
        summary[method] = {"independentSubjects": len(subj)}
        for metric in ("ratioErrorPercent",):
            summary[method][metric] = float(np.mean([np.mean([r["methods"][method][metric] for r in rows if r["subject"] == s]) for s in subj]))
        for field in ("surface", "faceSurface"):
            summary[method][field] = float(np.mean([np.mean([r["methods"][method][field]["symmetricChamferMeanPercentIwd"] for r in rows if r["subject"] == s]) for s in subj]))
        summary[method]["nose"] = {key: float(np.mean([np.mean([r["methods"][method]["nose"][key] for r in rows if r["subject"] == s]) for s in subj])) for key in ("noseLength", "nasalHeight", "tipProtrusion")}
    compact = []
    for metric in ("ratio", "surface", "face_surface", "noseLength", "nasalHeight", "tipProtrusion"):
        for baseline_method in ("Face Studio", "UVFaceFusion"):
            if metric == "ratio":
                a = [{"subject": r["subject"], "ratioErrorsPercent": {"c": r["methods"]["two-view nose-weighted correction"]["ratioErrorPercent"], "b": r["methods"][baseline_method]["ratioErrorPercent"]}} for r in rows]
                d = paired_delta(a, "c", "b", "ratio")
            else:
                field = "surface" if metric == "surface" else "faceSurface" if metric == "face_surface" else "noseMetricErrorsPercentIwd"
                key = "symmetricChamferMeanPercentIwd" if metric in ("surface", "face_surface") else metric
                a = []
                for r in rows:
                    a.append({"subject": r["subject"], field: {"c": r["methods"]["two-view nose-weighted correction"]["surface" if metric == "surface" else "faceSurface" if metric == "face_surface" else "nose"], "b": r["methods"][baseline_method]["surface" if metric == "surface" else "faceSurface" if metric == "face_surface" else "nose"]}})
                d = paired_delta(a, "c", "b", metric)
            compact.append({"metric": metric, "baseline": baseline_method, **d})
    result = {"protocol": "Same two images as UVFaceFusion; frozen RealDenseFace two-view model; seven non-nasal stable anchors for scan alignment; scan reference surfaces and landmarks; subject-averaged paired comparisons.", "subjects": 4, "rows": rows, "summary": summary, "pairedComparisons": compact, "limitations": ["Only four independent external subjects.", "Subject-level bootstrap and sign-flip inference are very low power.", "Surface mask and alignment are exploratory rather than the official NoW/REALY protocol.", "The 3dMDLab scan captures may differ in expression and acquisition conditions from the two input images."]}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "pairedComparisons": compact}, indent=2))


if __name__ == "__main__":
    main()
