"""Score scan-blind GNM outputs against staged 3dMDLab reference scans.

Four scan landmarks (31, 35, 39, 42) define similarity alignment. Metrics are
computed on the remaining 64 standard 68-point landmarks, scan-masked central
face surface, and a scan-centered nasal surface. This is a four-person pilot,
not an official 3dMDLab benchmark score.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path
import itertools

import numpy as np
import trimesh

from gnm.shape import gnm_landmarks

from score_3dmdlab_face_studio_surface import (
    face_region_surface_error,
    surface_error,
    transform_mesh,
    uniform_surface,
)
from score_3dmdlab_surface import read_obj


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
COHORT = DATA / "3dmdlab-real"
ANCHOR_IDS = np.asarray((31, 35, 39, 42), dtype=np.int64)
FS_ANCHORS = np.asarray((129, 358, 133, 362), dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", type=int, nargs="*", default=None)
    parser.add_argument(
        "--output", type=Path,
        default=DATA / "gnm-3dmdlab" / "scan-blind-fit-score.json",
    )
    args = parser.parse_args()
    manifest = json.loads((COHORT / "input-manifest.json").read_text(encoding="utf-8"))
    fs = json.loads((DATA / "3dmdlab-face-studio-meshes.json").read_text(encoding="utf-8"))
    fs_by_subject = {int(row["subject"]): row for row in fs["rows"]}
    with (ROOT / "research" / "external" / "itwmm" / "evaluation" / "lsfm_lms_indexes.pkl").open("rb") as stream:
        lsfm_indices = np.asarray(pickle.load(stream), dtype=np.int64)
    gnm_lms = gnm_landmarks.load_landmarks(gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68)
    rows = []
    chosen = set(args.subjects) if args.subjects else None
    for subject_row in manifest["rows"]:
        subject = int(subject_row["subject"])
        if chosen is not None and subject not in chosen:
            continue
        fit_dir = DATA / "gnm-3dmdlab" / f"subject{subject:03d}-multiview"
        fit_path = fit_dir / "fit.json"
        if not fit_path.is_file():
            continue
        fit_meta = json.loads(fit_path.read_text(encoding="utf-8"))
        gnm_by_view = {int(row["view"]): row for row in fit_meta["outputs"]}
        fs_row = fs_by_subject[subject]
        photo_by_view = {int(photo["view"]): photo for photo in subject_row["photos"]}
        for view, output_row in gnm_by_view.items():
            photo_row = photo_by_view[view]
            expected_input = (COHORT / photo_row["image"]).resolve()
            actual_input = Path(output_row["input"]).resolve()
            if actual_input != expected_input:
                raise ValueError(f"GNM input path mismatch for subject {subject}, view {view}")
            image_hash = hashlib.sha256(expected_input.read_bytes()).hexdigest()
            if image_hash != fs_row["inputSha256"][view]:
                raise ValueError(f"Face Studio input hash mismatch for subject {subject}, view {view}")
            if output_row.get("inputSha256") and output_row["inputSha256"] != image_hash:
                raise ValueError(f"GNM input hash mismatch for subject {subject}, view {view}")
        fs_vertices = np.asarray(fs_row["geometry"]["positionsCm"], dtype=np.float64).reshape(-1, 3) / 100.0
        fs_faces = np.asarray(fs_row["geometry"]["triangles"], dtype=np.int64).reshape(-1, 3)
        view_by_key = {photo["capture_key"]: int(photo["view"]) for photo in subject_row["photos"]}
        for scan_row in subject_row["reference_scans"]:
            view = view_by_key[scan_row["capture_key"]]
            if view not in gnm_by_view:
                continue
            scan_path = COHORT / scan_row["scan"]
            scan = read_obj(scan_path)
            scan_landmarks = scan[lsfm_indices]
            scan_anchors = scan_landmarks[ANCHOR_IDS]
            iwd = float(np.linalg.norm(scan_anchors[2] - scan_anchors[3]))
            nose = scan_anchors[:2].mean(axis=0)
            holdout = np.asarray([i for i in range(68) if i not in set(ANCHOR_IDS.tolist())])
            scan_mesh = trimesh.load(scan_path, force="mesh", process=False)
            scan_sample = uniform_surface(np.asarray(scan_mesh.vertices), np.asarray(scan_mesh.faces), seed=7182 + subject)
            gnm_mesh_path = Path(gnm_by_view[view]["mesh"])
            gnm_mesh = trimesh.load(gnm_mesh_path, force="mesh", process=False)
            gnm_vertices = np.asarray(gnm_mesh.vertices, dtype=np.float64)
            gnm_faces = np.asarray(gnm_mesh.faces, dtype=np.int64)
            gnm_landmark_points = np.einsum(
                "ij,ijk->ik", gnm_lms.weights, gnm_vertices[gnm_lms.indices]
            )
            gnm_aligned = transform_mesh(
                gnm_vertices, gnm_landmark_points[ANCHOR_IDS], scan_anchors
            )
            gnm_lm_aligned = transform_mesh(
                gnm_landmark_points, gnm_landmark_points[ANCHOR_IDS], scan_anchors
            )
            gnm_sample = uniform_surface(gnm_aligned, gnm_faces, seed=8912 + subject)

            corrected_dir = DATA / "gnm-3dmdlab" / f"subject{subject:03d}-multiview-biascorrected"
            corrected_mesh_path = corrected_dir / f"view{view}.ply"
            corrected_metrics = None
            if corrected_mesh_path.is_file():
                corrected_mesh = trimesh.load(corrected_mesh_path, force="mesh", process=False)
                corrected_vertices = np.asarray(corrected_mesh.vertices, dtype=np.float64)
                corrected_faces = np.asarray(corrected_mesh.faces, dtype=np.int64)
                corrected_lms = np.einsum(
                    "ij,ijk->ik", gnm_lms.weights, corrected_vertices[gnm_lms.indices]
                )
                corrected_aligned = transform_mesh(
                    corrected_vertices, corrected_lms[ANCHOR_IDS], scan_anchors
                )
                corrected_lm_aligned = transform_mesh(
                    corrected_lms, corrected_lms[ANCHOR_IDS], scan_anchors
                )
                corrected_sample = uniform_surface(
                    corrected_aligned, corrected_faces, seed=8912 + subject
                )
                corrected_ratio = float(
                    np.linalg.norm(corrected_lm_aligned[31] - corrected_lm_aligned[35])
                    / np.linalg.norm(corrected_lm_aligned[39] - corrected_lm_aligned[42])
                )
                corrected_lm_error = np.linalg.norm(
                    corrected_lm_aligned[holdout] - scan_landmarks[holdout], axis=1
                ) / iwd * 100
                corrected_metrics = {
                    "heldOut64LandmarkMeanPercentIwd": float(corrected_lm_error.mean()),
                    "nasalSurface": surface_error(corrected_sample, scan_sample, nose, iwd),
                    "faceSurface": face_region_surface_error(corrected_sample, scan_sample, scan_landmarks, iwd),
                    "alignedAlarOverInnerCanthal": corrected_ratio,
                    "scanAlarOverInnerCanthal": float(scan_row["ratio"]),
                }
                corrected_metrics["ratioErrorPercent"] = abs(
                    corrected_ratio / corrected_metrics["scanAlarOverInnerCanthal"] - 1
                ) * 100

            fs_aligned = transform_mesh(
                fs_vertices, fs_vertices[FS_ANCHORS], scan_anchors
            )
            fs_sample = uniform_surface(fs_aligned, fs_faces, seed=8912 + subject)
            fs_lm_aligned = fs_aligned[FS_ANCHORS]

            gnm_lm_err = np.linalg.norm(gnm_lm_aligned[holdout] - scan_landmarks[holdout], axis=1) / iwd * 100
            # Face Studio's 468-point topology does not provide LSFM registered
            # 68-point correspondences. Its common four-anchor registration is
            # used only for surface comparison, not this landmark metric.
            row = {
                "subject": subject,
                "captureKey": scan_row["capture_key"],
                "view": view,
                "scan": scan_row["scan"],
                "scanUsedAtInference": False,
                "gnm": {
                    "heldOut64LandmarkMeanPercentIwd": float(gnm_lm_err.mean()),
                    "heldOut64LandmarkMedianPercentIwd": float(np.median(gnm_lm_err)),
                    "nasalSurface": surface_error(gnm_sample, scan_sample, nose, iwd),
                    "faceSurface": face_region_surface_error(gnm_sample, scan_sample, scan_landmarks, iwd),
                    "alignedAlarOverInnerCanthal": float(np.linalg.norm(gnm_lm_aligned[31] - gnm_lm_aligned[35]) / np.linalg.norm(gnm_lm_aligned[39] - gnm_lm_aligned[42])),
                    "scanAlarOverInnerCanthal": float(scan_row["ratio"]),
                },
                "faceStudio": {
                    "nasalSurface": surface_error(fs_sample, scan_sample, nose, iwd),
                    "faceSurface": face_region_surface_error(fs_sample, scan_sample, scan_landmarks, iwd),
                    "scanAlarOverInnerCanthal": float(scan_row["ratio"]),
                    "alignedAlarOverInnerCanthal": float(fs_row["measurements"]["alarWidthOverInnerCanthal"]),
                },
                "protocol": "Independent scan used only after prediction for 4-anchor similarity alignment and scan-defined surface mask.",
            }
            row["gnm"]["ratioErrorPercent"] = abs(row["gnm"]["alignedAlarOverInnerCanthal"] / row["gnm"]["scanAlarOverInnerCanthal"] - 1) * 100
            row["faceStudio"]["ratioErrorPercent"] = abs(row["faceStudio"]["alignedAlarOverInnerCanthal"] / row["faceStudio"]["scanAlarOverInnerCanthal"] - 1) * 100
            if corrected_metrics is not None:
                row["gnmBiasCorrected"] = corrected_metrics
            rows.append(row)

    if not rows:
        raise ValueError("No matching fitted GNM subject outputs found")
    subjects = sorted({row["subject"] for row in rows})
    summary = {}
    models = ["gnm", "faceStudio"]
    if any("gnmBiasCorrected" in row for row in rows):
        models.append("gnmBiasCorrected")
    for model in models:
        summary[model] = {}
        for metric in ("nasalSurface", "faceSurface"):
            subject_values = [float(np.mean([
                row[model][metric]["symmetricChamferMeanPercentIwd"]
                for row in rows if row["subject"] == subject and model in row
            ])) for subject in subjects if any(row["subject"] == subject and model in row for row in rows)]
            summary[model][metric] = {
                "meanSubjectErrorPercentIwd": float(np.mean(subject_values)),
                "medianSubjectErrorPercentIwd": float(np.median(subject_values)),
            }
        ratio_values = [float(np.mean([
            row[model]["ratioErrorPercent"] for row in rows
            if row["subject"] == subject and model in row
        ])) for subject in subjects if any(row["subject"] == subject and model in row for row in rows)]
        summary[model]["ratioError"] = {
            "meanSubjectPercent": float(np.mean(ratio_values)),
            "medianSubjectPercent": float(np.median(ratio_values)),
        }
    paired = {}
    rng = np.random.default_rng(81373)
    for metric in ("nasalSurface", "faceSurface", "ratioError"):
        key = "symmetricChamferMeanPercentIwd" if metric != "ratioError" else None
        deltas = []
        for subject in subjects:
            subject_rows = [row for row in rows if row["subject"] == subject]
            if key:
                gnm_score = float(np.mean([row["gnm"][metric][key] for row in subject_rows]))
                fs_score = float(np.mean([row["faceStudio"][metric][key] for row in subject_rows]))
            else:
                gnm_score = float(np.mean([row["gnm"][metric + "Percent"] for row in subject_rows]))
                fs_score = float(np.mean([row["faceStudio"][metric + "Percent"] for row in subject_rows]))
            deltas.append(gnm_score - fs_score)
        delta = np.asarray(deltas, dtype=np.float64)
        boot = rng.choice(delta, size=(20_000, len(delta)), replace=True).mean(axis=1)
        exact = [abs(float(np.mean(delta * np.asarray(signs)))) for signs in itertools.product((-1.0, 1.0), repeat=len(delta))]
        paired[metric] = {
            "gnmMinusFaceStudioMean": float(delta.mean()),
            "subjectDeltas": delta.tolist(),
            "subjectBootstrapCi95": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
            "exactTwoSidedSignFlipP": float(np.mean(np.asarray(exact) >= abs(float(delta.mean())) - 1e-12)),
        }
    if "gnm" in summary:
        summary["gnm"]["heldOut64Landmarks"] = {
            "meanPercentIwd": float(np.mean([row["gnm"]["heldOut64LandmarkMeanPercentIwd"] for row in rows])),
            "ratioErrorMeanPercent": float(np.mean([row["gnm"]["ratioErrorPercent"] for row in rows])),
        }
    if "gnmBiasCorrected" in summary:
        summary["gnmBiasCorrected"]["heldOut64Landmarks"] = {
            "meanPercentIwd": float(np.mean([row["gnmBiasCorrected"]["heldOut64LandmarkMeanPercentIwd"] for row in rows if "gnmBiasCorrected" in row])),
            "ratioErrorMeanPercent": summary["gnmBiasCorrected"]["ratioError"]["meanSubjectPercent"],
        }
    paired = {}
    rng = np.random.default_rng(81374)
    for metric in ("nasalSurface", "faceSurface", "ratioError", "heldOut64LandmarkMeanPercentIwd"):
        if metric == "heldOut64LandmarkMeanPercentIwd":
            key = metric
            candidates = (("gnmBiasCorrected", "gnm"),)
        elif metric == "ratioError":
            key = "ratioErrorPercent"
            candidates = (("gnmBiasCorrected", "gnm"), ("gnmBiasCorrected", "faceStudio"))
        else:
            key = "symmetricChamferMeanPercentIwd"
            candidates = (("gnmBiasCorrected", "gnm"), ("gnmBiasCorrected", "faceStudio"))
        paired[metric] = {}
        for candidate, baseline in candidates:
            if metric == "heldOut64LandmarkMeanPercentIwd":
                value = lambda row, model: row[model][key]
            elif metric == "ratioError":
                value = lambda row, model: row[model][key]
            else:
                value = lambda row, model: row[model][metric][key]
            deltas = []
            for subject in subjects:
                subset = [row for row in rows if row["subject"] == subject and candidate in row and baseline in row]
                deltas.append(float(np.mean([value(row, candidate) - value(row, baseline) for row in subset])))
            delta = np.asarray(deltas, dtype=np.float64)
            boot = rng.choice(delta, size=(20_000, len(delta)), replace=True).mean(axis=1)
            flips = [abs(float(np.mean(delta * np.asarray(signs)))) for signs in itertools.product((-1.0, 1.0), repeat=len(delta))]
            paired[metric][f"{candidate}Minus{baseline}"] = {
                "mean": float(delta.mean()),
                "subjectDeltas": delta.tolist(),
                "subjectBootstrapCi95": [float(v) for v in np.quantile(boot, [0.025, 0.975])],
                "exactTwoSidedSignFlipP": float(np.mean(np.asarray(flips) >= abs(float(delta.mean())) - 1e-12)),
            }
    output = {
        "dataset": "iBUG 3dMDLab real",
        "independentSubjects": len(subjects),
        "scanReferences": len(rows),
        "alignmentAnchors": ANCHOR_IDS.tolist(),
        "officialMetric": False,
        "summary": summary,
        "pairedComparisons": paired,
        "pairedGnmMinusFaceStudio": paired,
        "rows": rows,
        "limitations": [
            "Four independent subjects at most.",
            "Alignment uses four scan-defined landmarks; report is an exploratory diagnostic.",
            "GNM's sparse 68 landmarks use iBUG ordering; the checkout's boundary sequence matches the upstream correction for issue 75. Registration to the LSFM scan points still assumes the shared iBUG ordering.",
            "Face Studio and GNM surfaces differ in topology; face-surface metrics are topology agnostic but not an official benchmark score.",
        ],
    }
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "subjects": subjects, "scanReferences": len(rows), "output": str(output_path)}, indent=2))


if __name__ == "__main__":
    main()
