"""Frozen 3DWF-sensor-trained shape correction transferred to 3dMDLab scans.

No 3dMDLab scan or measurement is used to construct the correction. The
prediction is aligned to a canonical frame estimated from 3DWF training meshes;
registered scans are used only for the existing seven-point score alignment.
The four-person cohort is an exploratory external transfer check.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = DATA / "3dwf-shape-correction-3dmdlab-transfer.json"
MESH_OUT = DATA / "3dwf-shape-correction-3dmdlab-meshes"
sys.path.insert(0, str(ROOT / "research"))

from evaluate_3dwf_nested_sensor_shape_correction import (  # noqa: E402
    ARCHIVE, FACE_TOPOLOGY, MESH_FILE, fold_for, similarity, transform,
)
from evaluate_3dwf_shape_conditioned_sensor_correction import (  # noqa: E402
    fit_predictor, inverse_transform, paired_summary, prepare,
)
from evaluate_3dwf_shape_conditioned_with_tip_correction import (  # noqa: E402
    direct_tip_residual, local_tip_field,
)
from evaluate_3dwf_multiobjective_sensor_shape_correction import (  # noqa: E402
    largest_topology_safe_alpha,
)
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks  # noqa: E402
from score_3dmdlab_face_studio_surface import (  # noqa: E402
    face_region_surface_error, surface_error, uniform_surface, anchors,
)
from score_3dmdlab_surface import read_obj  # noqa: E402

COHORT = DATA / "3dmdlab-real"
BASE_FILE = DATA / "3dmdlab-face-studio-meshes.json"
COMPETITOR_FILE = DATA / "dense-benchmark" / "3dmdlab-face-studio-surface-comparison.json"
CONFIG_FILE = DATA / "3dwf-shape-conditioned-with-tip-correction.json"
TIP_WEIGHT = 1.0
FACE_STABLE_IDS = (33, 133, 362, 263, 61, 291, 152)
SCAN_STABLE_IDS = (36, 39, 42, 45, 48, 54, 8)
SCAN_RATIO_IDS = (31, 35, 39, 42)
NOSE_IDS = (168, 4, 2)
SCAN_NOSE_IDS = (27, 30, 33)


def make_candidate(vertices: np.ndarray, config: dict, examples: dict,
                   training_ids: list[int], faces: np.ndarray) -> tuple[np.ndarray, dict]:
    predictor, _ = fit_predictor(training_ids, examples, float(config["ridge"]))
    aligned_training_anchors = np.stack([anchors(examples[sid]["aligned"], (33, 133, 362, 263, 61))
                                          for sid in training_ids])
    # Same eye-center and left-mouth anchor scheme as 3DWF training.
    target_anchors = np.stack((
        aligned_training_anchors[:, :2].mean(axis=1).mean(axis=0),
        aligned_training_anchors[:, 2:4].mean(axis=1).mean(axis=0),
        aligned_training_anchors[:, 4].mean(axis=0),
    ))
    source_anchors = np.stack((vertices[[33, 133]].mean(axis=0),
                               vertices[[362, 263]].mean(axis=0), vertices[61]))
    sim = similarity(source_anchors, target_anchors)
    aligned = transform(vertices, sim)
    eye_a, eye_b = target_anchors[0], target_anchors[1]
    iod = float(np.linalg.norm(eye_a - eye_b))
    origin = (eye_a + eye_b) * 0.5
    feature = ((aligned - origin) / iod).reshape(-1)
    predicted = predictor(feature) * iod
    correction = inverse_transform(aligned + predicted, sim) - vertices
    surface_alpha, _ = largest_topology_safe_alpha(vertices, correction, 1.0, faces)
    surface_base = vertices + surface_alpha * float(config["strength"]) * correction
    tip_delta = direct_tip_residual(training_ids, examples)
    field = local_tip_field(surface_base, float(config["tipSigmaIod"]))[:, None] * tip_delta[None]
    tip_alpha, topology = largest_topology_safe_alpha(surface_base, field,
                                                       float(config["tipAmplitude"]), faces)
    candidate = surface_base + tip_alpha * field
    return candidate, {"surfaceAlpha": surface_alpha, "tipAlpha": tip_alpha,
                       "topology": topology, "config": config}


def summary_by_subject(rows: list[dict], metric_path: tuple[str, ...], seed: int) -> dict:
    values: dict[int, list[float]] = {}
    for row in rows:
        base, candidate = row["baseline"], row["candidate"]
        for key in metric_path[:-1]:
            base, candidate = base[key], candidate[key]
        values.setdefault(row["subject"], []).append(float(candidate[metric_path[-1]]) - float(base[metric_path[-1]]))
    per_subject = [float(np.mean(values[sid])) for sid in sorted(values)]
    rng = np.random.default_rng(seed)
    draws = rng.choice(per_subject, (50_000, len(per_subject)), replace=True).mean(axis=1)
    return {"meanCandidateMinusBaseline": float(np.mean(per_subject)),
            "ci95BySubject": [float(x) for x in np.quantile(draws, [.025, .975])],
            "independentSubjects": len(per_subject), "improvedSubjects": int(sum(x < 0 for x in per_subject)),
            "perSubjectDeltas": {str(sid): float(np.mean(values[sid])) for sid in sorted(values)}}


def comparison_summary(deltas_by_scan: dict[tuple[int, str], float], seed: int) -> dict:
    subjects = sorted({subject for subject, _ in deltas_by_scan})
    deltas = np.asarray([np.mean([d for (sid, _), d in deltas_by_scan.items() if sid == subject])
                         for subject in subjects], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(deltas, (50_000, len(deltas)), replace=True).mean(axis=1)
    signs = np.asarray([[1 if (mask >> i) & 1 else -1 for i in range(len(deltas))]
                        for mask in range(1 << len(deltas))], dtype=np.float64)
    permuted = np.mean(signs * deltas[None], axis=1)
    return {"meanCandidateMinusComparator": float(deltas.mean()),
            "ci95BySubject": [float(x) for x in np.quantile(draws, [.025, .975])],
            "independentSubjects": len(subjects),
            "subjectsCandidateLower": int(np.sum(deltas < 0)),
            "exactTwoSidedSignFlipP": float(np.mean(np.abs(permuted) >= abs(deltas.mean()) - 1e-12)),
            "perSubjectDeltas": {str(subject): float(delta) for subject, delta in zip(subjects, deltas)}}


def main() -> None:
    dense = json.loads(MESH_FILE.read_text(encoding="utf-8"))
    topology = json.loads(FACE_TOPOLOGY.read_text(encoding="utf-8"))
    faces = np.asarray(topology["rows"][0]["triangles"], dtype=np.int64).reshape(-1, 3)
    records = {int(row["subject"]): {"vertices": np.asarray(row["positionsCm"], dtype=np.float64).reshape(-1, 3)}
               for row in dense["rows"]}
    clouds, marks = {}, {}
    import zipfile
    with zipfile.ZipFile(ARCHIVE) as archive:
        for sid in records:
            clouds[sid] = parse_cloud(archive, sid)
            marks[sid] = parse_landmarks(archive, sid)
    examples = prepare(records, clouds, marks)
    selection = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))["results"][str(TIP_WEIGHT)]["selectedPerOuterFold"]
    manifest = json.loads((COHORT / "input-manifest.json").read_text(encoding="utf-8"))
    base_data = json.loads(BASE_FILE.read_text(encoding="utf-8"))
    base_rows = {int(row["subject"]): row for row in base_data["rows"]}
    competitor_data = json.loads(COMPETITOR_FILE.read_text(encoding="utf-8"))
    competitor_rows = {(int(row["subject"]), row["captureKey"]): row for row in competitor_data["rows"]}
    with (ROOT / "research" / "external" / "itwmm" / "evaluation" / "lsfm_lms_indexes.pkl").open("rb") as stream:
        lsfm_indices = np.asarray(pickle.load(stream), dtype=np.int64)

    MESH_OUT.mkdir(exist_ok=True)
    rows = []
    all_candidate_info = {}
    for subject_row in manifest["rows"]:
        subject = int(subject_row["subject"])
        base_row = base_rows[subject]
        base_vertices = np.asarray(base_row["geometry"]["positionsCm"], dtype=np.float64).reshape(-1, 3)
        base_faces = np.asarray(base_row["geometry"]["triangles"], dtype=np.int64).reshape(-1, 3)
        fold_predictions, fold_info = [], []
        for outer, config in enumerate(selection):
            held_out = {sid for sid in records if fold_for(sid) in (outer, (outer + 1) % 5)}
            train_ids = sorted(set(records) - held_out)
            candidate, info = make_candidate(base_vertices, config, examples, train_ids, base_faces)
            fold_predictions.append(candidate)
            fold_info.append(info)
        averaged = np.mean(np.stack(fold_predictions), axis=0)
        safe_alpha, topology_info = largest_topology_safe_alpha(base_vertices, averaged - base_vertices, 1.0, base_faces)
        candidate_vertices = base_vertices + safe_alpha * (averaged - base_vertices)
        all_candidate_info[subject] = {"foldInfo": fold_info, "ensembleSafeAlpha": safe_alpha,
                                       "ensembleTopology": topology_info,
                                       "inputSha256": base_row["inputSha256"]}
        tri_mesh = trimesh.Trimesh(vertices=candidate_vertices, faces=base_faces, process=False)
        tri_mesh.export(MESH_OUT / f"subject-{subject:02d}.ply")

        ratio_pred = float(np.linalg.norm(candidate_vertices[129] - candidate_vertices[358]) /
                           np.linalg.norm(candidate_vertices[133] - candidate_vertices[362]))
        fs_ratio = float(base_row["measurements"]["alarWidthOverInnerCanthal"])
        for scan_row in subject_row["reference_scans"]:
            scan_path = COHORT / scan_row["scan"]
            scan_vertices = read_obj(scan_path)
            scan_mesh = trimesh.load(scan_path, force="mesh", process=False)
            scan_landmarks = scan_vertices[lsfm_indices]
            scan_stable = anchors(scan_landmarks, SCAN_STABLE_IDS)
            ratio_points = anchors(scan_landmarks, SCAN_RATIO_IDS)
            iwd = float(np.linalg.norm(ratio_points[2] - ratio_points[3]))
            nose_center = ratio_points[:2].mean(axis=0)
            scan_sample = uniform_surface(np.asarray(scan_mesh.vertices), np.asarray(scan_mesh.faces), seed=7182 + subject)
            baseline_aligned = transform(base_vertices, similarity(anchors(base_vertices, FACE_STABLE_IDS), scan_stable))
            candidate_aligned = transform(candidate_vertices, similarity(anchors(candidate_vertices, FACE_STABLE_IDS), scan_stable))
            baseline_sample = uniform_surface(baseline_aligned, base_faces, seed=20261222 + subject)
            candidate_sample = uniform_surface(candidate_aligned, base_faces, seed=20261222 + subject)
            actual_ratio = float(np.linalg.norm(ratio_points[0] - ratio_points[1]) / iwd)
            rows.append({"subject": subject, "captureKey": scan_row["capture_key"],
                         "scanSha256": scan_row["scan_sha256"], "baseline": {
                             "ratio": fs_ratio,
                             "ratioRelativeErrorPercent": abs(fs_ratio - actual_ratio) / actual_ratio * 100,
                             "noseSurface": surface_error(baseline_sample, scan_sample, nose_center, iwd),
                             "faceSurface": face_region_surface_error(baseline_sample, scan_sample, scan_landmarks, iwd),
                         }, "candidate": {
                             "ratio": ratio_pred,
                             "ratioRelativeErrorPercent": abs(ratio_pred - actual_ratio) / actual_ratio * 100,
                             "noseSurface": surface_error(candidate_sample, scan_sample, nose_center, iwd),
                             "faceSurface": face_region_surface_error(candidate_sample, scan_sample, scan_landmarks, iwd),
                         }, "ratioGroundTruth": actual_ratio})

    metric_paths = {"noseSurface": ("noseSurface", "symmetricChamferMeanPercentIwd"),
                    "faceSurface": ("faceSurface", "symmetricChamferMeanPercentIwd"),
                    "ratioRelativeErrorPercent": ("ratioRelativeErrorPercent",)}
    ratio_vs_uv, nose_vs_uv, face_vs_uv = {}, {}, {}
    for row in rows:
        reference = competitor_rows[(row["subject"], row["captureKey"])]
        ratio_vs_uv[(row["subject"], row["captureKey"])] = (
            row["candidate"]["ratioRelativeErrorPercent"] - reference["ratioErrorsPercent"]["UVFaceFusion"])
        nose_vs_uv[(row["subject"], row["captureKey"])] = (
            row["candidate"]["noseSurface"]["symmetricChamferMeanPercentIwd"] -
            reference["surface"]["UVFaceFusion"]["symmetricChamferMeanPercentIwd"])
        face_vs_uv[(row["subject"], row["captureKey"])] = (
            row["candidate"]["faceSurface"]["symmetricChamferMeanPercentIwd"] -
            reference["faceSurface"]["UVFaceFusion"]["symmetricChamferMeanPercentIwd"])

    output = {"dataset": "iBUG 3dMDLab real, registered LSFM scans",
              "independentSubjects": len(base_rows), "scanRows": len(rows),
              "trainingDataset": "3DWF 90-subject 2K Kinect sensor-reference cohort",
              "frozenTipWeight": TIP_WEIGHT,
              "protocol": "Five nested 3DWF fold models, selected settings frozen before external scoring. Their candidate vertices are averaged and passed through a label-free topology gate. Model prediction alignment uses a canonical frame estimated only from 3DWF training meshes. 3dMDLab scans are used only for the existing seven non-nasal alignment points and scoring; no 3dMDLab scan or ratio is used for training or selection.",
              "limitations": ["Only four independent 3dMDLab people; two expression scans per person.",
                             "This is a small external transfer check, not a broad superiority result.",
                             "The correction was trained on low-resolution Kinect sensor references, not high-quality scan residuals.",
                             "Surface metrics are custom nose and central-face Chamfer diagnostics, not official ITWMM scores."],
              "summary": {name: summary_by_subject(rows, path, 20261231 + i)
                          for i, (name, path) in enumerate(metric_paths.items())},
              "competitorComparisons": {
                  "UVFaceFusion": {
                      "ratioAbsoluteRelativeErrorPercent": comparison_summary(ratio_vs_uv, 20261241),
                      "noseSurfaceSymmetricChamferMeanPercentIwd": comparison_summary(nose_vs_uv, 20261242),
                      "centralFaceSurfaceSymmetricChamferMeanPercentIwd": comparison_summary(face_vs_uv, 20261243),
                  }
              },
              "perScan": rows, "candidateMeshes": {str(k): v for k, v in all_candidate_info.items()}}
    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT.relative_to(ROOT)), "summary": output["summary"]}, indent=2))


if __name__ == "__main__":
    main()
