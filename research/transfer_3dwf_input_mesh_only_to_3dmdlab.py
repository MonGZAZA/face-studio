"""Frozen input-mesh-only 3DWF correction transferred to 3dMDLab scans."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = DATA / "3dwf-input-mesh-only-3dmdlab-transfer.json"
MESH_OUT = DATA / "3dwf-input-mesh-only-3dmdlab-meshes"
COHORT = DATA / "3dmdlab-real"
BASE_FILE = DATA / "3dmdlab-face-studio-meshes.json"
COMPETITOR_FILE = DATA / "dense-benchmark" / "3dmdlab-face-studio-surface-comparison.json"
CONFIG_FILE = DATA / "3dwf-input-mesh-only-shape-conditioned-correction.json"
sys.path.insert(0, str(ROOT / "research"))

from evaluate_3dwf_nested_sensor_shape_correction import (  # noqa: E402
    ARCHIVE, FACE_TOPOLOGY, fold_for,
)
from evaluate_3dwf_input_mesh_only_shape_conditioned_correction import (  # noqa: E402
    MESH_FILE, canonical_frame, fit_tip_predictor, prepare_photo_only, tip_field,
)
from evaluate_3dwf_shape_conditioned_sensor_correction import (  # noqa: E402
    fit_predictor, paired_summary,
)
from evaluate_3dwf_multiobjective_sensor_shape_correction import (  # noqa: E402
    largest_topology_safe_alpha,
)
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks  # noqa: E402
from score_3dmdlab_face_studio_surface import (  # noqa: E402
    anchors, face_region_surface_error, surface_error, uniform_surface,
)
from score_3dmdlab_surface import read_obj, transform_mesh  # noqa: E402

FACE_STABLE_IDS = (33, 133, 362, 263, 61, 291, 152)
SCAN_STABLE_IDS = (36, 39, 42, 45, 48, 54, 8)
SCAN_RATIO_IDS = (31, 35, 39, 42)


def candidate_from_fold(vertices: np.ndarray, config: dict, train_ids: list[int],
                        examples: dict, faces: np.ndarray) -> tuple[np.ndarray, dict]:
    surface_model = fit_predictor(train_ids, examples, float(config["ridge"]))[0]
    tip_model = fit_tip_predictor(train_ids, examples, float(config["ridge"]))
    feature, basis, iod = canonical_frame(vertices)
    surface_pred = surface_model(feature)
    tip_pred = tip_model(feature)
    surface_delta = (surface_pred * iod) @ basis.T
    safe_surface, surface_quality = largest_topology_safe_alpha(vertices, surface_delta, 1.0, faces)
    base = vertices + safe_surface * float(config["strength"]) * surface_delta
    tip_delta = (tip_pred * iod) @ basis.T
    field = tip_field(base, float(config["tipSigmaIod"]))[:, None] * tip_delta[None]
    safe_tip, tip_quality = largest_topology_safe_alpha(base, field, float(config["tipAmplitude"]), faces)
    return base + safe_tip * field, {"config": config, "surfaceSafeAlpha": safe_surface,
                                    "tipSafeAlpha": safe_tip, "surfaceQuality": surface_quality,
                                    "tipQuality": tip_quality}


def compare_by_subject(deltas: dict[tuple[int, str], float], seed: int) -> dict:
    subjects = sorted({subject for subject, _ in deltas})
    means = np.asarray([np.mean([v for (sid, _), v in deltas.items() if sid == subject])
                        for subject in subjects], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(means, (50_000, len(means)), replace=True).mean(axis=1)
    sign_matrix = np.asarray([[1 if mask & (1 << i) else -1 for i in range(len(means))]
                              for mask in range(1 << len(means))])
    null_means = (sign_matrix * means[None]).mean(axis=1)
    return {"meanCandidateMinusComparator": float(means.mean()),
            "ci95BySubject": [float(x) for x in np.quantile(draws, [.025, .975])],
            "independentSubjects": len(subjects), "subjectsCandidateLower": int((means < 0).sum()),
            "exactTwoSidedSignFlipP": float(np.mean(np.abs(null_means) >= abs(means.mean()) - 1e-12)),
            "perSubjectDeltas": {str(s): float(v) for s, v in zip(subjects, means)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh-file", type=Path, default=MESH_FILE,
                        help="3DWF mesh cohort used to train the frozen corrector")
    parser.add_argument("--config", type=Path, default=CONFIG_FILE,
                        help="nested 3DWF model-selection JSON for this mesh cohort")
    parser.add_argument("--output", type=Path, default=OUT,
                        help="external 3dMDLab score JSON path")
    parser.add_argument("--mesh-dir", type=Path, default=MESH_OUT,
                        help="directory for predicted PLY meshes")
    args = parser.parse_args()
    dense = json.loads(args.mesh_file.read_text(encoding="utf-8"))
    topo = json.loads(FACE_TOPOLOGY.read_text(encoding="utf-8"))
    faces = np.asarray(topo["rows"][0]["triangles"], dtype=np.int64).reshape(-1, 3)
    records = {int(row["subject"]): {"vertices": np.asarray(row["positionsCm"], dtype=np.float64).reshape(-1, 3)}
               for row in dense["rows"]}
    clouds, landmarks = {}, {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for sid in records:
            clouds[sid], landmarks[sid] = parse_cloud(archive, sid), parse_landmarks(archive, sid)
    examples = prepare_photo_only(records, clouds, landmarks)
    config_data = json.loads(args.config.read_text(encoding="utf-8"))
    selected = [row["selected"] for row in config_data["outerFolds"]]

    manifest = json.loads((COHORT / "input-manifest.json").read_text(encoding="utf-8"))
    base_data = json.loads(BASE_FILE.read_text(encoding="utf-8"))
    base_by_id = {int(row["subject"]): row for row in base_data["rows"]}
    comp_data = json.loads(COMPETITOR_FILE.read_text(encoding="utf-8"))
    comp_by_key = {(int(row["subject"]), row["captureKey"]): row for row in comp_data["rows"]}
    with (ROOT / "research" / "external" / "itwmm" / "evaluation" / "lsfm_lms_indexes.pkl").open("rb") as stream:
        lsfm = np.asarray(pickle.load(stream), dtype=np.int64)

    args.mesh_dir.mkdir(parents=True, exist_ok=True)
    result_rows, mesh_info = [], {}
    for subj in manifest["rows"]:
        sid = int(subj["subject"])
        base_row = base_by_id[sid]
        vertices = np.asarray(base_row["geometry"]["positionsCm"], dtype=np.float64).reshape(-1, 3)
        model_faces = np.asarray(base_row["geometry"]["triangles"], dtype=np.int64).reshape(-1, 3)
        fold_meshes, fold_info = [], []
        for outer, config in enumerate(selected):
            train_ids = sorted(s for s in records if fold_for(s) != outer)
            out_vertices, info = candidate_from_fold(vertices, config, train_ids, examples, model_faces)
            fold_meshes.append(out_vertices)
            fold_info.append(info)
        average = np.mean(np.stack(fold_meshes), axis=0)
        final_alpha, final_topology = largest_topology_safe_alpha(vertices, average - vertices, 1.0, model_faces)
        candidate = vertices + final_alpha * (average - vertices)
        mesh_info[str(sid)] = {"folds": fold_info, "ensembleSafeAlpha": final_alpha,
                               "ensembleTopology": final_topology,
                               "inputSha256": base_row["inputSha256"]}
        trimesh.Trimesh(vertices=candidate, faces=model_faces, process=False).export(args.mesh_dir / f"subject-{sid:02d}.ply")
        fs_ratio = float(base_row["measurements"]["alarWidthOverInnerCanthal"])
        candidate_ratio = float(np.linalg.norm(candidate[129] - candidate[358]) /
                                np.linalg.norm(candidate[133] - candidate[362]))
        for scan_row in subj["reference_scans"]:
            scan = read_obj(COHORT / scan_row["scan"])
            scan_mesh = trimesh.load(COHORT / scan_row["scan"], force="mesh", process=False)
            lm = scan[lsfm]
            stable = anchors(lm, SCAN_STABLE_IDS)
            ratio_anchors = anchors(lm, SCAN_RATIO_IDS)
            iwd = float(np.linalg.norm(ratio_anchors[2] - ratio_anchors[3]))
            actual_ratio = float(np.linalg.norm(ratio_anchors[0] - ratio_anchors[1]) / iwd)
            nose = ratio_anchors[:2].mean(axis=0)
            scan_sample = uniform_surface(np.asarray(scan_mesh.vertices), np.asarray(scan_mesh.faces), seed=7182 + sid)
            fs_aligned = transform_mesh(vertices, anchors(vertices, FACE_STABLE_IDS), stable)
            candidate_aligned = transform_mesh(candidate, anchors(candidate, FACE_STABLE_IDS), stable)
            fs_sample = uniform_surface(fs_aligned, model_faces, seed=20261222 + sid)
            candidate_sample = uniform_surface(candidate_aligned, model_faces, seed=20261222 + sid)
            result_rows.append({"subject": sid, "captureKey": scan_row["capture_key"],
                "baseline": {"ratio": fs_ratio, "ratioErrorPercent": abs(fs_ratio - actual_ratio) / actual_ratio * 100,
                    "noseSurface": surface_error(fs_sample, scan_sample, nose, iwd),
                    "faceSurface": face_region_surface_error(fs_sample, scan_sample, lm, iwd)},
                "candidate": {"ratio": candidate_ratio,
                    "ratioErrorPercent": abs(candidate_ratio - actual_ratio) / actual_ratio * 100,
                    "noseSurface": surface_error(candidate_sample, scan_sample, nose, iwd),
                    "faceSurface": face_region_surface_error(candidate_sample, scan_sample, lm, iwd)},
                "ratioGroundTruth": actual_ratio})

    ratio_vs_fs, nose_vs_fs, face_vs_fs = {}, {}, {}
    ratio_vs_uv, nose_vs_uv, face_vs_uv = {}, {}, {}
    for row in result_rows:
        cmp = comp_by_key[(row["subject"], row["captureKey"])]
        key = (row["subject"], row["captureKey"])
        ratio_vs_fs[key] = row["candidate"]["ratioErrorPercent"] - row["baseline"]["ratioErrorPercent"]
        nose_vs_fs[key] = (row["candidate"]["noseSurface"]["symmetricChamferMeanPercentIwd"] -
                           row["baseline"]["noseSurface"]["symmetricChamferMeanPercentIwd"])
        face_vs_fs[key] = (row["candidate"]["faceSurface"]["symmetricChamferMeanPercentIwd"] -
                           row["baseline"]["faceSurface"]["symmetricChamferMeanPercentIwd"])
        ratio_vs_uv[key] = row["candidate"]["ratioErrorPercent"] - cmp["ratioErrorsPercent"]["UVFaceFusion"]
        nose_vs_uv[key] = (row["candidate"]["noseSurface"]["symmetricChamferMeanPercentIwd"] -
                           cmp["surface"]["UVFaceFusion"]["symmetricChamferMeanPercentIwd"])
        face_vs_uv[key] = (row["candidate"]["faceSurface"]["symmetricChamferMeanPercentIwd"] -
                           cmp["faceSurface"]["UVFaceFusion"]["symmetricChamferMeanPercentIwd"])
    output = {"dataset": "iBUG 3dMDLab real, registered LSFM scans", "independentSubjects": len(base_by_id),
        "scanRows": len(result_rows), "trainingDataset": "3DWF paired RGB and low-resolution Kinect 2K point clouds",
        "protocol": "Five nested subject-fold input-mesh-only models from 3DWF; selected model settings frozen before external scoring. Each prediction uses only its Face Studio mesh to compute shape features and deformation. Registered scans are used only for seven non-nasal benchmark alignment points and scoring. UVFaceFusion comparisons use the existing same-scan results.",
        "limitations": ["Only four independent people and eight expression scans.",
            "3DWF correction targets are low-resolution sensor references, not Faro scans.",
            "Surface scores are custom local and central-face Chamfer diagnostics, not official ITWMM metrics.",
            "An exact sign-flip test with four subjects has coarse p-value resolution; report effects as exploratory."],
        "meanMetrics": {key: {"baseline": float(np.mean([r["baseline"][key] if key == "ratioErrorPercent" else r["baseline"][key]["symmetricChamferMeanPercentIwd"] for r in result_rows])),
                            "candidate": float(np.mean([r["candidate"][key] if key == "ratioErrorPercent" else r["candidate"][key]["symmetricChamferMeanPercentIwd"] for r in result_rows]))}
                        for key in ("ratioErrorPercent", "noseSurface", "faceSurface")},
        "candidateMinusUVFaceFusion": {
            "ratioErrorPercent": compare_by_subject(ratio_vs_uv, 20261251),
            "noseSurfaceSymmetricChamferMeanPercentIwd": compare_by_subject(nose_vs_uv, 20261252),
            "centralFaceSurfaceSymmetricChamferMeanPercentIwd": compare_by_subject(face_vs_uv, 20261253)},
        "candidateMinusFaceStudio": {
            "ratioErrorPercent": compare_by_subject(ratio_vs_fs, 20261254),
            "noseSurfaceSymmetricChamferMeanPercentIwd": compare_by_subject(nose_vs_fs, 20261255),
            "centralFaceSurfaceSymmetricChamferMeanPercentIwd": compare_by_subject(face_vs_fs, 20261256)},
        "perScan": result_rows, "candidateMeshes": mesh_info}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "inputMeshFile": str(args.mesh_file),
        "meanMetrics": output["meanMetrics"],
        "candidateMinusUVFaceFusion": output["candidateMinusUVFaceFusion"]}, indent=2))


if __name__ == "__main__":
    main()
