"""Select nasal-weighted two-view dense reprojection settings on RealDenseFace."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from score_realdenseface_calibrated_uv_triangulation import (
    DATA, TRAIN_REFERENCES, VALID_REFERENCES, CAMERAS_PATH, TARGETS_PATH,
    inverse_map_subject, template_uvs, triangulate, align_similarity,
)
from score_realdenseface_dense_surface_shape_cues import dense_shape, canonical_fs
from score_realdenseface_visibility_smooth_refinement import graph_laplacian, fit_mesh
from experiment_realdenseface_nasal_weighted_reprojection import (
    nasal_mask, subject_scores, aggregate, joint_score, bootstrap_delta,
    NOSE_SCORE_IDS, SCORE_KEYS, PRIOR_GRID, SMOOTH_GRID, REGION_WEIGHTS,
)
from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from score_realdenseface_dense_uv_correction import write_ply

OUT = DATA / "realdenseface-two-view-nasal-reprojection.json"
OUT_DIR = DATA / "realdenseface-two-view-nasal-reprojection-meshes"
SELECTED_ORIGINAL_VIEWS = (0, 4)
UV_CUTOFF = .006


def prepare_subject(row: dict, refs: dict, cameras: dict, uv_root: Path,
                    uv_targets: np.ndarray) -> dict:
    subject = int(row["subject"])
    ref = dict(refs[str(subject)])
    all_ids = ref.get("camera_ids")
    if all_ids is None:
        all_ids = [entry["camera_id"] for entry in ref["camera_views"]]
    ref["camera_views"] = None
    ref["camera_ids"] = [all_ids[i] for i in SELECTED_ORIGINAL_VIEWS]
    observations, projections, distances = inverse_map_subject(
        subject, {str(subject): ref}, cameras, uv_root, uv_targets)
    triangulated, support, _ = triangulate(observations, projections, distances, UV_CUTOFF, 16.)
    stable = np.isfinite(triangulated).all(axis=1) & (support >= 2)
    if stable.sum() < 100:
        raise RuntimeError(f"Subject {subject}: insufficient stable two-view triangulation")
    raw_mm = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3) * 10.
    prior = align_similarity(raw_mm, triangulated[stable], ids=np.flatnonzero(stable))
    return {"row": row, "observations": observations, "projections": projections,
            "distances": distances, "prior": prior, "stable": stable,
            "support": support, "triangulated": triangulated}


def load_split(target_rows: list[dict], reference_path: Path, camera_data: dict,
               uv_root: Path, uv_targets: np.ndarray) -> list[dict]:
    refs = json.loads(reference_path.read_text(encoding="utf-8"))["subjects"]
    return [prepare_subject(row, refs, camera_data, uv_root, uv_targets) for row in target_rows]


def main() -> None:
    target_data = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))
    train_rows = target_data["datasets"]["train"]["rows"]
    val_rows = target_data["datasets"]["validation"]["rows"]
    camera_data = json.loads(CAMERAS_PATH.read_text(encoding="utf-8"))
    uv_targets, faces = template_uvs()
    train = load_split(train_rows, TRAIN_REFERENCES, camera_data,
                       DATA / "dense-benchmark/uvfacefusion/realdenseface-two-view-train-all/subjects", uv_targets)
    val = load_split(val_rows, VALID_REFERENCES, camera_data,
                     DATA / "dense-benchmark/uvfacefusion/realdenseface-two-view-validation-all/subjects", uv_targets)
    laplacian, nasal = graph_laplacian(faces), nasal_mask(faces)

    train_baselines = [subject_scores(item["row"]["positionsCm"], item["row"], NOSE_SCORE_IDS) for item in train]
    train_base = aggregate(train_baselines)
    configs = []
    for prior in PRIOR_GRID:
        for smooth in SMOOTH_GRID:
            for weight in REGION_WEIGHTS:
                per_subject = []
                for item in train:
                    mesh, _ = fit_mesh(item, laplacian, prior, smooth,
                                       region_weight=weight, region_mask=nasal)
                    per_subject.append(subject_scores(mesh / 10., item["row"], NOSE_SCORE_IDS))
                summary = aggregate(per_subject)
                configs.append({"priorStrength": prior, "smoothStrength": smooth,
                                "nasalObservationWeight": weight, "trainMean": summary,
                                "jointLogErrorRatioVsRaw": joint_score(summary, train_base)})
    selected = min(configs, key=lambda x: x["jointLogErrorRatioVsRaw"])

    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    fs_template, _ = canonical_fs()
    face_ids, bary, mapping_distance = project_template(fs_template, uv_template, uv_faces)
    uv_root = DATA / "dense-benchmark/uvfacefusion/realdenseface-two-view-validation-all/subjects"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, candidate, raw, uv = [], [], [], []
    for item in val:
        row = item["row"]
        raw_score = subject_scores(row["positionsCm"], row, NOSE_SCORE_IDS)
        mesh, diagnostics = fit_mesh(item, laplacian, selected["priorStrength"], selected["smoothStrength"],
                                     region_weight=selected["nasalObservationWeight"], region_mask=nasal)
        candidate_score = subject_scores(mesh / 10., row, NOSE_SCORE_IDS)
        uv_mesh = dense_shape(int(row["subject"]), uv_root, face_ids, bary,
                              np.asarray(row["positionsCm"], dtype=float).reshape(468, 3), uv_faces)
        uv_score = subject_scores(uv_mesh, row, NOSE_SCORE_IDS)
        path = OUT_DIR / f"subject-{int(row['subject']):03d}.ply"
        write_ply(path, mesh / 10., faces)
        rows.append({"subject": int(row["subject"]), "rawFaceStudio": raw_score,
                     "twoViewRefinement": candidate_score, "uvFaceFusionMapped": uv_score,
                     "refinementDiagnostics": diagnostics,
                     "meshPly": str(path.relative_to(DATA)), "originalInputViews": list(SELECTED_ORIGINAL_VIEWS)})
        raw.append(raw_score); candidate.append(candidate_score); uv.append(uv_score)
    result = {"dataset": "RealDenseFace-Ava256 fixed two-view validation",
              "trainSubjects": len(train_rows), "validationSubjects": len(val_rows),
              "protocol": "Two original input views (0 and 4) only. All 48 settings selected on the 232 training scans using the five-component joint objective. The 11 validation scans were not used for selection. Official calibrated cameras are used in this controlled two-view experiment; no ICP.",
              "objective": "equal-weight mean log error ratio versus raw Face Studio over whole vertex error, 12 nose vertices, width/IWD APE, nose-length APE, nasal-height APE",
              "mappingDistanceCanonicalUnits": {"mean": float(mapping_distance.mean()), "p95": float(np.quantile(mapping_distance, .95))},
              "selected": selected, "candidateSettings": configs,
              "validationMean": {"rawFaceStudio": aggregate(raw), "twoViewRefinement": aggregate(candidate),
                                 "uvFaceFusionMapped": aggregate(uv)},
              "pairedDeltaVsRaw": {key: bootstrap_delta(candidate, raw, key) for key in SCORE_KEYS},
              "pairedDeltaVsUVFaceFusion": {key: bootstrap_delta(candidate, uv, key) for key in SCORE_KEYS},
              "rows": rows}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("trainSubjects", "validationSubjects", "selected",
                  "validationMean", "pairedDeltaVsRaw", "pairedDeltaVsUVFaceFusion")}, indent=2))


if __name__ == "__main__":
    main()
