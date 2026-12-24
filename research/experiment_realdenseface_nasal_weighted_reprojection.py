"""Train-selected nasal weighting for calibrated dense multi-view mesh fitting.

The per-subject optimizer uses only image-derived dense UV evidence at inference.
Scan meshes are used to select hyperparameters on the official training split and
to score the untouched official validation split.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from score_realdenseface_calibrated_uv_triangulation import (
    DATA, TRAIN_REFERENCES, VALID_REFERENCES, CAMERAS_PATH, TRAIN_UV, VALID_UV,
    TARGETS_PATH, template_uvs,
)
from score_realdenseface_dense_surface_shape_cues import dense_shape, canonical_fs
from score_realdenseface_dense_uv_correction import measurements, write_ply
from score_realdenseface_shape_correction_surface import similarity_transform
from score_realdenseface_visibility_smooth_refinement import (
    graph_laplacian, prepare_subject, fit_mesh,
)
from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply

OUT = DATA / "realdenseface-nasal-weighted-reprojection.json"
OUT_DIR = DATA / "realdenseface-nasal-weighted-reprojection-meshes"
NOSE_SEEDS = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327], dtype=int)
PRIOR_GRID = (.1, 1., 10., 100.)
SMOOTH_GRID = (0., .1, 1.)
REGION_WEIGHTS = (0., 1., 3., 9.)


def nasal_mask(faces: np.ndarray, vertices: int = 468) -> np.ndarray:
    """Four fixed topological rings around bridge, tip, subnasale and alar seeds."""
    adjacency = [set() for _ in range(vertices)]
    for tri in faces:
        a, b, c = map(int, tri)
        adjacency[a].update((b, c)); adjacency[b].update((a, c)); adjacency[c].update((a, b))
    values = np.zeros(vertices, dtype=np.float64)
    frontier = set(map(int, NOSE_SEEDS)); visited = set(frontier)
    for ring, weight in enumerate((1., .75, .5, .25)):
        for v in frontier: values[v] = weight
        nxt = {n for v in frontier for n in adjacency[v]} - visited
        visited |= nxt; frontier = nxt
    return values


def subject_scores(pred_cm: np.ndarray, row: dict, nose_ids: np.ndarray) -> dict:
    anchors = np.asarray(row["referencePointsWorld"], dtype=np.float64)
    target = np.asarray(row["targetPositionsCm"], dtype=np.float64).reshape(468, 3) * 10.
    pred = np.asarray(pred_cm, dtype=np.float64).reshape(468, 3) * 10.
    pr, ps, pt = similarity_transform(pred[ANCHORS], anchors)
    tr, ts, tt = similarity_transform(target[ANCHORS], anchors)
    pred_world, target_world = ps * pred @ pr + pt, ts * target @ tr + tt
    error = np.linalg.norm(pred_world - target_world, axis=1)
    pm, tm = measurements(pred_world / 10.), measurements(target_world / 10.)
    ratio_p = pm["alarWidthCm"] / max(pm["innerCanthalDistanceCm"], 1e-9)
    ratio_t = tm["alarWidthCm"] / max(tm["innerCanthalDistanceCm"], 1e-9)
    out = {"wholeVertexMeanMm": float(error.mean()),
           "nose12VertexMeanMm": float(error[nose_ids].mean()),
           "widthRatioApePercent": float(abs(ratio_p / ratio_t - 1) * 100)}
    for metric, key in (("alarWidthCm", "alarWidthApePercent"),
                        ("noseLengthCm", "noseLengthApePercent"),
                        ("nasalHeightCm", "nasalHeightApePercent")):
        out[key] = float(abs(pm[metric] / max(tm[metric], 1e-9) - 1) * 100)
    return out


ANCHORS = np.asarray([129, 358, 133, 362], dtype=int)
NOSE_SCORE_IDS = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327], dtype=int)
SCORE_KEYS = ("wholeVertexMeanMm", "nose12VertexMeanMm", "widthRatioApePercent",
              "noseLengthApePercent", "nasalHeightApePercent")


def aggregate(rows: list[dict]) -> dict:
    return {key: float(np.mean([r[key] for r in rows])) for key in SCORE_KEYS}


def joint_score(candidate: dict, baseline: dict) -> float:
    """Equal-weight geometric mean of five candidate/baseline errors; lower is better."""
    ratios = [max(candidate[k], 1e-9) / max(baseline[k], 1e-9) for k in SCORE_KEYS]
    return float(np.mean(np.log(ratios)))


def bootstrap_delta(candidate: list[dict], baseline: list[dict], key: str,
                    seed: int = 2719, samples: int = 50_000) -> dict:
    a = np.asarray([r[key] for r in candidate]); b = np.asarray([r[key] for r in baseline])
    delta = a - b
    rng = np.random.default_rng(seed)
    boot = delta[rng.integers(len(delta), size=(samples, len(delta)))].mean(axis=1)
    return {"meanDelta": float(delta.mean()), "ci95": [float(x) for x in np.quantile(boot, [.025, .975])]}


def main() -> None:
    target_data = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))
    train_rows = target_data["datasets"]["train"]["rows"]
    val_rows = target_data["datasets"]["validation"]["rows"]
    train_refs = json.loads(TRAIN_REFERENCES.read_text(encoding="utf-8"))["subjects"]
    val_refs = json.loads(VALID_REFERENCES.read_text(encoding="utf-8"))["subjects"]
    cameras = json.loads(CAMERAS_PATH.read_text(encoding="utf-8"))
    uv_targets, faces = template_uvs()
    laplacian = graph_laplacian(faces)
    nasal = nasal_mask(faces)
    train = [prepare_subject(r, train_refs, cameras, TRAIN_UV, uv_targets) for r in train_rows]
    val = [prepare_subject(r, val_refs, cameras, VALID_UV, uv_targets) for r in val_rows]

    train_baselines = [subject_scores(item["row"]["positionsCm"], item["row"], NOSE_SCORE_IDS) for item in train]
    configs = []
    for prior in PRIOR_GRID:
        for smooth in SMOOTH_GRID:
            for weight in REGION_WEIGHTS:
                scores = []
                for item in train:
                    mesh, _ = fit_mesh(item, laplacian, prior, smooth,
                                       region_weight=weight, region_mask=nasal)
                    scores.append(subject_scores(mesh / 10., item["row"], NOSE_SCORE_IDS))
                summary = aggregate(scores)
                configs.append({"priorStrength": prior, "smoothStrength": smooth,
                                "nasalObservationWeight": weight, "trainMean": summary,
                                "jointLogErrorRatioVsRaw": joint_score(summary, aggregate(train_baselines))})
    selected = min(configs, key=lambda r: r["jointLogErrorRatioVsRaw"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    validation_rows, candidate_rows, uv_rows = [], [], []
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    fs_template, _ = canonical_fs()
    face_ids, bary, _ = project_template(fs_template, uv_template, uv_faces)
    uv_root = DATA / "dense-benchmark" / "uvfacefusion" / "realdenseface-av256-validation-all" / "subjects"
    for item in val:
        row = item["row"]
        raw = subject_scores(row["positionsCm"], row, NOSE_SCORE_IDS)
        mesh, diag = fit_mesh(item, laplacian, selected["priorStrength"], selected["smoothStrength"],
                              region_weight=selected["nasalObservationWeight"], region_mask=nasal)
        refined = subject_scores(mesh / 10., row, NOSE_SCORE_IDS)
        uv_mesh = dense_shape(int(row["subject"]), uv_root, face_ids, bary,
                              np.asarray(row["positionsCm"], dtype=float).reshape(468, 3), uv_faces)
        uv = subject_scores(uv_mesh, row, NOSE_SCORE_IDS)
        ply = OUT_DIR / f"subject-{int(row['subject']):03d}.ply"
        write_ply(ply, mesh / 10., faces)
        validation_rows.append({"subject": int(row["subject"]), "rawFaceStudio": raw,
                                "nasalWeightedRefinement": refined, "uvFaceFusionMapped": uv,
                                "diagnostics": diag, "meshPly": str(ply.relative_to(DATA))})
        candidate_rows.append(refined); uv_rows.append(uv)

    raw_rows = [r["rawFaceStudio"] for r in validation_rows]
    uv_base = aggregate(uv_rows)
    refined_base = aggregate(candidate_rows)
    results = {"dataset": "RealDenseFace-Ava256", "trainSubjects": len(train_rows),
               "validationSubjects": len(val_rows),
               "protocol": "All 48 hyperparameter settings selected using only the 232 official training subjects. Validation subjects were scored once after freezing the selected setting. Scan anchors are used for the predeclared fixed-anchor scoring alignment, not the predicted mesh fitting. No ICP.",
               "objective": "minimize the equal-weight mean log ratio to raw Face Studio across whole vertex error, 12 nose vertices, width/IWD APE, nose-length APE and nasal-height APE",
               "selected": selected, "candidateSettings": configs,
               "validationMean": {"rawFaceStudio": aggregate(raw_rows),
                                  "nasalWeightedRefinement": refined_base,
                                  "uvFaceFusionMapped": uv_base},
               "pairedDeltaVsRaw": {key: bootstrap_delta(candidate_rows, raw_rows, key) for key in SCORE_KEYS},
               "pairedDeltaVsUVFaceFusion": {key: bootstrap_delta(candidate_rows, uv_rows, key) for key in SCORE_KEYS},
               "rows": validation_rows}
    OUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: results[k] for k in ("dataset", "trainSubjects", "validationSubjects", "selected",
                  "validationMean", "pairedDeltaVsRaw", "pairedDeltaVsUVFaceFusion")}, indent=2))


if __name__ == "__main__":
    main()
