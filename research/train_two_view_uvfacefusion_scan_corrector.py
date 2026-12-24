"""Train an equally supervised low-capacity corrector on matched UVFaceFusion meshes.

The correction sees the mapped two-view UVFaceFusion mesh and Face Studio's
two-view mesh. It uses the same 232 scan-training subjects, nested fold
structure, per-vertex ridge family, topology guard and selection metric as the
existing UV-cue corrector, then evaluates once on the same 11 validation
subjects.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TRAIN_FUSION = DATA / "dense-benchmark" / "uvfacefusion" / "realdenseface-two-view-0-4-fusion-train" / "report.json"
VALID_FUSION = DATA / "dense-benchmark" / "uvfacefusion" / "realdenseface-two-view-0-4-fusion-validation" / "report.json"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
OUT = DATA / "uvfacefusion-two-view-scan-corrector-comparison.json"
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
NOSE = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327], dtype=np.int64)

from benchmark_uv_surface_projection import canonical_fs, project_template  # noqa: E402
from dense_ply_io import read_ply  # noqa: E402
from experiment_uvfacefusion_three_view_vertex_corrector import (  # noqa: E402
    fit, fold, predict, topology_safe_scale,
)
from score_3dmdlab_surface import transform_mesh  # noqa: E402
from score_realdenseface_anchor_corrected_shape import corrected_target  # noqa: E402
from score_realdenseface_shape_correction_surface import similarity_transform  # noqa: E402


def mapped_meshes(rows: list[dict], fusion_report: dict, face_ids: np.ndarray,
                  bary: np.ndarray, uv_faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fusion_by = {int(row["subject"]): row for row in fusion_report["rows"]}
    if set(fusion_by) != {int(row["subject"]) for row in rows}:
        raise ValueError("Cached UVFaceFusion output does not match the scan target cohort")
    source, mapped = [], []
    stable = np.asarray([33, 133, 362, 263, 61, 291, 152], dtype=np.int64)
    for row in rows:
        sid = int(row["subject"])
        base = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3)
        path = ROOT / fusion_by[sid]["mesh"]
        vertices, faces = read_ply(path)
        if not np.array_equal(faces, uv_faces):
            raise ValueError(f"UVFaceFusion topology mismatch for subject {sid}")
        points = np.einsum("ij,ijk->ik", bary, vertices[faces[face_ids]])
        points = transform_mesh(points, points[stable], base[stable])
        source.append(base)
        mapped.append(points)
    return np.asarray(source), np.asarray(mapped)


def make_features(source: np.ndarray, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = (source[133] + source[362]) / 2
    iod = max(float(np.linalg.norm(source[133] - source[362])), 1e-8)
    base = (source - center) / iod
    residual = (uv - source) / iod
    return np.concatenate((base, residual), axis=1), np.asarray(iod)


def objective(raw: np.ndarray, corrected: np.ndarray, target: np.ndarray,
              rows: list[dict]) -> float:
    # Use the existing candidate's scan-anchor training objective, with the
    # raw UV mesh as the comparison baseline for normalization.
    from experiment_uvfacefusion_three_view_vertex_corrector import aligned_for_score

    raw_eval, target_eval = aligned_for_score(raw, raw, target, rows)
    corrected_eval, _ = aligned_for_score(corrected, raw, target, rows)
    whole_raw = np.linalg.norm(raw_eval - target_eval, axis=2).mean(axis=1)
    whole = np.linalg.norm(corrected_eval - target_eval, axis=2).mean(axis=1)
    nose_raw = np.linalg.norm(raw_eval[:, NOSE] - target_eval[:, NOSE], axis=2).mean(axis=1)
    nose = np.linalg.norm(corrected_eval[:, NOSE] - target_eval[:, NOSE], axis=2).mean(axis=1)
    ratio = lambda p: np.linalg.norm(p[:, 129] - p[:, 358], axis=1) / np.maximum(
        np.linalg.norm(p[:, 133] - p[:, 362], axis=1), 1e-8)
    reference = np.asarray([float(row["referenceRatio"]) for row in rows])
    raw_ratio = np.abs(ratio(raw_eval) / reference - 1.0)
    candidate_ratio = np.abs(ratio(corrected_eval) / reference - 1.0)
    return float(np.mean([np.mean(whole / np.maximum(whole_raw, 1e-8)),
                          np.mean(nose / np.maximum(nose_raw, 1e-8)),
                          np.mean(candidate_ratio / np.maximum(raw_ratio, 1e-8))]))


def score_summary(raw: np.ndarray, candidate: np.ndarray, target: np.ndarray,
                  rows: list[dict]) -> dict:
    from experiment_uvfacefusion_three_view_vertex_corrector import score

    raw_result = score(raw, raw, target, rows)
    result = score(raw, candidate, target, rows)
    return {"rawUVFaceFusion": raw_result["whole468MaeMm"]["baseline"],
            "candidate": result["whole468MaeMm"]["candidate"],
            "nose12MaeMm": result["nose12MaeMm"],
            "ratioMapePercent": result["ratioMapePercent"],
            "nasalDimensionMaeMm": result["nasalDimensionMaeMm"]["candidate"]}


def main() -> None:
    data = json.loads(TARGETS.read_text(encoding="utf-8"))
    train_rows, val_rows = data["datasets"]["train"]["rows"], data["datasets"]["validation"]["rows"]
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    fs_template, fs_faces = canonical_fs()
    face_ids, bary, _ = project_template(fs_template, uv_template, uv_faces)
    train_source, train_uv = mapped_meshes(
        train_rows, json.loads(TRAIN_FUSION.read_text(encoding="utf-8")), face_ids, bary, uv_faces)
    val_source, val_uv = mapped_meshes(
        val_rows, json.loads(VALID_FUSION.read_text(encoding="utf-8")), face_ids, bary, uv_faces)
    train_target = np.asarray([corrected_target(row).reshape(468, 3) for row in train_rows])
    val_target = np.asarray([corrected_target(row).reshape(468, 3) for row in val_rows])
    train_features, train_iod = zip(*(make_features(s, u) for s, u in zip(train_source, train_uv, strict=True)))
    val_features, val_iod = zip(*(make_features(s, u) for s, u in zip(val_source, val_uv, strict=True)))
    x_train, x_val = np.asarray(train_features), np.asarray(val_features)
    train_iod, val_iod = np.asarray(train_iod), np.asarray(val_iod)
    target_delta = (train_target - train_uv) / train_iod[:, None, None]
    subject_ids = np.asarray([int(row["subject"]) for row in train_rows])
    fold_ids = np.asarray([fold(int(sid), 5, "uv3-outer-v1") for sid in subject_ids])

    fold_choices = []
    oof = np.zeros_like(train_uv)
    oof_guarded = np.zeros_like(train_uv)
    for outer in range(5):
        tr = np.flatnonzero(fold_ids != outer)
        te = np.flatnonzero(fold_ids == outer)
        inner_id = np.asarray([fold(int(subject_ids[i]), 4, f"uv3-inner-{outer}") for i in tr])
        choices = []
        for alpha in ALPHAS:
            errors = []
            for inner in range(4):
                fit_idx, held_idx = tr[inner_id != inner], tr[inner_id == inner]
                model = fit(x_train[fit_idx], target_delta[fit_idx], alpha)
                proposal = train_uv[held_idx] + predict(model, x_train[held_idx]) * train_iod[held_idx, None, None]
                errors.extend(np.linalg.norm(proposal - train_target[held_idx], axis=2).mean(axis=1) * 10.0)
            choices.append((float(np.mean(errors)), alpha))
        selected_error, selected_alpha = min(choices, key=lambda item: item[0])
        model = fit(x_train[tr], target_delta[tr], selected_alpha)
        proposal = train_uv[te] + predict(model, x_train[te]) * train_iod[te, None, None]
        oof[te] = proposal
        guarded = []
        scales = []
        for local, global_idx in enumerate(te):
            scale, diag = topology_safe_scale(train_uv[global_idx], proposal[local], fs_faces)
            scales.append(scale)
            guarded.append(train_uv[global_idx] + scale * (proposal[local] - train_uv[global_idx]))
        oof_guarded[te] = np.asarray(guarded)
        fold_choices.append({"outerFold": outer, "selectedAlpha": selected_alpha,
                             "innerMeanWholeMaeMm": selected_error,
                             "heldOutSubjects": int(len(te)),
                             "meanTopologyScale": float(np.mean(scales))})
        print(f"Scan-trained UV baseline fold {outer + 1}/5: alpha={selected_alpha:g}", flush=True)

    # Estimate the final regularization from training-only inner CV and freeze
    # it before the 11-person validation evaluation.
    choices = []
    inner_id = fold_ids
    for alpha in ALPHAS:
        errors = []
        for inner in range(5):
            fit_idx, held_idx = np.flatnonzero(inner_id != inner), np.flatnonzero(inner_id == inner)
            model = fit(x_train[fit_idx], target_delta[fit_idx], alpha)
            proposal = train_uv[held_idx] + predict(model, x_train[held_idx]) * train_iod[held_idx, None, None]
            errors.extend(np.linalg.norm(proposal - train_target[held_idx], axis=2).mean(axis=1) * 10.0)
        choices.append({"alpha": alpha, "meanWholeMaeMm": float(np.mean(errors))})
    selected_alpha = min(choices, key=lambda item: item["meanWholeMaeMm"])["alpha"]
    final = fit(x_train, target_delta, selected_alpha)
    val_proposal = val_uv + predict(final, x_val) * val_iod[:, None, None]
    val_scales, val_diags = [], []
    val_corrected = []
    for i in range(len(val_rows)):
        scale, diag = topology_safe_scale(val_uv[i], val_proposal[i], fs_faces)
        val_scales.append(scale)
        val_diags.append(diag)
        val_corrected.append(val_uv[i] + scale * (val_proposal[i] - val_uv[i]))
    val_corrected = np.asarray(val_corrected)

    candidate_report = json.loads((DATA / "uvfacefusion-2-view-vertex-corrector-0-4.json").read_text(encoding="utf-8"))
    candidate_by = {int(row["subject"]): row for row in candidate_report["predictions"]}
    candidate_raw = np.asarray([candidate_by[int(row["subject"])]["candidatePositionsCm"] for row in val_rows]).reshape(-1, 468, 3)
    candidate_guard = np.asarray([candidate_by[int(row["subject"])]["topologyGuardedPositionsCm"] for row in val_rows]).reshape(-1, 468, 3)
    reference_ratio = np.asarray([float(row["referenceRatio"]) for row in val_rows])
    from score_three_view_corrector_matched_uvfacefusion import evaluate, paired
    val_scores = {"rawUVFaceFusion": [evaluate(val_uv[i], val_target[i], reference_ratio[i]) for i in range(len(val_rows))],
                  "scanCorrectedUVFaceFusion": [evaluate(val_corrected[i], val_target[i], reference_ratio[i]) for i in range(len(val_rows))],
                  "FaceStudio": [evaluate(val_source[i], val_target[i], reference_ratio[i]) for i in range(len(val_rows))],
                  "candidate": [evaluate(candidate_raw[i], val_target[i], reference_ratio[i]) for i in range(len(val_rows))],
                  "candidateTopologyGuarded": [evaluate(candidate_guard[i], val_target[i], reference_ratio[i]) for i in range(len(val_rows))]}
    summaries = {name: {metric: float(np.mean([row[metric] for row in scores]))
                        for metric in ("whole468MaeMm", "nose12MaeMm", "ratioApePercent",
                                       "noseLengthMaeMm", "nasalHeightMaeMm", "alarWidthMaeMm")}
                 for name, scores in val_scores.items()}
    paired_metrics = ("whole468MaeMm", "nose12MaeMm", "ratioApePercent",
                      "noseLengthMaeMm", "nasalHeightMaeMm", "alarWidthMaeMm")
    paired_results = {}
    comparisons = (("scanCorrectedUVMinusRawUV", "scanCorrectedUVFaceFusion", "rawUVFaceFusion"),
                   ("candidateTopologyGuardedMinusScanCorrectedUV", "candidateTopologyGuarded",
                    "scanCorrectedUVFaceFusion"),
                   ("candidateTopologyGuardedMinusRawUV", "candidateTopologyGuarded", "rawUVFaceFusion"))
    for ci, (label, candidate_name, baseline_name) in enumerate(comparisons):
        paired_results[label] = {
            metric: paired(
                np.asarray([val_scores[candidate_name][i][metric] for i in range(len(val_rows))]),
                np.asarray([val_scores[baseline_name][i][metric] for i in range(len(val_rows))]),
                20261251 + ci * 10 + mi,
            )
            for mi, metric in enumerate(paired_metrics)
        }
    result = {
        "dataset": "RealDenseFace-Ava256; 232 scan-disjoint training subjects and reused 11-subject validation cohort",
        "views": [0, 4],
        "method": "Per-vertex ridge correction of the mapped raw two-view UVFaceFusion mesh, conditioned on Face Studio geometry and the UV-to-Face-Studio residual; trained on the same 232 scan targets as the existing UV-cue correction.",
        "trainingSelection": "Five outer folds with four inner folds; ridge selected by whole-468 MAE; topology line search applied after prediction; final alpha selected by five-fold whole-468 MAE on training identities only.",
        "ridgeGrid": list(ALPHAS),
        "outerFoldChoices": fold_choices,
        "finalAlphaInnerCv": choices,
        "selectedAlpha": selected_alpha,
        "trainOofRaw": score_summary(train_uv, train_uv, train_target, train_rows),
        "trainOofCorrectedUnrestricted": score_summary(train_uv, oof, train_target, train_rows),
        "trainOofCorrectedTopologyGuarded": score_summary(train_uv, oof_guarded, train_target, train_rows),
        "validationSummary": summaries,
        "validationRows": [
            {"subject": int(row["subject"]),
             "scores": {name: val_scores[name][i] for name in val_scores}}
            for i, row in enumerate(val_rows)
        ],
        "pairedComparisons": paired_results,
        "validationTopologyScales": val_scales,
        "validationTopologyDiagnostics": val_diags,
        "limitations": [
            "This is a supervised adaptation baseline, not an unmodified published UVFaceFusion result; both it and the candidate use the same RealDenseFace training scans.",
            "Validation is the reused 11-person registered-FLAME cohort, not an untouched independent test.",
            "The final UVFaceFusion output is mapped to 468 points for comparison, so dense surface detail is not evaluated.",
            "Both raw and corrected UVFaceFusion inputs use cached BF16-weight VGGT per-view geometry and float16 cache storage.",
        ],
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selectedAlpha": selected_alpha,
                      "validationSummary": summaries, "pairedComparisons": paired_results}, indent=2), flush=True)


if __name__ == "__main__":
    main()

