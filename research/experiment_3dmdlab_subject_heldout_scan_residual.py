"""Subject-held-out 3dMDLab scan-supervised residual adaptation pilot.

Each fold holds out every scan and both photos for one person. Training
residuals are measured from registered scan surfaces after a seven-point
non-nasal similarity alignment, then mapped back to the input mesh frame.
Predictions use only the two-photo mesh and cached two-view UV cues.
"""
from __future__ import annotations

import json
from pathlib import Path
import pickle
import sys

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
sys.path.insert(0, str(ROOT / "research"))
import experiment_uvfacefusion_three_view_vertex_corrector as exp
from score_3dmdlab_surface import COHORT, read_obj, surface_error
from score_realdenseface_dense_uv_correction import measurements, write_ply
from score_three_view_corrector_matched_uvfacefusion import paired

MANIFEST = COHORT / "input-manifest.json"
FACE_MESHES = DATA / "3dmdlab-face-studio-meshes.json"
OUT = DATA / "3dmdlab-subject-heldout-scan-residual.json"
MESH_DIR = DATA / "3dmdlab-subject-heldout-scan-residual-meshes"
STABLE_FS = np.asarray([33, 133, 263, 362, 61, 291, 152], dtype=np.int64)
STABLE_SCAN = np.asarray([36, 39, 42, 45, 48, 54, 8], dtype=np.int64)
RATIO_SCAN = np.asarray([31, 35, 39, 42], dtype=np.int64)
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)


def similarity_params(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    a_mean, b_mean = source.mean(0), target.mean(0)
    a, b = source - a_mean, target - b_mean
    u, _, vh = np.linalg.svd(a.T @ b)
    hand = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vh))])
    rotation = u @ hand @ vh
    scale = float(np.sum((a @ rotation) * b) / max(np.sum(a * a), 1e-12))
    return rotation, scale, b_mean - a_mean @ rotation * scale


def transform(mesh: np.ndarray, params: tuple[np.ndarray, float, np.ndarray]) -> np.ndarray:
    rotation, scale, translation = params
    return (mesh @ rotation) * scale + translation


def inverse_displacement(aligned_base: np.ndarray, nearest_scan: np.ndarray,
                         params: tuple[np.ndarray, float, np.ndarray]) -> np.ndarray:
    rotation, scale, _ = params
    return (nearest_scan - aligned_base) @ rotation.T / max(scale, 1e-12)


def surface_scores(mesh: np.ndarray, scan: np.ndarray, scan_landmarks: np.ndarray) -> dict:
    scan_anchor = scan[np.asarray([scan_landmarks[i] for i in RATIO_SCAN], dtype=np.int64)]
    eye_span = float(np.linalg.norm(scan_anchor[2] - scan_anchor[3]))
    nose_center = scan_anchor[:2].mean(0)
    target_anchors = scan[scan_landmarks[STABLE_SCAN]]
    aligned_non_nasal = exp.transform_mesh(mesh, mesh[STABLE_FS], target_anchors)
    aligned_ratio_anchors = exp.transform_mesh(mesh, mesh[[129, 358, 133, 362]], scan_anchor)
    stable = surface_error(aligned_non_nasal, scan, nose_center, eye_span)
    four = surface_error(aligned_ratio_anchors, scan, nose_center, eye_span)
    pred_ratio = exp.alar_ratio(aligned_ratio_anchors)
    truth_ratio = float(np.linalg.norm(scan_anchor[0] - scan_anchor[1]) / eye_span)
    return {"nonnasalAlignmentSurfacePercentIod": stable["normalized_chamfer_mean_percent_iwd"],
            "fourAnchorSurfacePercentIod": four["normalized_chamfer_mean_percent_iwd"],
            "ratioApePercent": abs(pred_ratio / truth_ratio - 1.0) * 100.0,
            "measuredRatio": pred_ratio, "referenceRatio": truth_ratio,
            "alarWidthCm": measurements(aligned_ratio_anchors)["alarWidthCm"],
            "innerCanthalDistanceCm": measurements(aligned_ratio_anchors)["innerCanthalDistanceCm"]}


def fit_model(x: np.ndarray, y: np.ndarray, alpha: float) -> dict:
    return exp.fit(x, y, alpha)


def predict_mesh(model: dict, x: np.ndarray, base: np.ndarray,
                 iod: float, faces: np.ndarray) -> tuple[np.ndarray, float, dict]:
    proposed = base + exp.predict(model, x[None])[0] * iod
    scale, quality = exp.topology_safe_scale(base, proposed, faces)
    return base + scale * (proposed - base), float(scale), quality


def main() -> None:
    exp.VIEWS = (0, 1)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    mesh_report = json.loads(FACE_MESHES.read_text(encoding="utf-8"))
    mesh_by = {int(row["subject"]): np.asarray(row["geometry"]["positionsCm"], dtype=np.float64).reshape(468, 3)
               for row in mesh_report["rows"]}
    with (ROOT / "research" / "external" / "itwmm" / "evaluation" / "lsfm_lms_indexes.pkl").open("rb") as stream:
        lsfm_ids = np.asarray(pickle.load(stream), dtype=np.int64)
    fs_template, fs_faces = exp.canonical_fs()
    uv_template, uv_faces = exp.read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uv_coords = np.load(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    face_ids, bary, _ = exp.project_template(fs_template, uv_template, uv_faces)

    subjects = {}
    for subject_row in manifest["rows"]:
        sid = int(subject_row["subject"])
        base = mesh_by[sid]
        row = {"subject": sid, "positionsCm": base.reshape(-1).tolist()}
        proposals, support = exp.load_cues(row, face_ids, bary, uv_faces, uv_coords, split="external")
        feature, _, iod = exp.make_features(base, proposals, support)
        scan_examples = []
        for scan_ref in subject_row["reference_scans"]:
            scan = read_obj(COHORT / scan_ref["scan"])
            scan_landmarks = lsfm_ids
            params = similarity_params(base[STABLE_FS], scan[STABLE_SCAN])
            aligned = transform(base, params)
            nearest_dist, nearest_ids = cKDTree(scan).query(aligned, k=1)
            nearest = scan[nearest_ids]
            residual = inverse_displacement(aligned, nearest, params) / max(iod, 1e-8)
            scan_examples.append({"scan": scan, "scanRef": scan_ref,
                                  "targetResidual": residual, "scanLandmarks": scan_landmarks,
                                  "nearestDistanceCm": nearest_dist})
        subjects[sid] = {"base": base, "features": feature, "iod": iod,
                         "examples": scan_examples, "input": row}

    def training_examples(ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        xx, yy = [], []
        for sid in ids:
            item = subjects[sid]
            for example in item["examples"]:
                xx.append(item["features"])
                yy.append(example["targetResidual"])
        return np.asarray(xx), np.asarray(yy)

    def score_subject(sid: int, candidate: np.ndarray) -> tuple[list[dict], list[dict]]:
        base = subjects[sid]["base"]
        base_scores, candidate_scores = [], []
        for example in subjects[sid]["examples"]:
            scan, landmarks = example["scan"], example["scanLandmarks"]
            base_scores.append(surface_scores(base, scan, landmarks))
            candidate_scores.append(surface_scores(candidate, scan, landmarks))
        return base_scores, candidate_scores

    subject_ids = sorted(subjects)
    oof_predictions = {}
    fold_results = []
    for held_sid in subject_ids:
        train_ids = [sid for sid in subject_ids if sid != held_sid]
        inner_scores = []
        for alpha in ALPHAS:
            errors = []
            for inner_sid in train_ids:
                inner_train = [sid for sid in train_ids if sid != inner_sid]
                x_fit, y_fit = training_examples(inner_train)
                model = fit_model(x_fit, y_fit, alpha)
                item = subjects[inner_sid]
                pred, _, _ = predict_mesh(model, item["features"], item["base"], item["iod"], fs_faces)
                base_scores, pred_scores = score_subject(inner_sid, pred)
                for base_score, pred_score in zip(base_scores, pred_scores, strict=True):
                    errors.append(pred_score["nonnasalAlignmentSurfacePercentIod"] -
                                  base_score["nonnasalAlignmentSurfacePercentIod"])
            inner_scores.append({"alpha": alpha, "meanNonnasalAlignedSurfaceDeltaPercentIod": float(np.mean(errors))})
        selected_alpha = min(inner_scores, key=lambda r: r["meanNonnasalAlignedSurfaceDeltaPercentIod"])["alpha"]
        x_fit, y_fit = training_examples(train_ids)
        model = fit_model(x_fit, y_fit, float(selected_alpha))
        held = subjects[held_sid]
        prediction, guard_scale, quality = predict_mesh(model, held["features"], held["base"], held["iod"], fs_faces)
        oof_predictions[held_sid] = prediction
        base_scores, candidate_scores = score_subject(held_sid, prediction)
        fold_results.append({"heldOutSubject": held_sid, "trainingSubjects": train_ids,
                             "selectedAlpha": selected_alpha, "innerScores": inner_scores,
                             "topologyGuardScale": guard_scale, "topologyQuality": quality,
                             "scanScores": [{"captureKey": ex["scanRef"]["capture_key"],
                                             "baseline": b, "candidate": c}
                                            for ex, b, c in zip(held["examples"], base_scores, candidate_scores, strict=True)]})
        print(f"Held-out 3dMDLab subject {held_sid}: alpha={selected_alpha:g}", flush=True)

    summary = {}
    metrics = ("nonnasalAlignmentSurfacePercentIod", "fourAnchorSurfacePercentIod", "ratioApePercent")
    subject_deltas = {}
    for metric in metrics:
        baseline_values, candidate_values = [], []
        for sid in subject_ids:
            fold = next(row for row in fold_results if row["heldOutSubject"] == sid)
            baseline_values.append(float(np.mean([row["baseline"][metric] for row in fold["scanScores"]])))
            candidate_values.append(float(np.mean([row["candidate"][metric] for row in fold["scanScores"]])))
        subject_deltas[metric] = paired(np.asarray(candidate_values), np.asarray(baseline_values), 20261350 + len(subject_deltas))
        summary[metric] = {"baselineMeanOfSubjectMeans": float(np.mean(baseline_values)),
                           "candidateMeanOfSubjectMeans": float(np.mean(candidate_values)),
                           "pairedCandidateMinusBaseline": subject_deltas[metric]}

    MESH_DIR.mkdir(parents=True, exist_ok=True)
    exports = []
    for sid, mesh in oof_predictions.items():
        path = MESH_DIR / f"subject-{sid:03d}-heldout-corrected.ply"
        write_ply(path, mesh, fs_faces)
        exports.append({"subject": sid, "meshPly": str(path.relative_to(DATA)),
                        "measurementsCm": measurements(mesh)})
    output = {
        "method": "Per-vertex ridge residual learned from 3dMDLab scan surfaces, evaluated leave-one-subject-out",
        "inputViews": [0, 1], "independentSubjects": len(subject_ids),
        "scanReferences": sum(len(item["examples"]) for item in subjects.values()),
        "trainingTarget": "nearest scan-surface point residual after seven-point non-nasal registration; residual mapped back into input mesh coordinates",
        "modelFeatures": "two-view UV point proposals, validity, and normalized Face Studio vertex coordinates",
        "selection": "Nested leave-one-subject-out alpha selection within each outer subject-held-out fold; all scans from a held-out person excluded from model fit and alpha selection",
        "summary": summary, "outerFolds": fold_results, "validationMeshExports": exports,
        "limitations": ["Only four independent subjects; this is a transfer pilot, not a paper-grade external test.",
                        "The nearest scan-vertex residual is an approximate correspondence target, not a certified dense vertex correspondence.",
                        "The custom surface score uses sampled scan vertices and fixed seven-point non-nasal alignment; it is not official ITWMM ARMSE.",
                        "The scans contain two captures per person and are averaged within person for inference of uncertainty."],
    }
    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "summary": summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
