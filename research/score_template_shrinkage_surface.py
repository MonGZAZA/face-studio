"""Train and validate a scalar shape-prior shrinkage on registered FLAME surfaces.

The scalar is selected on all 243 official RealDenseFace-Ava256 training
identities using symmetric vertex Chamfer after a shared trimmed similarity
ICP alignment. It is then evaluated unchanged on the 13 official validation
identities and the four iBUG 3dMDLab scans. This is an exploratory diagnostic:
the RealDenseFace registrations are automatic FLAME fits, and the point metric
is not a standardized benchmark score.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from dense_ply_io import read_ply
from score_3dmdlab_surface import read_obj


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
PREDICTIONS = DATA / "dense-benchmark" / "uvfacefusion"


def align_similarity_icp(source: np.ndarray, target: np.ndarray, iterations: int = 30) -> tuple[np.ndarray, dict]:
    """Align source to target with a trimmed similarity ICP; return transformed source and transform."""
    a_mean, b_mean = source.mean(axis=0), target.mean(axis=0)
    a0, b0 = source - a_mean, target - b_mean
    scale = float(np.sqrt(np.mean(np.sum(b0 * b0, axis=1))) /
                  max(np.sqrt(np.mean(np.sum(a0 * a0, axis=1))), 1e-12))
    rotation = np.eye(3)
    translation = b_mean - scale * a_mean
    transformed = source * scale + translation
    tree = cKDTree(target)
    for _ in range(iterations):
        distances, indices = tree.query(transformed, k=1)
        keep = distances <= np.quantile(distances, .9)
        a, b = transformed[keep], target[indices[keep]]
        am, bm = a.mean(axis=0), b.mean(axis=0)
        u, singular, vt = np.linalg.svd((a - am).T @ (b - bm))
        hand = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
        step_rotation = u @ hand @ vt
        step_scale = float(np.sum(singular * np.diag(hand)) / np.sum((a - am) ** 2))
        step_translation = bm - (am @ step_rotation) * step_scale
        transformed = (transformed @ step_rotation) * step_scale + step_translation
        rotation = (rotation @ step_rotation) * step_scale
        translation = translation @ step_rotation * step_scale + step_translation
    return transformed, {"linear": rotation.tolist(), "translation": translation.tolist()}


def symmetric_vertex_chamfer(predicted: np.ndarray, target: np.ndarray) -> float:
    p_to_t = cKDTree(target).query(predicted, k=1)[0]
    t_to_p = cKDTree(predicted).query(target, k=1)[0]
    return float(np.mean(np.r_[p_to_t, t_to_p]))


def registration_vertices(source_subject: str, source_frame: str) -> np.ndarray:
    path = DATA / "RealDenseFace-Ava256" / "registrations" / f"{source_subject}.npz"
    registration = np.load(path, allow_pickle=False)
    found = np.flatnonzero(registration["frame_ids"].astype(str) == str(source_frame))
    if len(found) != 1:
        raise ValueError(f"Cannot uniquely resolve registration frame {source_subject}/{source_frame}")
    return np.asarray(registration["vertices_world"][found[0]], dtype=np.float64)


def realdense_cases(split: str) -> list[dict]:
    folder = DATA / f"realdenseface-av256-{split}"
    references = json.loads((folder / "reference-ratios.json").read_text(encoding="utf-8"))["subjects"]
    run = PREDICTIONS / f"realdenseface-av256-{split}-all" / "subjects"
    cases = []
    for subject, row in sorted(references.items(), key=lambda entry: int(entry[0])):
        prediction, _ = read_ply(run / subject / "result.ply")
        target = registration_vertices(row["source_subject"], row["source_frame"])
        cases.append({"subject": int(subject), "prediction": prediction, "target": target})
    return cases


def three_d_cases() -> list[dict]:
    manifest = json.loads((DATA / "3dmdlab-real" / "input-manifest.json").read_text(encoding="utf-8"))
    with (ROOT / "research" / "external" / "itwmm" / "evaluation" / "lsfm_lms_indexes.pkl").open("rb") as stream:
        import pickle
        indexes = np.asarray(pickle.load(stream), dtype=np.int64)
    cases = []
    for row in manifest["rows"]:
        prediction, _ = read_ply(PREDICTIONS / "3dmdlab-real-all" / "subjects" / str(row["subject"]) / "result.ply")
        for ref in row["reference_scans"]:
            target = read_obj(DATA / "3dmdlab-real" / ref["scan"])
            cases.append({"subject": int(row["subject"]), "capture_key": ref["capture_key"],
                          "prediction": prediction, "target": target, "scan_anchor_indices": indexes.tolist()})
    return cases


def evaluate(cases: list[dict], template: np.ndarray, alphas: list[float]) -> tuple[list[dict], dict[float, float]]:
    rows = []
    scores: dict[float, list[float]] = {alpha: [] for alpha in alphas}
    for case in cases:
        pred, target = case["prediction"], case["target"]
        aligned_raw, transform = align_similarity_icp(pred, target)
        linear, translation = np.asarray(transform["linear"]), np.asarray(transform["translation"])
        if pred.shape != template.shape:
            raise ValueError(f"Template topology mismatch {pred.shape} != {template.shape}")
        for alpha in alphas:
            candidate = template + alpha * (pred - template)
            aligned = candidate @ linear + translation
            error = symmetric_vertex_chamfer(aligned, target)
            scores[alpha].append(error)
        rows.append({"subject": case["subject"], "capture_key": case.get("capture_key"),
                     "raw_alignment_chamfer": symmetric_vertex_chamfer(aligned_raw, target)})
    return rows, {alpha: float(np.mean(values)) for alpha, values in scores.items()}


def main() -> None:
    template, _ = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    train = realdense_cases("train")
    validation = realdense_cases("validation")
    if len(train) != 243 or len(validation) != 13:
        raise ValueError(f"Unexpected RealDenseFace split sizes: train={len(train)}, validation={len(validation)}")
    grid = np.round(np.linspace(0.0, 1.0, 21), 2).tolist()
    train_rows, train_scores = evaluate(train, template, grid)
    alpha = min(grid, key=lambda value: train_scores[value])
    external_alphas = sorted(set([0.0, alpha, 1.0]))
    validation_rows, validation_scores = evaluate(validation, template, external_alphas)
    scan_rows, scan_scores = evaluate(three_d_cases(), template, external_alphas)
    output = {
        "metric": "symmetric nearest-vertex Chamfer distance after one shared trimmed similarity-ICP transform per subject; same transform for all shrinkage strengths",
        "units": "source mesh coordinate units; normalized coordinates and official leaderboard score are not claimed",
        "train_dataset": "RealDenseFace-Ava256 official 243-subject training split",
        "validation_dataset": "RealDenseFace-Ava256 official 13-subject validation split",
        "external_scan_dataset": "iBUG 3dMDLab_real, four independent subjects / eight scans",
        "alpha_formula": "canonical_template + alpha * (UVFaceFusion_prediction - canonical_template)",
        "training_grid": grid,
        "training_mean_chamfer_by_alpha": {str(k): v for k, v in train_scores.items()},
        "selected_alpha": alpha,
        "train_selected_mean_chamfer": train_scores[alpha],
        "validation_mean_chamfer_by_alpha": {str(k): v for k, v in validation_scores.items()},
        "external_scan_mean_chamfer_by_alpha": {str(k): v for k, v in scan_scores.items()},
        "train_subjects": len(train), "validation_subjects": len(validation), "external_scan_references": len(scan_rows),
        "limitations": ["RealDenseFace references are automatically fitted FLAME registrations, not independent metric scans.",
                        "Surface distance is nearest-vertex Chamfer rather than exact point-to-triangle distance.",
                        "Similarity ICP removes pose and global scale and can hide errors in those quantities.",
                        "The iBUG cohort is controlled camera imagery with only four independent identities."],
    }
    destination = DATA / "dense-benchmark" / "template-shrinkage-surface-results.json"
    destination.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: output[key] for key in ("selected_alpha", "train_selected_mean_chamfer",
                                                   "validation_mean_chamfer_by_alpha",
                                                   "external_scan_mean_chamfer_by_alpha")}, indent=2))


if __name__ == "__main__":
    main()
