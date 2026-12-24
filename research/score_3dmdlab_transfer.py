"""Evaluate frozen RealDenseFace-trained endpoint correction on 3dMD scans.

The correction is trained on the 243-subject official RealDenseFace training
split and applied unchanged to the separate four-subject iBUG 3dMDLab cohort.
Its features are computed from the two available scanner-camera views using
the same permutation-invariant residual summaries as the five-view method.
No 3dMD scan reference is used to fit or tune the correction.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

import score_endpoint_offset_head as endpoint
import score_endpoint_set_invariant as features
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import measure, reference_anchors


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
DATASET = "3dmdlab-real"


def summary(values: dict[int, list[float]], seed: int = 2721) -> dict:
    subjects = sorted(values)
    per_subject = np.asarray([np.mean(values[s]) for s in subjects], dtype=np.float64)
    rng = np.random.default_rng(seed)
    sampled = rng.choice(per_subject, size=(20000, len(per_subject)), replace=True).mean(axis=1)
    return {"independent_subjects": len(subjects), "mape_percent": float(per_subject.mean()),
            "median_subject_mape_percent": float(np.median(per_subject)),
            "subject_bootstrap_ci95_percent": [float(v) for v in np.quantile(sampled, [.025, .975])],
            "subject_mape_percent": {str(s): float(values[s] and np.mean(values[s])) for s in subjects}}


def paired_difference(candidate: dict[int, list[float]], baseline: dict[int, list[float]], seed: int = 2722) -> dict:
    subjects = sorted(candidate)
    delta = np.asarray([np.mean(candidate[s]) - np.mean(baseline[s]) for s in subjects], dtype=np.float64)
    rng = np.random.default_rng(seed)
    sampled = rng.choice(delta, size=(20000, len(delta)), replace=True).mean(axis=1)
    return {"mean_delta_pp": float(delta.mean()),
            "subject_bootstrap_ci95_pp": [float(v) for v in np.quantile(sampled, [.025, .975])],
            "per_subject_delta_pp": {str(s): float(v) for s, v in zip(subjects, delta, strict=True)}}


def main() -> None:
    manifest_path = DATA / DATASET / "input-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    references = json.loads((DATA / DATASET / "reference-ratios.json").read_text(encoding="utf-8"))["rows"]
    train_path = DATA / "realdenseface-243-train-pan-transfer-features-full.npz"
    train = np.load(train_path, allow_pickle=True)
    x_train, y_train = np.asarray(train["train_x"], dtype=np.float64), np.asarray(train["train_y"], dtype=np.float64)
    train_raw = np.asarray(train["train_raw"], dtype=np.float64)
    train_truth = np.asarray(train["train_truth"], dtype=np.float64)
    if x_train.shape[1] != 54 or y_train.shape[1] != 12 or len(x_train) != 243:
        raise ValueError(f"Unexpected frozen RealDenseFace training features: {x_train.shape}, {y_train.shape}")
    if train_raw.shape != (243,) or train_truth.shape != (243,):
        raise ValueError("The frozen 243-subject ratio training targets are incomplete")
    model = endpoint.ridge_fit(x_train, y_train, 100.0)

    assets = DATA / "UVFaceFusion" / "assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    anchors = reference_anchors(template, faces, uvs)
    template_ratio = float(measure(template, anchors)[0])
    alpha_grid = np.linspace(0.0, 1.0, 101)

    def relative_error(alpha, raw, truth):
        estimate = template_ratio * (raw / template_ratio) ** alpha
        return np.abs(estimate / truth - 1) * 100

    # Select prior strength only inside the official 243-subject training split.
    folds = KFold(n_splits=5, shuffle=True, random_state=20261222)
    cv_alpha, cv_errors = [], []
    for fit_ids, held_ids in folds.split(train_raw):
        alpha = min(alpha_grid, key=lambda value: float(np.mean(relative_error(
            value, train_raw[fit_ids], train_truth[fit_ids]))))
        cv_alpha.append(float(alpha))
        cv_errors.extend(relative_error(alpha, train_raw[held_ids], train_truth[held_ids]).tolist())
    shrink_alpha = float(min(alpha_grid, key=lambda value: float(np.mean(relative_error(
        value, train_raw, train_truth)))))
    train_shrink_mape = float(np.mean(relative_error(shrink_alpha, train_raw, train_truth)))
    detector = FaceLandmarks(DATA / "rtmpose-wflw.onnx")
    rows, failed = [], []
    base_error: dict[int, list[float]] = {}
    corrected_error: dict[int, list[float]] = {}
    shrink_error: dict[int, list[float]] = {}
    for entry in manifest["rows"]:
        subject = int(entry["subject"])
        try:
            row = features.set_invariant_base(DATA, DATASET, str(subject), detector, template, faces, uvs, anchors,
                                               allow_missing_views=True, view_count=manifest["view_count"])
            if row["feature"].shape != (x_train.shape[1],):
                raise ValueError(f"Feature width {row['feature'].shape} does not match training {x_train.shape[1]}")
            predicted_offset = endpoint.ridge_predict(model, row["feature"][None])[0]
            eye_span = float(np.linalg.norm(row["points"][2] - row["points"][3]))
            corrected_points = row["points"] + predicted_offset.reshape(4, 3) * eye_span
            corrected_ratio = float(np.linalg.norm(corrected_points[0] - corrected_points[1])
                                    / np.linalg.norm(corrected_points[2] - corrected_points[3]))
            base_ratio = float(row["raw"])
            shrink_ratio = float(template_ratio * (base_ratio / template_ratio) ** shrink_alpha)
        except (FileNotFoundError, ValueError, IndexError) as error:
            failed.append({"subject": subject, "reason": str(error)})
            continue
        subject_refs = [ref for ref in references if int(ref["subject"]) == subject]
        if len(subject_refs) != manifest["view_count"]:
            raise ValueError(f"Expected one scan reference per image for subject {subject}")
        for ref in subject_refs:
            truth = float(ref["ratio"])
            base_error.setdefault(subject, []).append(abs(base_ratio / truth - 1) * 100)
            corrected_error.setdefault(subject, []).append(abs(corrected_ratio / truth - 1) * 100)
            shrink_error.setdefault(subject, []).append(abs(shrink_ratio / truth - 1) * 100)
            rows.append({"subject": subject, "capture_key": ref["capture_key"], "scan_ratio": truth,
                         "uvfacefusion_ratio": base_ratio, "corrected_ratio": corrected_ratio,
                         "prior_shrunk_ratio": shrink_ratio,
                         "uvfacefusion_error_percent": abs(base_ratio / truth - 1) * 100,
                         "corrected_error_percent": abs(corrected_ratio / truth - 1) * 100,
                         "prior_shrunk_error_percent": abs(shrink_ratio / truth - 1) * 100})

    if set(corrected_error) != {int(row["subject"]) for row in manifest["rows"]}:
        raise ValueError(f"Incomplete 3dMD feature extraction: {failed}")
    output = {
        "dataset": "iBUG 3dMDLab real",
        "training_source": "RealDenseFace-Ava256 official 243-subject training split",
        "training_model": "ridge endpoint offset, lambda=100 selected by five-fold subject-held-out CV on the official training split",
        "input_views": manifest["view_count"], "independent_subjects": len(corrected_error),
        "scan_references": len(rows),
        "protocol": "Apply the frozen five-view set-invariant correction to features summarized over the two available views. Compare with both registered scan ratios. The scan references are never passed into the correction.",
        "baseline": summary(base_error), "corrected": summary(corrected_error),
        "corrected_minus_baseline_mape": paired_difference(corrected_error, base_error),
        "prior_shrinkage": {
            "formula": "template_ratio * (uvfacefusion_ratio / template_ratio) ** alpha",
            "template_ratio": template_ratio, "alpha_grid": [float(alpha_grid[0]), float(alpha_grid[-1]), 0.01],
            "five_fold_training_alphas": cv_alpha, "five_fold_training_oof_mape_percent": float(np.mean(cv_errors)),
            "full_training_alpha": shrink_alpha, "full_training_mape_percent": train_shrink_mape,
            "external": summary(shrink_error),
            "external_minus_uvfacefusion_mape": paired_difference(shrink_error, base_error),
        },
        "rows": rows, "feature_failures": failed,
        "limitations": [
            "Only four independent subjects; confidence intervals are descriptive and unstable.",
            "The external capture is controlled 3dMD camera imagery, not casual phone capture.",
            "The correction was trained with five views and transferred without refitting to two views.",
            "This evaluates the nasal-to-inner-canthal ratio component, not full dense surface accuracy.",
        ],
    }
    destination = DATA / "dense-benchmark" / "3dmdlab-transfer-results.json"
    destination.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"baseline": output["baseline"], "corrected": output["corrected"],
                      "corrected_minus_baseline_mape": output["corrected_minus_baseline_mape"],
                      "output": str(destination)}, indent=2))


if __name__ == "__main__":
    main()
