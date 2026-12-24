"""Run the public DAD-3DNet checkpoint on the frozen AST-Face five-view images.

This is an exploratory, non-commercial research benchmark. The endpoint mapping
uses DAD's named FLAME eye/nose-wing vertex groups and is not claimed to be
identical to Face Studio's AST scan landmark definition.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "work" / "DAD-3DHeads"
CHECKPOINT = ROOT / "work" / "dad_3dheads.trcd"
DATA = ROOT / "research-data"
OUT = DATA / "dad-3dheads-ast-five-view.json"


def metric(pred: np.ndarray, truth: np.ndarray) -> dict:
    rel = (pred - truth) / truth
    return {
        "mape_percent": float(np.mean(np.abs(rel)) * 100),
        "median_ape_percent": float(np.median(np.abs(rel)) * 100),
        "bias_percent": float(np.mean(rel) * 100),
        "within_5_percent": int(np.sum(np.abs(rel) <= 0.05)),
        "count": int(len(truth)),
    }


def main() -> None:
    sys.path[:0] = [str(ROOT / "work" / "dad_deps"), str(REPO)]
    # The released FLAME pickle uses Chumpy serialization from an older Python.
    inspect.getargspec = inspect.getfullargspec  # type: ignore[attr-defined]
    for name, value in (("bool", bool), ("int", int), ("float", float), ("complex", complex),
                        ("object", object), ("unicode", str), ("str", str)):
        if name not in np.__dict__:
            setattr(np, name, value)
    from predictor import FaceMeshPredictor

    manifest_path = DATA / "ast-face-five-photo-ratio-baseline.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    expected = manifest["inputHashes"]
    for relative, digest in expected.items():
        actual = hashlib.sha256((DATA / relative).read_bytes()).hexdigest()
        if actual != digest:
            raise ValueError(f"Frozen input changed: {relative}")
    image_root = DATA / "ratio-original-frames"
    frozen_images = json.loads((DATA / "dense-benchmark/uvfacefusion/all/inputs.json").read_text())
    detector_replay = json.loads((DATA / "ast-face-five-photo-ratio-replay.json").read_text())
    if detector_replay["manifestSha256"] != frozen_images["baseline_sha256"]:
        raise ValueError("Dense benchmark and detector replay use different source manifests")
    expected_images = {(int(subject), int(view)): digest
                       for subject, view, digest in frozen_images["input_images"]}
    for subject, view_index, digest in frozen_images["input_images"]:
        image_path = image_root / str(subject) / f"{view_index}.png"
        if hashlib.sha256(image_path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen render changed: subject {subject}, view {view_index}")
    replay_hashes = {(int(row["subject"]), view): digest
                     for row in detector_replay["rows"] for view, digest in enumerate(row["sha256"])}
    if replay_hashes != expected_images:
        raise ValueError("Frozen AST pixels and cached detector replay hashes differ")
    if set(expected_images) != {(int(row["subject"]), view) for row in manifest["rows"] for view in range(5)}:
        raise ValueError("Current AST labels do not cover the frozen five-view pixels")
    cfg = yaml.safe_load((REPO / "dad_3dnet.yaml").read_text())
    cfg["model_path"] = str(CHECKPOINT)
    predictor = FaceMeshPredictor(cfg, cuda_id=0)
    keys = np.load(REPO / "model_training/model/static/face_keypoints/keypoints_445/eyes.npy",
                   allow_pickle=True).item()
    nose = np.load(REPO / "model_training/model/static/face_keypoints/keypoints_445/nose.npy",
                   allow_pickle=True).item()
    left_eye = np.r_[keys["leye_top"], keys["leye_bottom"]]
    right_eye = np.r_[keys["reye_top"], keys["reye_bottom"]]
    left_wing = np.r_[nose["left_wing_1"], nose["left_wing_2"], nose["left_wing_3"]]
    right_wing = np.r_[nose["right_wing_1"], nose["right_wing_2"], nose["right_wing_3"]]

    records, all_seconds = [], []
    for row in manifest["rows"]:
        view_ratios, timings = [], []
        for i, view in enumerate(row["views"]):
            image_path = image_root / str(row["subject"]) / f"{i}.png"
            start = time.perf_counter()
            image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
            pred = predictor(image)
            timings.append(time.perf_counter() - start)
            vertices = pred["3d_vertices"].detach().cpu().numpy()
            axis = vertices[right_eye].mean(axis=0) - vertices[left_eye].mean(axis=0)
            axis /= np.linalg.norm(axis)
            projection = vertices @ axis
            inner_eye = projection[right_eye].min() - projection[left_eye].max()
            alar_width = projection[right_wing].max() - projection[left_wing].min()
            view_ratios.append(float(alar_width / inner_eye))
        all_seconds.extend(timings)
        records.append({"subject": row["subject"], "reference_ratio": row["reference"]["ratio"],
                        "view_ratios": view_ratios, "median_ratio": float(np.median(view_ratios)),
                        "mean_ratio": float(np.mean(view_ratios)), "seconds_per_view": timings})

    # A deterministic held-out subject split. Calibration is estimated only on train subjects.
    is_train = np.array([int(hashlib.sha256(f"dad3dheads:{r['subject']}".encode()).hexdigest()[:8], 16) % 5 != 0
                         for r in records])
    truth = np.array([r["reference_ratio"] for r in records])
    median = np.array([r["median_ratio"] for r in records])
    mean = np.array([r["mean_ratio"] for r in records])
    calibration = float(np.exp(np.median(np.log(truth[is_train] / median[is_train]))))
    fold_data = json.loads((DATA / "ratio-comparison-exact/results.json").read_text())
    baseline_csv = DATA / "ratio-comparison-exact/predictions.csv"
    import csv
    with baseline_csv.open(newline="") as stream:
        baseline = {int(r["subject"]): float(r["Original Face Studio"]) for r in csv.DictReader(stream)}
    reference_by_id = {r["subject"]: r["reference_ratio"] for r in records}
    dad_by_id = {r["subject"]: r["median_ratio"] for r in records}
    dad_cv, baseline_cv, ids_cv = {}, {}, []
    per_view_cv = {i: {} for i in range(5)}
    for fold in fold_data["folds"]:
        test = [s for s in fold if s in baseline and s in reference_by_id]
        train = [s for s in baseline if s not in fold and s in reference_by_id]
        dad_scale = float(np.exp(np.median(np.log([reference_by_id[s] / dad_by_id[s] for s in train]))))
        base_scale = float(np.exp(np.median(np.log([reference_by_id[s] / baseline[s] for s in train]))))
        for subject in test:
            dad_cv[subject] = dad_by_id[subject] * dad_scale
            baseline_cv[subject] = baseline[subject] * base_scale
            ids_cv.append(subject)
        for view_index in range(5):
            view = {r["subject"]: r["view_ratios"][view_index] for r in records}
            scale = float(np.exp(np.median(np.log([reference_by_id[s] / view[s] for s in train]))))
            for subject in test:
                per_view_cv[view_index][subject] = view[subject] * scale
    cv_truth = np.array([reference_by_id[s] for s in ids_cv])
    cv_dad = np.array([dad_cv[s] for s in ids_cv])
    cv_baseline = np.array([baseline_cv[s] for s in ids_cv])
    paired_diff = np.abs(cv_dad / cv_truth - 1) - np.abs(cv_baseline / cv_truth - 1)
    rng = np.random.default_rng(2718)
    boot = np.array([np.mean(rng.choice(paired_diff, len(paired_diff), replace=True)) * 100
                     for _ in range(10000)])
    fold_calibrated = {
        "dad_median_five_views": metric(cv_dad, cv_truth),
        "face_studio_existing_prediction": metric(cv_baseline, cv_truth),
        "paired_dad_minus_face_studio_mape_pp": float(np.mean(paired_diff) * 100),
        "paired_bootstrap_95_percent_interval_pp": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
        "per_view_dad": {str(i): metric(np.array([per_view_cv[i][s] for s in ids_cv]), cv_truth)
                         for i in range(5)},
        "evaluated_subjects": len(ids_cv),
    }
    result = {
        "model": "DAD-3DNet official public pretrained checkpoint",
        "checkpoint_sha256": hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "frozen_pixel_source_manifest_sha256": frozen_images["baseline_sha256"],
        "frozen_pixel_count": len(expected_images),
        "protocol": "Five existing frozen AST-Face synthetic renders per subject; DAD FLAME nasal-wing width divided by inner-eye width, then per-subject median. Calibration is a single scale fitted on 80% train subjects and scored on the remaining deterministic 20%.",
        "endpoint_mapping": "DAD keypoints_445 FLAME vertices: inner eye endpoints are extrema of the named left/right eye top+bottom groups along the eye-center axis; alar width is the extrema of left/right wing groups. Approximate cross-model semantic mapping, not an exact shared landmark definition.",
        "subjects": len(records), "views_per_subject": 5,
        "split": {"train": [r["subject"] for r, t in zip(records, is_train) if t],
                  "holdout": [r["subject"] for r, t in zip(records, is_train) if not t]},
        "metrics_all_uncalibrated_median": metric(median, truth),
        "metrics_holdout_uncalibrated_median": metric(median[~is_train], truth[~is_train]),
        "metrics_holdout_uncalibrated_mean": metric(mean[~is_train], truth[~is_train]),
        "train_fitted_scale": calibration,
        "metrics_holdout_train_calibrated_median": metric(median[~is_train] * calibration, truth[~is_train]),
        "shared_five_fold_calibrated_comparison": fold_calibrated,
        "mean_inference_seconds_per_view": float(np.mean(all_seconds)),
        "records": records,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("records", "split")}, indent=2))


if __name__ == "__main__":
    main()
