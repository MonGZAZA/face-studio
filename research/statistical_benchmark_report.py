"""Compute paired bootstrap and permutation uncertainty for frozen benchmarks."""
import json
from pathlib import Path

import numpy as np


def summarize(errors):
    errors = np.asarray(errors, dtype=float)
    return {"n": int(len(errors)), "mape_percent": float(np.mean(errors)),
            "median_percent": float(np.median(errors)), "p90_percent": float(np.quantile(errors, .9))}


def paired_uncertainty(method_error, baseline_error, seed=20261222, draws=100000):
    method_error = np.asarray(method_error, dtype=float)
    baseline_error = np.asarray(baseline_error, dtype=float)
    if method_error.shape != baseline_error.shape:
        raise ValueError("paired arrays must have identical shapes")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(method_error), size=(draws, len(method_error)))
    deltas = (method_error[indices] - baseline_error[indices]).mean(axis=1)
    observed = float(np.mean(method_error - baseline_error))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(draws, len(method_error)))
    null = np.mean((method_error - baseline_error)[None, :] * signs, axis=1)
    p = float((np.count_nonzero(np.abs(null) >= abs(observed)) + 1) / (draws + 1))
    return {"delta_mape_pp": observed,
            "bootstrap_ci95_pp": [float(np.quantile(deltas, .025)), float(np.quantile(deltas, .975))],
            "paired_sign_flip_p": p}


def ast_rows(data):
    baseline = json.loads((data / "ast-face-five-photo-ratio-baseline.json").read_text())["rows"]
    reference = {row["subject"]: row["reference"]["ratio"] for row in baseline}
    replay = json.loads((data / "ast-face-five-photo-ratio-replay.json").read_text())["rows"]
    replay = [row for row in replay if "ratio" in row]
    subjects = np.asarray([row["subject"] for row in replay], dtype=int)
    truth = np.asarray([reference[int(subject)] for subject in subjects], dtype=float)
    official = json.loads((data / "dense-benchmark/all/results.json").read_text())
    predictions = {
        "Face Studio": np.asarray([row["ratio"] for row in replay], dtype=float),
    }
    for name in ("uvfacefusion", "vggtface"):
        order = {int(subject): float(value) for subject, value in zip(official[name]["subjects"], official[name]["predictions"], strict=True)}
        if not set(subjects).issubset(order):
            raise ValueError(f"{name} is missing a shared subject")
        predictions["UVFaceFusion" if name == "uvfacefusion" else "VGGTFace"] = np.asarray([order[int(subject)] for subject in subjects])
    folds = json.loads((data / "ratio-comparison-exact/results.json").read_text())["folds"]
    for name in ("UVFaceFusion", "VGGTFace"):
        calibrated = np.empty(len(subjects), dtype=float)
        for fold in folds:
            test = np.isin(subjects, np.asarray(fold, dtype=int))
            train = ~test
            multiplier = np.exp(np.median(np.log(truth[train] / predictions[name][train])))
            calibrated[test] = predictions[name][test] * multiplier
        predictions[f"{name} + fold calibration"] = calibrated
    return truth, predictions


def main(root=Path("research-data")):
    data = Path(root)
    truth, predictions = ast_rows(data)
    baseline_errors = np.abs(predictions["Face Studio"] / truth - 1) * 100
    methods = {}
    for name, values in predictions.items():
        errors = np.abs(values / truth - 1) * 100
        methods[name] = {"summary": summarize(errors)}
        if name != "Face Studio":
            methods[name]["vs_face_studio"] = paired_uncertainty(errors, baseline_errors)
    output = {"dataset": "AST-Face official frozen 97-subject five-photo benchmark",
              "seed": 20261222, "bootstrap_draws": 100000, "methods": methods}
    destination = data / "dense-benchmark/statistical-report.json"
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
