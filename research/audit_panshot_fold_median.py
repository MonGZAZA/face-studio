"""Audit leave-one-subject-out median ratio calibration on Pan Shot.

Reads the saved subject-level predictions from the nested Pan Shot evaluator,
reconstructs each held-out prediction using the other subjects only, and
compares it with the frozen Face Studio replay under both midpoint and
annotated-reference-interval uncertainty.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def main(root: Path = Path("research-data")) -> dict:
    source = root / "endpoint-panshot-subject-cv.json"
    rows = json.loads(source.read_text(encoding="utf-8"))["rows"]
    raw = np.asarray([row["raw"] for row in rows], dtype=float)
    truth = np.asarray([row["truth"] for row in rows], dtype=float)
    app = np.asarray([row["app"] for row in rows], dtype=float)
    intervals = np.asarray([row["interval"] for row in rows], dtype=float)

    # Each held-out person is excluded from the median correction estimate.
    prediction = np.empty(len(rows), dtype=float)
    for held in range(len(rows)):
        keep = np.arange(len(rows)) != held
        log_correction = np.median(np.log(truth[keep] / raw[keep]))
        prediction[held] = raw[held] * np.exp(log_correction)

    def errors(estimate: np.ndarray, reference: np.ndarray) -> np.ndarray:
        return np.abs(estimate / reference - 1.0) * 100.0

    point_delta = errors(prediction, truth) - errors(app, truth)
    bootstrap_rng = np.random.default_rng(20261231)
    bootstrap_ids = bootstrap_rng.integers(0, len(rows), size=(100_000, len(rows)))
    subject_bootstrap = point_delta[bootstrap_ids].mean(axis=1)

    interval_rng = np.random.default_rng(20261230)
    reference_samples = interval_rng.uniform(
        intervals[:, 0], intervals[:, 1], size=(100_000, len(rows))
    )
    interval_delta = (
        errors(prediction[None, :], reference_samples)
        - errors(app[None, :], reference_samples)
    ).mean(axis=1)

    result = {
        "protocol": (
            "Leave-one-subject-out median log-ratio calibration; each held-out "
            "prediction uses only the other 14 Pan Shot subjects. Compared with "
            "the frozen Face Studio replay and sampled reference intervals."
        ),
        "subjects": len(rows),
        "fold_median_mape_percent": float(errors(prediction, truth).mean()),
        "face_studio_mape_percent": float(errors(app, truth).mean()),
        "raw_uvfacefusion_mape_percent": float(errors(raw, truth).mean()),
        "fold_median_minus_face_studio_point_mean_pp": float(point_delta.mean()),
        "fold_median_minus_face_studio_subject_bootstrap_ci95_pp": [
            float(np.quantile(subject_bootstrap, 0.025)),
            float(np.quantile(subject_bootstrap, 0.975)),
        ],
        "fold_median_minus_face_studio_reference_interval_mean_pp": float(
            interval_delta.mean()
        ),
        "fold_median_minus_face_studio_reference_interval_ci95_pp": [
            float(np.quantile(interval_delta, 0.025)),
            float(np.quantile(interval_delta, 0.975)),
        ],
        "fold_median_wins_at_midpoint": int(np.sum(point_delta < 0)),
        "predictions": [float(value) for value in prediction],
        "subject_deltas_pp": [float(value) for value in point_delta],
    }
    destination = root / "endpoint-panshot-fold-median-audit.json"
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ("predictions", "subject_deltas_pp")}, indent=2))
    return result


if __name__ == "__main__":
    main()
