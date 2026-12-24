"""Evaluate endpoint correction on held-out real-scan subjects.

The model is trained from the existing real-scan endpoint rows, but every
reported prediction is leave-one-subject-out.  Pan Shot is not used here; it
remains an external transfer cohort.
"""
import json
from pathlib import Path

import numpy as np

import score_endpoint_offset_head as endpoint
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors


def paired_stats(method_errors, baseline_errors, seed=20261223, draws=100000):
    method_errors = np.asarray(method_errors, dtype=float)
    baseline_errors = np.asarray(baseline_errors, dtype=float)
    delta = method_errors - baseline_errors
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(delta), size=(draws, len(delta)))
    bootstrap = delta[indices].mean(axis=1)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(draws, len(delta)))
    null = (delta[None] * signs).mean(axis=1)
    observed = float(delta.mean())
    return {
        "delta_mape_pp": observed,
        "bootstrap_ci95_pp": [float(np.quantile(bootstrap, .025)), float(np.quantile(bootstrap, .975))],
        "paired_sign_flip_p": float((np.count_nonzero(np.abs(null) >= abs(observed)) + 1) / (draws + 1)),
    }


def main(root=Path("research-data")):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy")
    anchors = reference_anchors(template, faces, uvs)
    rows = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    if len(rows) < 3:
        raise ValueError("Need at least three real-scan subjects for held-out evaluation")

    lambdas = (0.01, 0.1, 1.0, 10.0, 100.0)
    by_lambda = {}
    for lam in lambdas:
        predicted = []
        for index, target in enumerate(rows):
            train = [row for i, row in enumerate(rows) if i != index]
            model = endpoint.ridge_fit(np.asarray([r["feature"] for r in train]),
                                       np.asarray([r["target_delta"] for r in train]), lam)
            predicted.append(endpoint.corrected_ratios(model, [target])[0])
        predicted = np.asarray(predicted)
        truth = np.asarray([row["truth_ratio"] for row in rows])
        raw = np.asarray([row["raw"] for row in rows])
        method_errors = np.abs(predicted / truth - 1) * 100
        baseline_errors = np.abs(raw / truth - 1) * 100
        by_lambda[str(lam)] = {
            "endpoint_mape_percent": float(method_errors.mean()),
            "raw_uvfacefusion_mape_percent": float(baseline_errors.mean()),
            "endpoint_minus_raw_pp": float(method_errors.mean() - baseline_errors.mean()),
            "paired_uncertainty": paired_stats(method_errors, baseline_errors),
            "subject_errors_percent": [
                {"dataset": row["dataset"], "subject": row["subject"],
                 "raw": float(baseline_errors[i]), "endpoint": float(method_errors[i])}
                for i, row in enumerate(rows)
            ],
        }
    chosen = min(lambdas, key=lambda value: by_lambda[str(value)]["endpoint_mape_percent"])
    output = {
        "rows": len(rows),
        "cohorts": sorted({row["dataset"] for row in rows}),
        "selection": "minimum leave-one-subject-out MAPE across the predeclared ridge grid",
        "chosen_lambda": float(chosen),
        "results": by_lambda,
    }
    destination = data / "endpoint-real-holdout.json"
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
