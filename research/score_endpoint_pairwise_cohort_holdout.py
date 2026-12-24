"""Leave-one-real-scan-cohort-out evaluation for the pairwise endpoint head."""
import json
from pathlib import Path

import numpy as np

import score_endpoint_offset_head as endpoint
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_endpoint_pairwise_head import pairwise_base
from score_endpoint_set_invariant import set_invariant_base


def paired_bootstrap(delta, seed=20261224, draws=100000):
    delta = np.asarray(delta, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(delta), size=(draws, len(delta)))
    values = delta[indices].mean(axis=1)
    return [float(np.quantile(values, .025)), float(np.quantile(values, .975))]


def evaluate_method(rows, cohorts, lam):
    per_cohort = {}
    all_deltas = []
    all_raw = []
    all_endpoint = []
    for held_out in cohorts:
        train = [row for row in rows if row["dataset"] != held_out]
        test = [row for row in rows if row["dataset"] == held_out]
        model = endpoint.ridge_fit(np.asarray([r["feature"] for r in train]),
                                   np.asarray([r["target_delta"] for r in train]), lam)
        predictions = endpoint.corrected_ratios(model, test)
        truth = np.asarray([row["truth_ratio"] for row in test])
        raw = np.asarray([row["raw"] for row in test])
        endpoint_error = np.abs(predictions / truth - 1) * 100
        raw_error = np.abs(raw / truth - 1) * 100
        deltas = endpoint_error - raw_error
        all_deltas.extend(deltas.tolist()); all_raw.extend(raw_error.tolist()); all_endpoint.extend(endpoint_error.tolist())
        per_cohort[held_out] = {
            "train_subjects": len(train), "test_subjects": len(test),
            "raw_mape_percent": float(raw_error.mean()),
            "endpoint_mape_percent": float(endpoint_error.mean()),
            "delta_mape_pp": float(deltas.mean()),
            "subjects": [row["subject"] for row in test],
        }
    all_deltas = np.asarray(all_deltas)
    return {
        "overall_raw_mape_percent": float(np.mean(all_raw)),
        "overall_endpoint_mape_percent": float(np.mean(all_endpoint)),
        "overall_delta_mape_pp": float(all_deltas.mean()),
        "overall_bootstrap_ci95_pp": paired_bootstrap(all_deltas),
        "per_cohort": per_cohort,
    }


def main(root=Path("research-data"), lam=0.1):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy")
    anchors = reference_anchors(template, faces, uvs)
    endpoint.base_case = lambda *args: pairwise_base(*args)
    pairwise_rows = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    endpoint.base_case = lambda *args: set_invariant_base(*args)
    pooled_rows = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    if len(pairwise_rows) != len(pooled_rows) or [r["subject"] for r in pairwise_rows] != [r["subject"] for r in pooled_rows]:
        raise ValueError("feature extractors produced different row orders")
    rows = pairwise_rows
    cohorts = sorted({row["dataset"] for row in rows})
    if len(cohorts) < 3:
        raise ValueError("Need at least three cohorts")
    output = {
        "lambda": float(lam), "rows": len(rows), "cohorts": cohorts,
        "selection": "fixed lambda chosen before cohort holdout; no held-out labels used",
        "pairwise": evaluate_method(pairwise_rows, cohorts, lam),
        "set_invariant": evaluate_method(pooled_rows, cohorts, lam),
    }
    destination = data / "endpoint-pairwise-cohort-holdout.json"
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
