"""Evaluate unlabeled target-domain feature alignment for endpoint correction.

The AST-trained head is frozen.  RealDenseFace labels/scans are used only for
the final evaluation, never for estimating the alignment.  The alignment maps
each target feature to the AST feature distribution using per-coordinate mean
and standard deviation (a deliberately conservative CORAL-lite baseline).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_learned_multiview_correction import ast_cases, ridge_fit, ridge_predict


def bootstrap_delta(before: np.ndarray, after: np.ndarray, seed: int = 8127) -> list[float]:
    delta = after - before
    rng = np.random.default_rng(seed)
    draws = rng.choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1)
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def main(root: Path = Path("research-data")) -> None:
    data = Path(root)
    transfer = json.loads((data / "realdenseface-av256-endpoint-transfer.json").read_text(encoding="utf-8"))
    rows = transfer["rows"]
    ext_x = np.asarray([r["feature"] for r in rows], dtype=float)
    raw = np.asarray([r["raw_uvfacefusion"] for r in rows], dtype=float)
    truth = np.asarray([r["reference"] for r in rows], dtype=float)

    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion" / "assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    anchors = reference_anchors(template, faces, uvs)
    ast = ast_cases(data, detector, template, faces, uvs, anchors)
    ast_x = np.asarray([r["feature"] for r in ast], dtype=float)
    ast_y = np.asarray([np.log(r["truth"] / r["raw"]) for r in ast], dtype=float)
    model = ridge_fit(ast_x, ast_y, 10.0)

    raw_err = np.abs(raw / truth - 1.0) * 100.0
    direct = raw * np.exp(ridge_predict(model, ext_x))
    direct_err = np.abs(direct / truth - 1.0) * 100.0

    # Unlabeled, diagonal moment alignment.  Small target cohorts make a full
    # covariance CORAL transform unstable; this version has no matrix inverse.
    source_mean, source_std = ast_x.mean(0), ast_x.std(0)
    target_mean, target_std = ext_x.mean(0), ext_x.std(0)
    source_std[source_std < 1e-8] = 1.0
    target_std[target_std < 1e-8] = 1.0
    aligned_x = (ext_x - target_mean) / target_std * source_std + source_mean
    aligned = raw * np.exp(ridge_predict(model, aligned_x))
    aligned_err = np.abs(aligned / truth - 1.0) * 100.0

    output = {
        "dataset": "RealDenseFace-Ava256",
        "reference_protocol": "UVFaceFusion-to-RealDenseFace UV vertical-origin conversion v'=1-v; projection-order check passed all 65 selected views",
        "training_dataset": "AST-Face",
        "subjects": len(rows),
        "lambda": 10.0,
        "alignment": "unlabeled diagonal moment alignment: target feature mean/std mapped to AST mean/std",
        "raw_mape_percent": float(raw_err.mean()),
        "direct_ast_transfer_mape_percent": float(direct_err.mean()),
        "aligned_ast_transfer_mape_percent": float(aligned_err.mean()),
        "direct_minus_raw_pp": float((direct_err - raw_err).mean()),
        "aligned_minus_raw_pp": float((aligned_err - raw_err).mean()),
        "aligned_minus_direct_pp": float((aligned_err - direct_err).mean()),
        "aligned_minus_direct_bootstrap_ci95_pp": bootstrap_delta(direct_err, aligned_err),
        "rows": [
            {"subject": int(r["subject"]), "raw_error_percent": float(raw_err[i]),
             "direct_error_percent": float(direct_err[i]),
             "aligned_error_percent": float(aligned_err[i])}
            for i, r in enumerate(rows)
        ],
    }
    path = data / "realdenseface-av256-unsupervised-alignment.json"
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
