"""Subject-held-out fusion of sparse AST landmarks and RealDenseFace endpoints.

This is a cue-level experiment, not the official RealDenseFace FLAME fit.  It
tests whether the released dense coordinate/depth prior adds information to the
existing sparse landmark ratio on the same AST-Face subjects.  Every model is
fit inside seven subject folds; no held-out ratio is used for calibration.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


N = 468
N3 = N * 3
NOSE = (129, 358)
EYES = (133, 362)


def kabsch_align(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Similarity-align pred to truth with row-vector points."""
    a = pred - pred.mean(axis=0)
    b = truth - truth.mean(axis=0)
    u, s, vh = np.linalg.svd(a.T @ b)
    d = np.eye(3)
    d[-1, -1] = np.sign(np.linalg.det(u @ vh))
    r = u @ d @ vh
    scale = float(np.sum((a @ r) * b) / max(np.sum(a * a), 1e-12))
    return scale * (pred - pred.mean(axis=0)) @ r + truth.mean(axis=0)


def ratio(points: np.ndarray) -> float:
    return float(np.linalg.norm(points[NOSE[0]] - points[NOSE[1]]) /
                 max(np.linalg.norm(points[EYES[0]] - points[EYES[1]]), 1e-9))


def ridge_fit(x: np.ndarray, y: np.ndarray, lam: float):
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    z = (x - mean) / scale
    design = np.c_[np.ones(len(z)), z]
    penalty = np.eye(design.shape[1]) * lam
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(design.T @ design + penalty, design.T @ np.log(np.maximum(y, 1e-8)))
    return mean, scale, beta


def ridge_predict(model, x: np.ndarray) -> np.ndarray:
    mean, scale, beta = model
    return np.exp(np.c_[np.ones(len(x)), (x - mean) / scale] @ beta)


def mape(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(np.abs(pred / truth - 1.0)) * 100.0)


def main(root: Path = Path("research-data")) -> None:
    data = Path(root)
    registered = np.fromfile(data / "ast-face/registered.f32", dtype="<f4").reshape(-1, N, 3).astype(np.float64)
    detector = np.fromfile(data / "detector_samples_0_98.f32", dtype="<f4").reshape(-1, N, 3).astype(np.float64)
    meta = json.loads((data / "detector_meta_0_98.json").read_text())
    dense = json.loads((data / "realdenseface-endpoint-benchmark.json").read_text())
    dense_by_subject = {int(row["subject"]): row for row in dense["rows"]}

    rows = []
    for subject in range(len(registered)):
        samples = [i for i, item in enumerate(meta) if int(item["face"]) == subject]
        if not samples or subject + 1 not in dense_by_subject:
            continue
        # The first detector sample is the fixed near-frontal AST input used by
        # the dense-prior benchmark.  The truth is the registered mesh.
        observed = kabsch_align(detector[samples[0]], registered[subject])
        truth = ratio(registered[subject])
        sparse = ratio(observed)
        dense_row = dense_by_subject[subject + 1]
        dense_points = np.asarray(dense_row["points"], dtype=np.float64)
        dense_features = np.r_[dense_points.ravel(), float(dense_row["prediction"])]
        rows.append({"subject": subject, "truth": truth, "sparse": sparse,
                     "dense": float(dense_row["prediction"]), "dense_features": dense_features})

    truth = np.asarray([r["truth"] for r in rows])
    sparse = np.asarray([r["sparse"] for r in rows])
    dense_raw = np.asarray([r["dense"] for r in rows])
    dense_x = np.asarray([r["dense_features"] for r in rows])
    x_combined = np.c_[np.log(np.maximum(sparse, 1e-8)), dense_x]
    folds = np.asarray([r["subject"] % 7 for r in rows])
    candidates = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
    outputs = {name: np.zeros(len(rows)) for name in ("sparse_calibrated", "dense_calibrated", "dense_features", "combined")}
    chosen = {name: [] for name in ("dense_features", "combined")}
    for fold in range(7):
        test = folds == fold
        train = ~test
        # Scalar fold calibration, fit only on training subjects.
        outputs["sparse_calibrated"][test] = sparse[test] * np.median(truth[train] / sparse[train])
        outputs["dense_calibrated"][test] = dense_raw[test] * np.median(truth[train] / dense_raw[train])
        # Select each ridge penalty using deterministic inner folds inside the
        # outer training subjects.  The combined model includes both cues.
        train_ids = np.flatnonzero(train)
        inner = np.asarray([i % 3 for i in range(len(train_ids))])
        for name, x in (("dense_features", dense_x), ("combined", x_combined)):
            scores = []
            for lam in candidates:
                err = []
                for inner_fold in range(3):
                    itrain = train_ids[inner != inner_fold]
                    ival = train_ids[inner == inner_fold]
                    pred = ridge_predict(ridge_fit(x[itrain], truth[itrain], lam), x[ival])
                    err.extend(np.abs(pred / truth[ival] - 1.0).tolist())
                scores.append(np.mean(err))
            lam = candidates[int(np.argmin(scores))]
            chosen[name].append(lam)
            outputs[name][test] = ridge_predict(ridge_fit(x[train], truth[train], lam), x[test])

    result = {
        "protocol": "AST-Face registered meshes; first detector sample per subject; seven subject folds; nested inner-fold lambda selection",
        "subjects": len(rows),
        "mape_percent": {"sparse_uncorrected": mape(sparse, truth),
                         "dense_uncorrected": mape(dense_raw, truth),
                         **{name: mape(pred, truth) for name, pred in outputs.items()}},
        "chosen_lambdas": chosen,
        "rows": [{"subject": r["subject"], "truth": r["truth"], "sparse": r["sparse"], "dense": r["dense"]}
                 for r in rows],
        "note": "RealDenseFace is sampled at endpoint UV locations; this is not its official FLAME/Gauss-Newton reconstruction.",
    }
    output = data / "single-image/dense-sparse-fusion.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"subjects": result["subjects"], "mape_percent": result["mape_percent"],
                      "chosen_lambdas": result["chosen_lambdas"]}, indent=2))


if __name__ == "__main__":
    main()
