"""Fit a training-only affine shape-code calibration and score held-out scans."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


def fit_predict(x_train, y_train, x_test, alpha):
    x_scale = StandardScaler().fit(x_train)
    y_mean = y_train.mean(axis=0)
    y_std = y_train.std(axis=0)
    y_std = np.maximum(y_std, 1e-6)
    model = Ridge(alpha=alpha).fit(x_scale.transform(x_train), (y_train - y_mean) / y_std)
    return model.predict(x_scale.transform(x_test)) * y_std + y_mean


def select_alpha(x, y, candidates, splits):
    scores = []
    for alpha in candidates:
        fold_errors = []
        for train, valid in splits:
            prediction = fit_predict(x[train], y[train], x[valid], alpha)
            scale = np.maximum(y[train].std(axis=0), 1e-6)
            fold_errors.append(float(np.mean(((prediction - y[valid]) / scale) ** 2)))
        scores.append(float(np.mean(fold_errors)))
    best = int(np.argmin(scores))
    return candidates[best], scores


def vertex_errors(codes, targets, basis):
    # codes, targets are N x 300, basis is (V, 3, 300), all FLAME units.
    delta = np.einsum("vcs,ns->nvc", basis, codes - targets)
    return np.linalg.norm(delta, axis=2) * 1000


def registered_scan_metrics(codes, rows, center, basis, data):
    result = []
    for code, row in zip(codes, rows, strict=True):
        predicted = center + np.einsum("vcs,s->vc", basis, code)
        with np.load(data / "RealDenseFace-Ava256" / "registrations" /
                     f"{row['source_subject']}.npz") as registration:
            frame_ids = np.asarray(registration["frame_ids"]).astype(str)
            found = np.flatnonzero(frame_ids == str(row["source_frame"]))
            if len(found) != 1:
                raise ValueError(f"Expected one registered frame for {row['source_subject']}")
            target = np.asarray(registration["vertices_world"][int(found[0])], dtype=np.float64)
        x, y = predicted.astype(np.float64), target
        xc, yc = x.mean(0), y.mean(0)
        xx, yy = x - xc, y - yc
        u, singular, vt = np.linalg.svd(xx.T @ yy)
        sign = np.ones(3)
        if np.linalg.det(u @ vt) < 0:
            sign[-1] = -1
        rotation = u @ np.diag(sign) @ vt
        scale = float(np.sum(singular * sign) / np.sum(xx * xx))
        aligned = scale * (x @ rotation) + yc - scale * xc @ rotation
        result.append(np.linalg.norm(aligned - y, axis=1))
    return np.asarray(result)


def summary(errors):
    return {"mean_mm": float(np.mean(errors.mean(axis=1))),
            "median_mm": float(np.mean(np.median(errors, axis=1))),
            "p90_mm": float(np.mean(np.quantile(errors, .9, axis=1)))}


def paired(candidate, baseline, seed):
    delta = np.asarray([np.mean(a) - np.mean(b) for a, b in zip(candidate, baseline, strict=True)])
    rng = np.random.default_rng(seed)
    draws = delta[rng.integers(0, len(delta), size=(20000, len(delta)))].mean(axis=1)
    return {"candidate_minus_baseline_mm": float(delta.mean()),
            "subject_bootstrap_95_ci_mm": [float(np.quantile(draws, .025)),
                                           float(np.quantile(draws, .975))],
            "subjects_improved": int((delta < 0).sum()), "subjects_worsened": int((delta > 0).sum())}


def main() -> None:
    data = Path("research-data")
    record = json.loads((data / "sheap-realdenseface-shape-codes.json").read_text(encoding="utf-8"))
    train_rows, validation_rows = record["splits"]["train"], record["splits"]["validation"]
    if len(train_rows) != 243 or len(validation_rows) != 13:
        raise ValueError("Expected the frozen 243/13 subject train-validation split")
    if set(row["source_subject"] for row in train_rows) & set(row["source_subject"] for row in validation_rows):
        raise ValueError("Train and validation identities overlap")
    x = np.asarray([r["mean_shape_code"] for r in train_rows], dtype=np.float64)
    y = np.asarray([r["aligned_scan_shape_code"] for r in train_rows], dtype=np.float64)
    xv = np.asarray([r["mean_shape_code"] for r in validation_rows], dtype=np.float64)
    yv = np.asarray([r["aligned_scan_shape_code"] for r in validation_rows], dtype=np.float64)
    candidates = [1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0]

    outer = KFold(n_splits=5, shuffle=True, random_state=20261223)
    oof = np.zeros_like(y)
    outer_alphas, outer_scores = [], []
    for fold, (outer_train, outer_test) in enumerate(outer.split(x)):
        inner = KFold(n_splits=4, shuffle=True, random_state=20261224 + fold)
        inner_splits = [(outer_train[a], outer_train[b]) for a, b in inner.split(outer_train)]
        alpha, scores = select_alpha(x, y, candidates, inner_splits)
        outer_alphas.append(alpha)
        outer_scores.append(scores)
        oof[outer_test] = fit_predict(x[outer_train], y[outer_train], x[outer_test], alpha)

    final_splits = list(KFold(n_splits=5, shuffle=True, random_state=20261230).split(x))
    final_alpha, final_scores = select_alpha(x, y, candidates, final_splits)
    corrected = fit_predict(x, y, xv, final_alpha)
    mean_prior = np.broadcast_to(y.mean(axis=0), yv.shape).copy()

    code_root = data / "dense-weights" / "mica.tar"
    _ = code_root  # The extraction manifest already pins this decoder hash.
    with __import__("torch").serialization.safe_globals([
        (__import__("numpy").core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
        __import__("numpy").ndarray, __import__("numpy").dtype,
        __import__("numpy").dtypes.Float32DType, __import__("numpy").dtypes.Float64DType,
        __import__("numpy").dtypes.Int64DType, __import__("numpy").dtypes.Int32DType,
    ]):
        import torch
        mica = torch.load(code_root, map_location="cpu", weights_only=True)["flameModel"]
    center = mica["generator.v_template"].float().numpy()
    basis = mica["generator.shapedirs"][:, :, :300].float().numpy()

    raw_errors = vertex_errors(xv, yv, basis)
    corrected_errors = vertex_errors(corrected, yv, basis)
    prior_errors = vertex_errors(mean_prior, yv, basis)
    oof_errors = vertex_errors(oof, y, basis)
    train_raw_errors = vertex_errors(x, y, basis)
    raw_scan_errors = registered_scan_metrics(xv, validation_rows, center, basis, data)
    ridge_scan_errors = registered_scan_metrics(corrected, validation_rows, center, basis, data)
    prior_scan_errors = registered_scan_metrics(mean_prior, validation_rows, center, basis, data)
    validation_ids = [r["subject"] for r in validation_rows]
    output = {
        "method": "Standardized multi-output ridge calibration of mean five-view SHeaP FLAME identity code",
        "training": {"subjects": len(train_rows), "nested_5x4_subject_cv": True,
                     "alpha_candidates": candidates, "selected_alpha_outer_folds": outer_alphas,
                     "selected_alpha_final": final_alpha, "final_inner_cv_normalized_code_mse": final_scores,
                     "outer_inner_cv_scores": outer_scores,
                     "sheap_baseline_geometry": summary(train_raw_errors),
                     "ridge_nested_oof_geometry": summary(oof_errors),
                     "ridge_oof_shape_codes": {r["subject"]: oof[i].tolist()
                                               for i, r in enumerate(train_rows)},
                     "paired_oof_ridge_minus_raw": paired(oof_errors, train_raw_errors, 20270102)},
        "official_validation": {"subjects": len(validation_rows), "subject_ids": validation_ids,
             "raw_sheap_geometry": summary(raw_errors), "ridge_geometry": summary(corrected_errors),
             "training_mean_shape_prior": summary(prior_errors),
             "paired_ridge_minus_raw": paired(corrected_errors, raw_errors, 20261231),
             "paired_prior_minus_raw": paired(prior_errors, raw_errors, 20270101),
             "registered_scan_similarity_aligned": {
                 "raw_sheap": summary(raw_scan_errors), "ridge": summary(ridge_scan_errors),
                 "training_mean_shape_prior": summary(prior_scan_errors),
                 "paired_ridge_minus_raw": paired(ridge_scan_errors, raw_scan_errors, 20270103),
                 "paired_ridge_minus_training_prior": paired(ridge_scan_errors, prior_scan_errors, 20270104)},
             "predictions": {r["subject"]: {"raw": raw_errors[i].tolist(),
                                              "ridge": corrected_errors[i].tolist(),
                                              "ridge_shape_code": corrected[i].tolist()}
                             for i, r in enumerate(validation_rows)}},
        "caveat": "Metrics compare fitted FLAME identity shapes in a scan-aligned canonical frame; this does not score absolute pose, scale, expressions, the app fusion mesh, or phone transfer.",
    }
    destination = data / "sheap-realdenseface-shape-calibration.json"
    destination.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(destination), "selected_alpha": final_alpha,
                      "validation_raw": output["official_validation"]["raw_sheap_geometry"],
                      "validation_ridge": output["official_validation"]["ridge_geometry"],
                      "ridge_minus_raw": output["official_validation"]["paired_ridge_minus_raw"]}, indent=2))


if __name__ == "__main__":
    main()
