"""Compare linear and nonlinear identity-shape correction on AST-Face.

The nonlinear candidate is an RBF kernel ridge map from observed PCA identity
coefficients to registered identity coefficients. Selection is nested inside
the same seven subject folds used by the existing linear correction.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from sklearn.kernel_ridge import KernelRidge


N = 468
N3 = N * 3
FOLDS = 7


def canonical(path: Path) -> np.ndarray:
    text = path.read_text(encoding="utf-8")
    start = text.index("CANONICAL_POSITIONS")
    start = text.index("[", start) + 1
    end = text.index("]);", start)
    return np.asarray([float(x) for x in text[start:end].split(",") if x.strip()], dtype=np.float64).reshape(N, 3)


def align_to(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    rigid = np.asarray([1, 4, 5, 6, 168, 197, 195, 9, 151, 10, 33, 133, 263, 362, 234, 454, 127, 356, 123, 352, 98, 327])
    a0 = pred[rigid]; b0 = target[rigid]
    a = a0 - a0.mean(axis=0); b = b0 - b0.mean(axis=0)
    u, _, vh = np.linalg.svd(a.T @ b)
    d = np.eye(3); d[-1, -1] = np.sign(np.linalg.det(u @ vh))
    r = u @ d @ vh
    scale = float(np.sum((a @ r) * b) / max(np.sum(a * a), 1e-12))
    return scale * (pred - a0.mean(axis=0)) @ r + b0.mean(axis=0)


def align_all(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    a0 = pred; b0 = target
    a = a0 - a0.mean(axis=0); b = b0 - b0.mean(axis=0)
    u, _, vh = np.linalg.svd(a.T @ b)
    d = np.eye(3); d[-1, -1] = np.sign(np.linalg.det(u @ vh))
    r = u @ d @ vh
    scale = float(np.sum((a @ r) * b) / max(np.sum(a * a), 1e-12))
    return scale * a @ r + b0.mean(axis=0)


def pca_fit(truth: np.ndarray, k: int = 30):
    mean = truth.mean(axis=0)
    _, _, vh = np.linalg.svd(truth - mean, full_matrices=False)
    comps = vh[: min(k, len(truth) - 1)]
    return mean, comps


def project(x: np.ndarray, mean: np.ndarray, comps: np.ndarray) -> np.ndarray:
    return (x - mean) @ comps.T


def reconstruct(coeff: np.ndarray, mean: np.ndarray, comps: np.ndarray) -> np.ndarray:
    return coeff @ comps + mean


def linear_fit(x: np.ndarray, y: np.ndarray, lam: float):
    # Matches src/research/singleImageCorrection.ts: no coefficient
    # standardization, and lambda is scaled by the number of training rows.
    design = np.c_[x, np.ones(len(x))]
    penalty = np.eye(design.shape[1]) * (lam * len(x) / 100.0); penalty[-1, -1] = 0.0
    beta = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return beta


def linear_predict(model, x):
    return np.c_[x, np.ones(len(x))] @ model


def metrics(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    aligned = np.asarray([align_all(p, t) for p, t in zip(pred, truth, strict=True)])
    d = np.linalg.norm(aligned - truth, axis=2) * 10.0
    nose = d[:, [129, 358]].mean(); eyes = d[:, [133, 362]].mean()
    lower_ids = [152, 175, 199, 200, 18, 17, 379, 378, 377, 148, 152]
    lower = d[:, lower_ids].mean()
    return {"vertex_mean_mm": float(d.mean()), "nose_mean_mm": float(nose),
            "eyes_mean_mm": float(eyes), "lower_face_mean_mm": float(lower)}


def main(root: Path = Path("research-data")) -> None:
    data = Path(root)
    truth = np.fromfile(data / "ast-face/registered.f32", dtype="<f4").reshape(-1, N, 3).astype(np.float64)
    observed = np.fromfile(data / "detector_samples_0_98.f32", dtype="<f4").reshape(-1, N, 3).astype(np.float64)
    meta = json.loads((data / "detector_meta_0_98.json").read_text())
    canon = canonical(Path("src/data/canonicalFace.ts"))
    aligned = np.empty_like(observed)
    face_samples: list[list[int]] = [[] for _ in range(len(truth))]
    for i, item in enumerate(meta):
        face = int(item["face"]); aligned[i] = align_to(observed[i], canon); face_samples[face].append(i)

    linear_pred = np.zeros_like(aligned)
    rbf_pred = np.zeros_like(aligned)
    sample_truth = np.zeros_like(aligned)
    chosen = []
    alphas = (0.01, 0.1, 1.0, 10.0)
    gammas = (1e-3, 1e-2, 1e-1, 1.0)
    for fold in range(FOLDS):
        train_faces = [i for i in range(len(truth)) if i % FOLDS != fold]
        test_faces = [i for i in range(len(truth)) if i % FOLDS == fold]
        train = np.concatenate([np.asarray(face_samples[i]) for i in train_faces])
        mean, comps = pca_fit(truth[train_faces].reshape(len(train_faces), -1), 30)
        truth_coeff = project(truth[train_faces].reshape(len(train_faces), -1), mean, comps)
        obs_coeff = project(aligned[train].reshape(len(train), -1), mean, comps)
        # Each image sample uses the same subject target, matching the current
        # linear correction protocol.
        targets = np.repeat(truth_coeff, [len(face_samples[i]) for i in train_faces], axis=0)
        lin = linear_fit(obs_coeff, targets, 1.0)
        test_indices = np.concatenate([np.asarray(face_samples[i]) for i in test_faces])
        # Predict each held-out image independently, then average only for the
        # reporting subject geometry. This preserves the all-five-sample setup.
        for face in test_faces:
            idx = np.asarray(face_samples[face])
            coeff = linear_predict(lin, project(aligned[idx].reshape(len(idx), -1), mean, comps))
            linear_pred[idx] = reconstruct(coeff, mean, comps).reshape(len(idx), N, 3)
            sample_truth[idx] = truth[face]

        # Nested selection on subject groups inside the training fold.
        train_ids = np.asarray(train_faces)
        inner = train_ids % 3
        scores = []
        for alpha in alphas:
            for gamma in gammas:
                err = []
                for inner_fold in range(3):
                    fit_faces = train_ids[inner != inner_fold]
                    val_faces = train_ids[inner == inner_fold]
                    fit_idx = np.concatenate([np.asarray(face_samples[i]) for i in fit_faces])
                    xfit = project(aligned[fit_idx].reshape(len(fit_idx), -1), mean, comps)
                    yfit = np.repeat(project(truth[fit_faces].reshape(len(fit_faces), -1), mean, comps), [len(face_samples[i]) for i in fit_faces], axis=0)
                    model = KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma).fit(xfit, yfit)
                    for face in val_faces:
                        idx = np.asarray(face_samples[face])
                        coeff = model.predict(project(aligned[idx].reshape(len(idx), -1), mean, comps))
                        pred = reconstruct(coeff, mean, comps).reshape(len(idx), N, 3)
                        err.extend(np.linalg.norm(pred - truth[face][None], axis=2).mean(axis=1).tolist())
                scores.append((float(np.mean(err)), alpha, gamma))
        _, alpha, gamma = min(scores)
        chosen.append({"fold": fold, "alpha": alpha, "gamma": gamma})
        fit = KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma).fit(obs_coeff, targets)
        for face in test_faces:
            idx = np.asarray(face_samples[face])
            coeff = fit.predict(project(aligned[idx].reshape(len(idx), -1), mean, comps))
            rbf_pred[idx] = reconstruct(coeff, mean, comps).reshape(len(idx), N, 3)

    result = {"protocol": "AST-Face; seven subject folds; every detector sample scored independently; PCA rank 30",
              "subjects": len(truth), "samples": len(aligned), "linear": metrics(linear_pred, sample_truth), "rbf": metrics(rbf_pred, sample_truth),
              "rbf_minus_linear_mm": {k: metrics(rbf_pred, sample_truth)[k] - metrics(linear_pred, sample_truth)[k] for k in metrics(sample_truth, sample_truth)},
              "chosen": chosen,
              "note": "RBF kernel ridge is a nonlinear identity correction candidate; no held-out subject labels were used for selection."}
    sample_faces = np.asarray([int(item["face"]) for item in meta])
    linear_aligned = np.asarray([align_all(p, t) for p, t in zip(linear_pred, sample_truth, strict=True)])
    rbf_aligned = np.asarray([align_all(p, t) for p, t in zip(rbf_pred, sample_truth, strict=True)])
    linear_err = np.linalg.norm(linear_aligned - sample_truth, axis=2).mean(axis=1) * 10.0
    rbf_err = np.linalg.norm(rbf_aligned - sample_truth, axis=2).mean(axis=1) * 10.0
    subject_linear = np.asarray([linear_err[sample_faces == face].mean() for face in range(len(truth))])
    subject_rbf = np.asarray([rbf_err[sample_faces == face].mean() for face in range(len(truth))])
    rng = np.random.default_rng(20261223)
    draws = rng.integers(0, len(truth), size=(20000, len(truth)))
    delta_draws = (subject_rbf[draws] - subject_linear[draws]).mean(axis=1)
    result["paired_subject_bootstrap_delta_rbf_minus_linear_mm"] = float(np.mean(subject_rbf - subject_linear))
    result["paired_subject_bootstrap_ci95_mm"] = [float(np.quantile(delta_draws, .025)), float(np.quantile(delta_draws, .975))]
    out = data / "single-image/nonlinear-shape-correction.json"; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
