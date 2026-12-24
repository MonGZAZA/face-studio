"""Audit a train-only image-domain fail-safe for the surface-aware corrector.

The gate uses one pooled generic-DINO feature vector per five-view subject and
Ledoit-Wolf Mahalanobis distance. It does not read scan geometry or scan labels.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.covariance import LedoitWolf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
FEATURES = DATA / "skullptor-normal-estimator" / "realdenseface-generic-dinov2-vitb14-lvd142m-features-fp16.npy"
AST_FEATURES = ROOT / "work" / "ast-surface-aware-dinov2-features-fp16.npy"
REAL_ROOT = DATA / "skullptor-realdenseface"
OUT = DATA / "dense-benchmark" / "surface-aware-corrector-ood-gate.json"


def subject_features(path: Path, count: int) -> np.ndarray:
    x = np.load(path, mmap_mode="r")
    expected = count * 5
    if x.shape[0] < expected:
        raise ValueError(f"Feature cache has {x.shape[0]} views; expected at least {expected}")
    # Match the AST cache, whose leading dimensions are subject and view.
    return np.asarray(x[:expected], dtype=np.float32).reshape(count, 5, 768, 18, 18).mean(axis=(1, 3, 4))


def distance(model: LedoitWolf, samples: np.ndarray) -> np.ndarray:
    delta = samples - model.location_
    return np.einsum("ij,jk,ik->i", delta, model.precision_, delta)


def main() -> None:
    train_dirs = sorted((p for p in REAL_ROOT.glob("atrain-*") if p.is_dir()),
                        key=lambda p: int(p.name.split("-")[-1]))
    validation_dirs = sorted((p for p in REAL_ROOT.glob("zvalidation-*") if p.is_dir()),
                             key=lambda p: int(p.name.split("-")[-1]))
    if len(train_dirs) != 243 or len(validation_dirs) != 13:
        raise ValueError(f"Unexpected RealDenseFace split: {len(train_dirs)} train, {len(validation_dirs)} validation")
    features = np.load(FEATURES, mmap_mode="r")
    train = subject_features(FEATURES, len(train_dirs))
    validation = np.asarray(features[len(train_dirs) * 5:(len(train_dirs) + len(validation_dirs)) * 5],
                            dtype=np.float32).reshape(len(validation_dirs), 5, 768, 18, 18).mean(axis=(1, 3, 4))
    ast = np.asarray(np.load(AST_FEATURES, mmap_mode="r"), dtype=np.float32).mean(axis=(1, 3, 4))

    loo = np.empty(len(train), dtype=np.float64)
    for i in range(len(train)):
        keep = np.arange(len(train)) != i
        model = LedoitWolf().fit(train[keep])
        loo[i] = distance(model, train[i:i + 1])[0]
    final = LedoitWolf().fit(train)
    val_d = distance(final, validation)
    ast_d = distance(final, ast)
    thresholds = {}
    for percentile in (95, 99):
        threshold = float(np.quantile(loo, percentile / 100.0))
        thresholds[str(percentile)] = {
            "threshold": threshold,
            "validationFlagged": int(np.sum(val_d > threshold)),
            "validationSubjects": len(validation),
            "validationFlaggedIds": [p.name for p, d in zip(validation_dirs, val_d, strict=True) if d > threshold],
            "astFlagged": int(np.sum(ast_d > threshold)),
            "astSubjects": len(ast),
            "astDistanceQuantiles": {str(q): float(np.quantile(ast_d, q)) for q in (0, .1, .5, .9, 1)},
        }
    result = {
        "method": "mean-pooled generic DINOv2 ViT-B/14 features over five views and 18x18 tokens; Ledoit-Wolf Mahalanobis distance",
        "trainSubjects": len(train),
        "validationSubjects": len(validation),
        "astSubjects": len(ast),
        "calibration": "leave-one-subject-out Mahalanobis distances within the 243 RealDenseFace train subjects; no scan geometry used",
        "thresholds": thresholds,
        "policy": "if distance exceeds the frozen 99th percentile train threshold, retain the uncorrected Face Studio mesh; otherwise the corrector may run",
        "interpretation": "OOD routing audit only; no reconstruction gain is claimed, and AST is a previously used exploratory cohort",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
