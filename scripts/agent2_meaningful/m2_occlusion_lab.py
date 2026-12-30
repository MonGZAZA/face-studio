#!/usr/bin/env python3
"""Fresh-seed GLR-663 synthetic evaluation of local cross-view occlusion rejection.

The fixed candidate uses a three-sigma Sampson residual normalized by the
per-view detector plus GLR variance. No parameters are learned or tuned on
RDF-232. Inputs and outputs remain inside the Agent 2 research sandbox.
"""
from __future__ import annotations

import json
import secrets
import time
from pathlib import Path

import numpy as np

from gnm_synth_lab import (
    ASSET, EXPR_MODES, VIEWS, camera_set, choose_anchors,
    estimate_pinhole_cameras, expression_fit_variable_projection,
    load_model, project,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/agent2_meaningful"
N_SUBJECTS = 100
SAMpson_Z = 3.0
MAX_GLR_SIGMA_PX = 3.0
BOOTSTRAP_SEED = 20261230
BOOTSTRAP_N = 10_000


def skew(x: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -x[2], x[1]], [x[2], 0.0, -x[0]], [-x[1], x[0], 0.0]])


def sampson_scores(xy: np.ndarray, K: np.ndarray, Rs: np.ndarray, ts: np.ndarray,
                   variance: np.ndarray) -> np.ndarray:
    """Median per-observation normalized Sampson distance across other views."""
    n = xy.shape[1]
    scores = np.zeros((VIEWS, n, VIEWS - 1), dtype=np.float64)
    for i in range(VIEWS):
        slot = 0
        for j in range(VIEWS):
            if i == j:
                continue
            Rji = Rs[j] @ Rs[i].T
            tji = ts[j] - Rji @ ts[i]
            F = np.linalg.inv(K[j]).T @ skew(tji) @ Rji @ np.linalg.inv(K[i])
            xi = np.column_stack((xy[i], np.ones(n)))
            xj = np.column_stack((xy[j], np.ones(n)))
            Fxi = xi @ F.T
            Ft_xj = xj @ F
            numerator = np.sum(xj * Fxi, axis=1) ** 2
            denominator = np.sum(Fxi[:, :2] ** 2, axis=1) + np.sum(Ft_xj[:, :2] ** 2, axis=1)
            d = np.sqrt(numerator / np.maximum(denominator, 1e-12))
            z = d / np.sqrt(np.maximum(variance[i] + variance[j], 1e-8))
            scores[i, :, slot] = z
            slot += 1
    return np.median(scores, axis=2)


def occlusion_regions(xyz: np.ndarray) -> dict[str, np.ndarray]:
    x, y = xyz[:, 0], xyz[:, 1]
    x10, x90 = np.quantile(x, [0.10, 0.90])
    y10, y90 = np.quantile(y, [0.10, 0.90])
    xc, yc = 0.5 * (x10 + x90), 0.5 * (y10 + y90)
    w, h = max(x90 - x10, 1e-6), max(y90 - y10, 1e-6)
    return {
        "glasses_bridge": (np.abs(x - xc) < 0.12*w) & (y > yc - 0.04*h) & (y < yc + 0.20*h),
        "bangs": (y > np.quantile(y, 0.78)) & (np.abs(x-xc) < 0.43*w),
        "beard": y < np.quantile(y, 0.22),
        "hand_shadow": (x > np.quantile(x, 0.68)) & (y > np.quantile(y, 0.25)) & (y < np.quantile(y, 0.62)),
    }


def make_observations(model: dict[str, np.ndarray], rng: np.random.Generator,
                      stress: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    ids = choose_anchors(model, rng, topology="glr663")
    template = model["template_vertex_positions"].astype(np.float64)
    id_coef = rng.normal(0.0, 0.35, model["vertex_identity_basis"].shape[0])
    identity = template + np.einsum("k,kij->ij", id_coef,
                                   model["vertex_identity_basis"].astype(np.float64))
    basis = np.moveaxis(model["expression_basis"][EXPR_MODES][:, ids, :].astype(np.float64), 0, 1)
    coeff = rng.uniform(-0.9, 0.9, (VIEWS, len(EXPR_MODES))) if stress else np.zeros((VIEWS, len(EXPR_MODES)))
    if stress:
        coeff -= coeff.mean(axis=0, keepdims=True)
    K, Rs, ts, focal, yaw = camera_set(rng, (960, 1280))
    target = identity[ids]
    point_sigma = rng.uniform(0.8, 1.8, (VIEWS, len(ids)))
    variance = point_sigma**2 + rng.uniform(0.2, 0.8, point_sigma.shape)
    corrupted = np.zeros_like(variance, dtype=bool)
    region_counts: dict[str, int] = {}
    if stress:
        regions = occlusion_regions(identity[ids])
        names = list(regions)
        order = rng.permutation(VIEWS)
        for view, region_name in zip(order[:4], names):
            m = regions[region_name]
            corrupted[view, m] = True
            # Model higher uncertainty for most occlusions, with one fifth of
            # corrupted points deliberately under-reported to test geometry.
            high = rng.random(int(m.sum())) >= 0.20
            local_var = variance[view, m].copy()
            local_var[high] += rng.uniform(16.0, 36.0, int(high.sum()))
            variance[view, m] = local_var
            region_counts[region_name] = int(m.sum())
    xyz5 = np.stack([target + np.einsum("nkj,k->nj", basis, coeff[v]) for v in range(VIEWS)])
    xy = np.empty((VIEWS, len(ids), 2), dtype=np.float64)
    for v in range(VIEWS):
        xy[v], _ = project(xyz5[v], K[v], Rs[v], ts[v])
        xy[v] += rng.normal(0.0, point_sigma[v, :, None], xy[v].shape)
        if stress and corrupted[v].any():
            xy[v, corrupted[v]] += rng.normal(0.0, 8.0, (int(corrupted[v].sum()), 2))
    meta = {"focalMm": focal.tolist(), "yawDeg": yaw.tolist(),
            "occlusionCountsByRegion": region_counts,
            "corruptedObservations": int(corrupted.sum())}
    return xy, variance, corrupted, target, basis, meta


def one_subject(model: dict[str, np.ndarray], rng: np.random.Generator,
                stress: bool) -> dict:
    xy, variance, truth_mask, target, basis, meta = make_observations(model, rng, stress)
    ids = choose_anchors(model, np.random.default_rng(0), topology="glr663")
    xyz = model["template_vertex_positions"].astype(np.float64)
    precision = 1.0 / np.maximum(variance, 1e-6)
    precision /= max(float(precision.mean()), 1e-12)
    rigid = xyz[ids, 1] >= 0.245
    K0, R0, t0, _ = estimate_pinhole_cameras(xy, model, ids, rigid, (960, 1280), weights=precision)
    score = sampson_scores(xy, K0, R0, t0, variance)
    # Large model variance is itself an observation-quality failure; otherwise
    # dividing Sampson distance by sigma would make the least certain points
    # harder to reject. The second term is a 3 px detector-localization limit.
    keep = (score <= SAMpson_Z) & (variance <= MAX_GLR_SIGMA_PX**2)
    # Keep at least three views for every landmark so the pointwise solver is
    # observable; retain the three smallest normalized residuals if necessary.
    for point in range(keep.shape[1]):
        if keep[:, point].sum() < 3:
            keep[np.argsort(score[:, point])[:3], point] = True
    K1, R1, t1, camera_info = estimate_pinhole_cameras(
        xy, model, ids, rigid, (960, 1280), weights=precision * keep)
    _, base_info, baseline = expression_fit_variable_projection(
        xy, K0, R0, t0, basis, weights=precision)
    candidate, candidate_info, _ = expression_fit_variable_projection(
        xy, K1, R1, t1, basis, weights=precision * keep)
    base_err = np.linalg.norm(baseline - target, axis=1) * 1000.0
    cand_err = np.linalg.norm(candidate - target, axis=1) * 1000.0
    tp = int(np.sum(keep & ~truth_mask))
    fp = int(np.sum(~keep & ~truth_mask))
    fn = int(np.sum(keep & truth_mask))
    tn = int(np.sum(~keep & truth_mask))
    # The names are intentionally explicit: mask keep means classified inlier.
    # Inlier recall and corrupt-observation rejection are reported separately.
    true_inliers = int((~truth_mask).sum())
    true_corrupt = int(truth_mask.sum())
    correctly_kept = int((keep & ~truth_mask).sum())
    correctly_rejected = int((~keep & truth_mask).sum())
    return {
        "baselineRmsMm": float(np.sqrt(np.mean(base_err**2))),
        "candidateRmsMm": float(np.sqrt(np.mean(cand_err**2))),
        "candidateMinusBaselineMm": float(np.sqrt(np.mean(cand_err**2))-np.sqrt(np.mean(base_err**2))),
        "maskInlierRecall": float(correctly_kept/max(true_inliers,1)),
        "corruptObservationRejection": float(correctly_rejected/max(true_corrupt,1)),
        "falseRejectionRate": float(fp/max(true_inliers,1)),
        "keptPerPointMin": int(keep.sum(axis=0).min()),
        "keptPerPointMean": float(keep.sum(axis=0).mean()),
        "sampsonScoreMedian": float(np.median(score)),
        "sampsonScoreP95": float(np.quantile(score,0.95)),
        "cameraFitSuccess": bool(camera_info["success"]),
        "expressionAccepted": bool(candidate_info["expression_accepted"]),
        "baseExpressionAccepted": bool(base_info["expression_accepted"]),
        **meta,
    }


def paired_bootstrap(rows: list[dict]) -> dict:
    d = np.asarray([r["candidateMinusBaselineMm"] for r in rows], dtype=np.float64)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    ix = rng.integers(0, len(d), size=(BOOTSTRAP_N, len(d)))
    means = d[ix].mean(axis=1)
    return {"n": int(len(d)), "meanMm": float(d.mean()), "medianMm": float(np.median(d)),
            "ci95Mm": [float(np.quantile(means, .025)), float(np.quantile(means, .975))],
            "subjectsImproved": int(np.sum(d < 0))}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    root_seed = secrets.randbits(64)
    model = load_model(ASSET)
    start = time.perf_counter()
    conditions = {}
    for offset, (name, stress) in enumerate((("occlusion_stress", True), ("clean_control", False))):
        rng = np.random.default_rng((root_seed + 0x9E3779B97F4A7C15 * (offset + 1)) % (2**64))
        rows = []
        for i in range(N_SUBJECTS):
            rows.append(one_subject(model, rng, stress))
            if (i + 1) % 10 == 0:
                print(f"{name}: generated {i+1}/{N_SUBJECTS} subjects", flush=True)
        conditions[name] = {"subjects": N_SUBJECTS, "rows": rows,
                            "pairedBootstrap": paired_bootstrap(rows),
                            "candidateMinusBaselineMeanMm": float(np.mean([r["candidateMinusBaselineMm"] for r in rows])),
                            "corruptObservationRejectionMean": float(np.mean([r["corruptObservationRejection"] for r in rows])),
                            "falseRejectionRateMean": float(np.mean([r["falseRejectionRate"] for r in rows])),
                            "maskInlierRecallMean": float(np.mean([r["maskInlierRecall"] for r in rows]))}
        print(f"{name}: {conditions[name]['pairedBootstrap']}", flush=True)
    result = {"experiment": "M2_GNM_Synth_local_crossview_sampson_uncertainty_mask",
              "seed": int(root_seed), "topology": "glr663", "views": VIEWS,
              "maskRule": "reject when median cross-view Sampson residual / sqrt(variance_i + variance_j) > 3.0 OR per-view GLR variance > 9 px^2; enforce at least three kept views per point",
              "varianceRule": "per-observation detector variance plus synthetic GLR variance; occlusions raise variance for 80% and are under-reported for 20%",
              "subjectsPerCondition": N_SUBJECTS,
              "conditions": conditions,
              "vaultReads": int(__import__("gnm_synth_lab").VAULT_READ_COUNT),
              "learnedParameterCount": 0, "gpuVramMb": 0,
              "wallClockSeconds": float(time.perf_counter()-start),
              "claimBoundary": "Fresh GNM-Synth only; no RDF-232 or real RGB occlusion evidence; no promoted product behavior."}
    import hashlib
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    digest = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:16]
    path = OUT / f"m2_gnm_synth_{stamp}_{digest}.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"result={path}", flush=True)


if __name__ == "__main__":
    main()
