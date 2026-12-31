#!/usr/bin/env python3
"""One frozen fresh-seed GNM-Synth test of calibration plus residual weighting."""
from __future__ import annotations

import hashlib
import json
import secrets
import time
from pathlib import Path

import numpy as np

from gnm_synth_lab import (ASSET, VIEWS, VAULT_READ_COUNT, choose_anchors,
                           estimate_pinhole_cameras, load_model, project)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/agent2_meaningful"
N = 100
BOOT = 10_000
ATTEMPT = OUT / "m8_calibrated_residual_weighting_attempt.json"


def cameras(rng: np.random.Generator, stress: bool):
    width, height = 960, 1280
    focal = float(rng.uniform(22.0, 26.0))
    cx = (float(rng.choice([-1.0, 1.0]) * rng.uniform(.05, .08) * width)
          if stress else 0.0)
    K = np.empty((VIEWS, 3, 3), dtype=np.float64)
    yaw = np.deg2rad(np.array([-30, -15, 0, 15, 30]) + rng.normal(0, 1.5, VIEWS))
    Rs, ts = [], []
    for v, angle in enumerate(yaw):
        cp, sp = np.cos(rng.normal(0, np.deg2rad(2))), np.sin(rng.normal(0, np.deg2rad(2)))
        Rp = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float64)
        c, s = np.cos(angle), np.sin(angle)
        Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
        Rs.append(Rp @ Ry)
        ts.append(np.array([rng.normal(0, .012), rng.normal(0, .010), rng.uniform(.28, .40)]))
        K[v] = np.array([[focal / 24 * width, 0, width / 2 + cx],
                         [0, focal / 36 * height, height / 2], [0, 0, 1]], dtype=np.float64)
    return K, np.asarray(Rs), np.asarray(ts), focal, cx, np.rad2deg(yaw)


def triangulate(xy, K, Rs, ts, weights):
    n = xy.shape[1]
    out = np.empty((n, 3), dtype=np.float64)
    eye = np.eye(3)
    for i in range(n):
        A = np.zeros((3, 3)); b = np.zeros(3)
        for v in range(VIEWS):
            p = np.array([(xy[v, i, 0] - K[v, 0, 2]) / K[v, 0, 0],
                          (xy[v, i, 1] - K[v, 1, 2]) / K[v, 1, 1], 1.0])
            d = Rs[v].T @ p; d /= np.linalg.norm(d)
            center = -Rs[v].T @ ts[v]
            P = eye - np.outer(d, d)
            A += weights[v] * P; b += weights[v] * P @ center
        out[i] = np.linalg.solve(A + 1e-12 * eye, b)
    return out


def bootstrap(delta, seed):
    delta = np.asarray(delta, dtype=np.float64)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(delta), size=(BOOT, len(delta)))
    means = delta[ix].mean(axis=1)
    return {"nSubjects": int(len(delta)), "candidateMinusBaselineMeanMm": float(delta.mean()),
            "medianMm": float(np.median(delta)),
            "ci95Mm": [float(x) for x in np.quantile(means, [.025, .975])],
            "subjectsImproved": int(np.sum(delta < 0)), "perSubjectDeltaMm": delta.tolist()}


def one_subject(model, rng, stress):
    ids = choose_anchors(model, rng, topology="glr663")
    template_all = model["template_vertex_positions"].astype(np.float64)
    identity_modes = model["vertex_identity_basis"].astype(np.float64)
    alpha = rng.normal(0, .35, identity_modes.shape[0])
    identity = template_all + np.einsum("k,kij->ij", alpha, identity_modes)
    target = identity[ids]
    K, R, t, focal, cx, yaw = cameras(rng, stress)
    sigma = (rng.uniform(.55, 3.5, VIEWS) if stress else rng.uniform(.65, .95, VIEWS))
    xy = np.empty((VIEWS, len(ids), 2), dtype=np.float64)
    for v in range(VIEWS):
        xy[v], _ = project(target, K[v], R[v], t[v])
        xy[v] += rng.normal(0, sigma[v], xy[v].shape)
        if stress:
            outliers = rng.choice(len(ids), max(1, len(ids) // 40), replace=False)
            xy[v, outliers] += rng.normal(0, 8.0, size=(len(outliers), 2))

    rigid = template_all[ids, 1] >= .245
    K0, R0, t0, info0 = estimate_pinhole_cameras(
        xy, model, ids, rigid, (960, 1280), fit_cx_offset=True)
    rigid_ids = ids[rigid]
    canonical_rigid = template_all[rigid_ids]
    # Median radial residual is a robust per-view scale proxy; Rayleigh's
    # median-to-sigma conversion is fixed at 1.1774100225.
    sigma_hat = np.empty(VIEWS)
    for v in range(VIEWS):
        uv, _ = project(canonical_rigid + np.einsum(
            "k,kij->ij", np.asarray(info0["identity_coefficients"]), identity_modes[:, rigid_ids]),
            K0[v], R0[v], t0[v])
        radius = np.linalg.norm(xy[v, rigid] - uv, axis=1)
        sigma_hat[v] = max(float(np.median(radius) / 1.1774100225), 1e-6)
    view_weights = 1.0 / np.square(sigma_hat)
    view_weights /= view_weights.mean()
    point_weights = np.repeat(view_weights[:, None], len(ids), axis=1)
    K1, R1, t1, info1 = estimate_pinhole_cameras(
        xy, model, ids, rigid, (960, 1280), weights=point_weights, fit_cx_offset=True)
    baseline = triangulate(xy, K0, R0, t0, np.ones(VIEWS))
    candidate = triangulate(xy, K1, R1, t1, view_weights)
    e0 = float(np.sqrt(np.mean(np.sum((baseline - target) ** 2, axis=1))) * 1000)
    e1 = float(np.sqrt(np.mean(np.sum((candidate - target) ** 2, axis=1))) * 1000)
    width = float(np.quantile(target[:, 0], .95) - np.quantile(target[:, 0], .05)) * 1000
    w0 = float(np.quantile(baseline[:, 0], .95) - np.quantile(baseline[:, 0], .05)) * 1000
    w1 = float(np.quantile(candidate[:, 0], .95) - np.quantile(candidate[:, 0], .05)) * 1000
    return {"baselineRmsMm": e0, "candidateRmsMm": e1, "deltaMm": e1 - e0,
            "trueFocalMm": focal, "baselineFocalMm": info0["focal_mm_estimate"],
            "candidateFocalMm": info1["focal_mm_estimate"], "trueCxOffsetPx": cx,
            "baselineCxOffsetPx": info0["cx_offset_px"],
            "candidateCxOffsetPx": info1["cx_offset_px"], "sigmaTruePx": sigma.tolist(),
            "sigmaHatPx": sigma_hat.tolist(), "viewWeights": view_weights.tolist(),
            "faceWidthTrueMm": width, "faceWidthBaselineErrorMm": w0 - width,
            "faceWidthCandidateErrorMm": w1 - width,
            "fitRmsBaselinePx": info0["fit_rms_px"], "fitRmsCandidatePx": info1["fit_rms_px"],
            "fitSuccessBaseline": info0["success"], "fitSuccessCandidate": info1["success"],
            "wideOffAxis": stress, "yawDeg": yaw.tolist()}


def condition(model, seed, stress):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(N):
        rows.append(one_subject(model, rng, stress))
        if (i + 1) % 10 == 0:
            print(f"M8 {'stress' if stress else 'clean'} {i+1}/{N}", flush=True)
    delta = np.asarray([r["deltaMm"] for r in rows])
    return {"subjects": N, "rows": rows,
            "pairedRmsBootstrap": bootstrap(delta, seed ^ 0xB007),
            "meanFaceWidthAbsErrorBaselineMm": float(np.mean([abs(r["faceWidthBaselineErrorMm"]) for r in rows])),
            "meanFaceWidthAbsErrorCandidateMm": float(np.mean([abs(r["faceWidthCandidateErrorMm"]) for r in rows]))}


def main():
    if ATTEMPT.exists():
        raise FileExistsError(f"M8 single frozen run already consumed: {ATTEMPT}")
    root_seed = secrets.randbits(64)
    ATTEMPT.write_text(json.dumps({"status": "STARTED", "seed": root_seed,
                                   "subjectsPerCondition": N, "startedUnix": time.time(),
                                   "vaultReads": 0}, indent=2) + "\n", encoding="utf-8")
    start = time.perf_counter()
    model = load_model(ASSET)
    stress = condition(model, root_seed ^ 0xA517, True)
    clean = condition(model, root_seed ^ 0xC0FFEE, False)
    s = stress["pairedRmsBootstrap"]; c = clean["pairedRmsBootstrap"]
    passed = bool(s["candidateMinusBaselineMeanMm"] <= -.06 and s["ci95Mm"][1] < 0 and
                  c["candidateMinusBaselineMeanMm"] <= .01)
    result = {"status": "COMPLETE", "experiment": "M8_GNM_Synth_calibration_then_residual_weighting",
              "seed": int(root_seed), "topology": "GLR-663", "subjectsPerCondition": N,
              "candidate": "shared focal and horizontal principal-point calibration from rigid upper-face GNM correspondences; per-view inverse robust residual-variance weighting; weighted ray fusion; zero learned parameters",
              "baseline": "same focal/principal-point camera fit and ray fusion with equal view weights",
              "stress": stress, "cleanControl": clean,
              "gate": {"stressImprovementAtMostMinus006Mm": s["candidateMinusBaselineMeanMm"] <= -.06,
                       "stressPairedCiUpperBelowZero": s["ci95Mm"][1] < 0,
                       "cleanRegressionAtMost001Mm": c["candidateMinusBaselineMeanMm"] <= .01,
                       "passed": passed},
              "wallClockSeconds": float(time.perf_counter() - start), "gpuVramMb": 0,
              "learnedParameterCount": 0, "candidateFp16Kb": 0, "browserTsMs": None,
              "vaultReads": 0,
              "claimBoundary": "Fresh GNM-Synth pinhole simulation only. It is not real-camera, RDF-232, production, or device evidence."}
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    digest = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:16]
    path = OUT / f"m8_gnm_synth_{stamp}_{digest}.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    ATTEMPT.write_text(json.dumps({"status": "COMPLETE", "seed": int(root_seed),
                                   "result": str(path.relative_to(ROOT)), "gatePassed": passed,
                                   "wallClockSeconds": result["wallClockSeconds"],
                                   "vaultReads": 0}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"result": str(path), "gate": result["gate"],
                      "stress": s, "clean": c,
                      "wallClockSeconds": result["wallClockSeconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
