#!/usr/bin/env python3
"""Fresh-seed M7 diagnostic: residual-derived per-view uncertainty weighting."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import secrets
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gnm_synth_lab import (ASSET, EXPR_MODES, VIEWS, camera_set,
    expression_fit_variable_projection, load_model, project)

N = 100
BOOT = 10_000
OUT = ROOT / "artifacts/agent2_meaningful"
ATTEMPT = OUT / "m7_residual_weighting_attempt.json"
RESULT = OUT / "m7_residual_weighting_result.json"


def paired_boot(a: np.ndarray, b: np.ndarray, seed: int) -> dict:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(d), size=(BOOT, len(d)))
    means = d[ix].mean(axis=1)
    return {"nSubjects": int(len(d)), "candidateMinusBaselineMeanMm": float(d.mean()),
        "medianMm": float(np.median(d)),
        "ci95Mm": [float(x) for x in np.quantile(means, [0.025, 0.975])],
        "subjectsImproved": int((d < 0).sum()), "perSubjectDeltaMm": d.tolist()}


def pair_tem(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.square((a - b) * 1000.0), axis=(1, 2)) / 2.0)


def one_burst(identity: np.ndarray, anchors: np.ndarray, basis: np.ndarray,
              rng: np.random.Generator, heteroscedastic: bool) -> dict:
    k, rs, ts, focal, yaw = camera_set(rng, (960, 1280))
    if heteroscedastic:
        sigma = rng.uniform(0.55, 3.5, size=VIEWS)
    else:
        sigma = rng.uniform(0.65, 0.95, size=VIEWS)
    coeff = rng.uniform(-0.85, 0.85, size=(VIEWS, len(EXPR_MODES)))
    coeff -= coeff.mean(axis=0, keepdims=True)
    xy = np.empty((VIEWS, len(anchors), 2), dtype=np.float64)
    for v in range(VIEWS):
        points = identity[anchors] + np.einsum("nkj,k->nj", basis, coeff[v])
        xy[v], _ = project(points, k[v], rs[v], ts[v])
        xy[v] += rng.normal(0.0, sigma[v], size=xy[v].shape)
        if heteroscedastic and (v + int(rng.integers(0, 5))) % 5 == 0:
            # Sparse localized occlusion corruption remains below half of a view.
            occluded = rng.choice(len(anchors), max(1, len(anchors) // 40), replace=False)
            xy[v, occluded] += rng.normal(0.0, 8.0, size=(len(occluded), 2))
    base, info, _ = expression_fit_variable_projection(xy, k, rs, ts, basis)
    # Estimate one robust noise scale per view from candidate reprojection
    # residuals. Rayleigh median / 1.1774 estimates isotropic pixel sigma.
    fitted = np.asarray(info["coefficients"], dtype=np.float64)
    sigma_hat = np.empty(VIEWS, dtype=np.float64)
    for v in range(VIEWS):
        points = base + np.einsum("nkj,k->nj", basis, fitted[v])
        uv, _ = project(points, k[v], rs[v], ts[v])
        radius = np.linalg.norm(xy[v] - uv, axis=1)
        sigma_hat[v] = max(float(np.median(radius) / 1.1774100225), 1e-6)
    wv = 1.0 / np.square(sigma_hat)
    wv /= wv.mean()
    weights = np.repeat(wv[:, None], len(anchors), axis=1)
    weighted, weighted_info, _ = expression_fit_variable_projection(
        xy, k, rs, ts, basis, weights=weights)
    return {"baseline": base, "candidate": weighted,
        "sigmaTruePx": sigma.tolist(), "sigmaHatPx": sigma_hat.tolist(),
        "focalMm": float(focal[0]), "yawDeg": yaw.tolist(),
        "expressionAccepted": bool(weighted_info["expression_accepted"])}


def run_condition(model: dict, rng: np.random.Generator, hetero: bool) -> dict:
    anchors = model["glr_663_ids"].astype(np.int64)
    template = model["template_vertex_positions"].astype(np.float64)
    ib = model["vertex_identity_basis"].astype(np.float64)
    eb = model["expression_basis"][EXPR_MODES][:, anchors, :].astype(np.float64)
    basis = np.moveaxis(eb, 0, 1)
    base_a, base_b, cand_a, cand_b, truth, meta = [], [], [], [], [], []
    for i in range(N):
        alpha = rng.normal(0.0, 0.35, size=ib.shape[0])
        identity = template + np.einsum("k,kij->ij", alpha, ib)
        a = one_burst(identity, anchors, basis, rng, hetero)
        b = one_burst(identity, anchors, basis, rng, hetero)
        truth.append(identity[anchors])
        base_a.append(a["baseline"]); base_b.append(b["baseline"])
        cand_a.append(a["candidate"]); cand_b.append(b["candidate"])
        meta.append({"subject": i, "drawA": {k:v for k,v in a.items() if k not in ("baseline", "candidate")},
            "drawB": {k:v for k,v in b.items() if k not in ("baseline", "candidate")}})
        if (i + 1) % 10 == 0:
            print(f"M7 {'stress' if hetero else 'clean'} {i+1}/{N}", flush=True)
    arrays = [np.asarray(x) for x in (base_a, base_b, cand_a, cand_b, truth)]
    ba, bb, ca, cb, truth = arrays
    base_tem, cand_tem = pair_tem(ba, bb), pair_tem(ca, cb)
    neutral = {"baselineRmsMm": float(np.sqrt(np.mean(np.square((np.stack([ba,bb])-truth[None])*1000.0)))),
        "candidateRmsMm": float(np.sqrt(np.mean(np.square((np.stack([ca,cb])-truth[None])*1000.0))))}
    return {"subjects": N, "baselineTemMm": base_tem.tolist(),
        "candidateTemMm": cand_tem.tolist(),
        "stressImprovement": paired_boot(cand_tem, base_tem, int(rng.integers(0, 2**32))),
        "cleanRegression": paired_boot(cand_tem, base_tem, int(rng.integers(0, 2**32))),
        "neutralGeometry": neutral, "draws": meta}


def main() -> None:
    if ATTEMPT.exists() or RESULT.exists():
        raise FileExistsError("M7 synthetic diagnostic is single-run; inspect attempt/result")
    seed = secrets.randbits(64)
    ATTEMPT.write_text(json.dumps({"status":"STARTED","seed":seed,
        "startedUnix":time.time(),"subjectsPerCondition":N},indent=2)+"\n",encoding="utf-8")
    start = time.perf_counter(); model = load_model(ASSET)
    rng_s = np.random.default_rng(seed ^ 0xA517)
    rng_c = np.random.default_rng(seed ^ 0xC0FFEE)
    stress = run_condition(model, rng_s, True)
    clean = run_condition(model, rng_c, False)
    s = stress["stressImprovement"]; c = clean["cleanRegression"]
    passed = bool(s["candidateMinusBaselineMeanMm"] <= -0.06 and
        s["ci95Mm"][1] < 0.0 and c["candidateMinusBaselineMeanMm"] <= 0.01)
    result = {"status":"COMPLETE","experiment":"M7_GNM_Synth_residual_derived_per_view_weighting",
        "seed":int(seed),"topology":"GLR-663","candidate":"per-view inverse variance weights from robust median reprojection residual; no learned parameters",
        "stress":stress,"cleanControl":clean,
        "gate":{"stressImprovementAtMostMinus006Mm":s["candidateMinusBaselineMeanMm"]<=-0.06,
            "stressPairedCiUpperBelowZero":s["ci95Mm"][1]<0.0,
            "cleanRegressionAtMost001Mm":c["candidateMinusBaselineMeanMm"]<=0.01,
            "passed":passed},"wallClockSeconds":float(time.perf_counter()-start),
        "gpuVramMb":0,"learnedParameterCount":0,"candidateFp16Kb":0,
        "browserTsMs":None,"vaultReads":0,
        "claimBoundary":"Fresh GNM-Synth only with exact synthetic camera calibration; no RDF, real-camera, or product claim."}
    RESULT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    ATTEMPT.write_text(json.dumps({"status":"COMPLETE","seed":int(seed),
        "result":str(RESULT.relative_to(ROOT)),"vaultReads":0},indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"seed":int(seed),"stress":s,"clean":c,"gate":result["gate"],
        "wallClockSeconds":result["wallClockSeconds"]},indent=2),flush=True)


if __name__ == "__main__": main()
