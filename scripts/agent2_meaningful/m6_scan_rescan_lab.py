#!/usr/bin/env python3
"""Fresh-subject synthetic scan-rescan repeatability diagnostic (M6).

Two independent five-view camera/expression/noise draws are made for each
unchanged GNM identity. Exact synthetic cameras are supplied to the geometric
solver so this is an upper-bound diagnostic, not real-phone evidence.
"""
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

N_SUBJECTS = 100
BOOTSTRAPS = 10_000
OUT_DIR = ROOT / "artifacts/agent2_meaningful"
ATTEMPT = OUT_DIR / "m6_scan_rescan_attempt.json"
RESULT = OUT_DIR / "m6_scan_rescan_result.json"


def icc2_1(x: np.ndarray) -> float:
    """Two-way random, absolute-agreement, single-measure ICC(2,1)."""
    n, k = x.shape
    if n < 3 or k != 2 or not np.isfinite(x).all():
        return float("nan")
    gm = x.mean()
    row = x.mean(1)
    col = x.mean(0)
    ms_subject = k * np.square(row - gm).sum() / (n - 1)
    ms_visit = n * np.square(col - gm).sum() / (k - 1)
    residual = x - row[:, None] - col[None, :] + gm
    ms_error = np.square(residual).sum() / ((n - 1) * (k - 1))
    den = ms_subject + (k - 1) * ms_error + k * (ms_visit - ms_error) / n
    return float((ms_subject - ms_error) / den) if den > 1e-15 else float("nan")


def summarize_tem(a: np.ndarray, b: np.ndarray, seed: int) -> dict:
    # Per subject MSE is averaged over all anchor xyz coordinates. TEM uses
    # the standard single-measure repeatability conversion SD(diff)/sqrt(2).
    d2 = np.mean(np.square((a - b) * 1000.0), axis=(1, 2))
    per_subject = np.sqrt(d2 / 2.0)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(a), size=(BOOTSTRAPS, len(a)))
    boot = np.sqrt(d2[ix].mean(axis=1) / 2.0)
    return {"nSubjects": int(len(a)), "temMm": float(np.sqrt(d2.mean() / 2.0)),
        "ci95Mm": [float(v) for v in np.quantile(boot, [0.025, 0.975])],
        "medianPerSubjectTemMm": float(np.median(per_subject)),
        "subjects": per_subject.tolist()}


def descriptors(points: np.ndarray) -> dict[str, float]:
    centered = points - points.mean(axis=0, keepdims=True)
    q = np.quantile(points, [0.05, 0.95], axis=0)
    return {"widthMm": float((q[1, 0] - q[0, 0]) * 1000),
        "heightMm": float((q[1, 1] - q[0, 1]) * 1000),
        "depthSpanMm": float((q[1, 2] - q[0, 2]) * 1000),
        "rmsRadiusMm": float(np.sqrt(np.mean(np.sum(centered ** 2, axis=1))) * 1000)}


def metric_iccs(rows_a: list[dict], rows_b: list[dict], seed: int) -> dict:
    names = tuple(rows_a[0])
    rng = np.random.default_rng(seed)
    out = {}
    for name in names:
        ratings = np.column_stack(([r[name] for r in rows_a], [r[name] for r in rows_b]))
        value = icc2_1(ratings)
        ix = rng.integers(0, len(ratings), size=(BOOTSTRAPS, len(ratings)))
        samples = np.asarray([icc2_1(ratings[q]) for q in ix], dtype=np.float64)
        samples = samples[np.isfinite(samples)]
        out[name] = {"icc2_1": value,
            "ci95": ([float(v) for v in np.quantile(samples, [0.025, 0.975])]
                     if len(samples) else None)}
    return out


def burst(model: dict, identity: np.ndarray, anchors: np.ndarray,
          basis: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, dict]:
    k, rs, ts, focal, yaw = camera_set(rng, (960, 1280))
    coeff = rng.uniform(-0.85, 0.85, size=(VIEWS, len(EXPR_MODES)))
    coeff -= coeff.mean(axis=0, keepdims=True)
    sigma = float(rng.uniform(0.7, 1.8))
    xy = np.empty((VIEWS, len(anchors), 2), dtype=np.float64)
    for v in range(VIEWS):
        points = identity[anchors] + np.einsum("nkj,k->nj", basis, coeff[v])
        xy[v], _ = project(points, k[v], rs[v], ts[v])
        xy[v] += rng.normal(0, sigma, size=xy[v].shape)
    candidate, info, baseline = expression_fit_variable_projection(xy, k, rs, ts, basis)
    return baseline, candidate, {"focalMm": float(focal[0]), "yawDeg": yaw.tolist(),
        "noiseSigmaPx": sigma, "expressionAccepted": bool(info["expression_accepted"]),
        "expressionDeltaBic": float(info["delta_bic_expression_minus_static"])}


def main() -> None:
    if ATTEMPT.exists() or RESULT.exists():
        raise FileExistsError("M6 diagnostic is single-run; inspect its attempt/result files")
    root_seed = secrets.randbits(64)
    ATTEMPT.write_text(json.dumps({"status": "STARTED", "seed": root_seed,
        "startedUnix": time.time(), "subjects": N_SUBJECTS}, indent=2) + "\n", encoding="utf-8")
    start = time.perf_counter()
    model = load_model(ASSET)
    anchors = model["glr_663_ids"].astype(np.int64)
    template = model["template_vertex_positions"].astype(np.float64)
    identity_basis = model["vertex_identity_basis"].astype(np.float64)
    expression = model["expression_basis"][EXPR_MODES][:, anchors, :].astype(np.float64)
    basis = np.moveaxis(expression, 0, 1)
    rng = np.random.default_rng(root_seed)
    truth, base_a, base_b, cand_a, cand_b = [], [], [], [], []
    desc_base_a, desc_base_b, desc_cand_a, desc_cand_b = [], [], [], []
    meta = []
    for i in range(N_SUBJECTS):
        alpha = rng.normal(0.0, 0.35, size=identity_basis.shape[0])
        identity = template + np.einsum("k,kij->ij", alpha, identity_basis)
        neutral = identity[anchors]
        a0, a1, da = burst(model, identity, anchors, basis, rng)
        b0, b1, db = burst(model, identity, anchors, basis, rng)
        truth.append(neutral); base_a.append(a0); base_b.append(b0)
        cand_a.append(a1); cand_b.append(b1)
        desc_base_a.append(descriptors(a0)); desc_base_b.append(descriptors(b0))
        desc_cand_a.append(descriptors(a1)); desc_cand_b.append(descriptors(b1))
        meta.append({"subject": i, "drawA": da, "drawB": db})
        if (i + 1) % 10 == 0:
            print(f"M6 scan-rescan subjects {i + 1}/{N_SUBJECTS}", flush=True)
    truth = np.asarray(truth); base_a = np.asarray(base_a); base_b = np.asarray(base_b)
    cand_a = np.asarray(cand_a); cand_b = np.asarray(cand_b)
    base_tem = summarize_tem(base_a, base_b, root_seed ^ 0xA5A5)
    cand_tem = summarize_tem(cand_a, cand_b, root_seed ^ 0x5A5A)
    base_error = float(np.sqrt(np.mean(np.square((np.stack([base_a, base_b]) - truth[None]) * 1000))))
    cand_error = float(np.sqrt(np.mean(np.square((np.stack([cand_a, cand_b]) - truth[None]) * 1000))))
    cand_icc = metric_iccs(desc_cand_a, desc_cand_b, root_seed ^ 0xCC33)
    base_icc = metric_iccs(desc_base_a, desc_base_b, root_seed ^ 0x33CC)
    min_icc = float(min(v["icc2_1"] for v in cand_icc.values()))
    passed = bool(cand_tem["temMm"] < 0.45 and min_icc >= 0.95)
    result = {"status": "COMPLETE", "experiment": "M6_GNM_Synth_scan_rescan_consistency",
        "seed": int(root_seed), "subjects": N_SUBJECTS, "viewsPerScan": VIEWS,
        "topology": "GLR-663", "cameraCondition": "independent physical focal, pose, and distance draws; exact synthetic calibration supplied to solver",
        "candidate": "zero-learned-parameter expression variable projection over four GNM modes",
        "baselineTem": base_tem, "candidateTem": cand_tem,
        "baselineIcc2_1": base_icc, "candidateIcc2_1": cand_icc,
        "baselineNeutralGeometryRmsMm": base_error,
        "candidateNeutralGeometryRmsMm": cand_error,
        "gate": {"temBelow045Mm": cand_tem["temMm"] < 0.45,
            "allFourDescriptorIccAtLeast095": min_icc >= 0.95,
            "passed": passed},
        "wallClockSeconds": float(time.perf_counter() - start), "gpuVramMb": 0,
        "learnedParameterCount": 0, "candidateFp16Kb": 0, "browserTsMs": None,
        "vaultReads": 0, "drawDiagnostics": meta,
        "claimBoundary": "Synthetic known-camera best case only; no real scan-rescan, estimated-camera, device, or RDF-232 inference claim."}
    RESULT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    ATTEMPT.write_text(json.dumps({"status": "COMPLETE", "result": str(RESULT.relative_to(ROOT)),
        "seed": int(root_seed), "vaultReads": 0}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("experiment", "subjects", "baselineTem",
        "candidateTem", "candidateIcc2_1", "baselineNeutralGeometryRmsMm",
        "candidateNeutralGeometryRmsMm", "gate", "wallClockSeconds")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
