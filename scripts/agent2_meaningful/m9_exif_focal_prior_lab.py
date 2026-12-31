#!/usr/bin/env python3
"""Fresh-seed GNM-Synth test of an EXIF focal-length prior for M9."""
from __future__ import annotations

import hashlib
import json
import secrets
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from gnm_synth_lab import (ASSET, VIEWS, choose_anchors, load_model, project,
                           rot_y, triangulate_rays)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/agent2_meaningful"
N = 100
BOOT = 10_000
ATTEMPT = OUT / "m9_exif_focal_prior_attempt.json"


def cameras(rng, stress):
    width, height = 960, 1280
    focal = float(rng.uniform(22.0, 26.0))
    cx = float(rng.choice([-1.0, 1.0]) * rng.uniform(.05, .08) * width) if stress else 0.0
    K = np.empty((VIEWS, 3, 3), dtype=np.float64); Rs = []; ts = []
    yaw = np.deg2rad(np.array([-30, -15, 0, 15, 30]) + rng.normal(0, 1.5, VIEWS))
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


def estimate_camera(xy, model, anchors, rigid, focal_prior_mm=None, focal_prior_sd_mm=None):
    """GNM rigid-upper shared focal/cx pose fit with optional Gaussian EXIF prior."""
    image_wh = np.repeat(np.array([[960.0, 1280.0]]), VIEWS, axis=0)
    ids = anchors[rigid]
    template = model["template_vertex_positions"].astype(np.float64)[ids]
    active = np.arange(model["vertex_identity_basis"].shape[0])
    ib = model["vertex_identity_basis"][active][:, ids, :].astype(np.float64)
    yaw0 = np.deg2rad(np.array([-36, -18, 0, 18, 36], dtype=np.float64))
    xparts = [np.zeros(len(active))]
    for a in yaw0:
        xparts.extend([Rotation.from_matrix(rot_y(a)).as_rotvec(), [0.0, 0.0, 0.62]])
    xparts.extend([[50.0], [0.0]])
    x0 = np.concatenate([np.asarray(q, dtype=np.float64).reshape(-1) for q in xparts])
    focal_idx = len(active) + 30
    cx_idx = focal_idx + 1
    lo = np.full_like(x0, -np.inf); hi = np.full_like(x0, np.inf)
    lo[:len(active)], hi[:len(active)] = -3.0, 3.0
    for v in range(VIEWS):
        off = len(active) + 6*v
        lo[off:off+3], hi[off:off+3] = -1.25, 1.25
        lo[off+3:off+5], hi[off+3:off+5] = -0.25, 0.25
        lo[off+5], hi[off+5] = 0.25, 2.0
    lo[focal_idx], hi[focal_idx] = 22.0, 85.0
    lo[cx_idx], hi[cx_idx] = -115.2, 115.2

    def unpack(p):
        alpha = p[:len(active)]
        Rs, ts, Ks = [], [], []
        for v in range(VIEWS):
            off = len(active) + 6*v
            R = Rotation.from_rotvec(p[off:off+3]).as_matrix()
            t = p[off+3:off+6]
            Rs.append(R); ts.append(t)
            width, height = image_wh[v]
            Ks.append(np.array([[p[focal_idx]/24*width, 0, width/2+p[cx_idx]],
                                [0, p[focal_idx]/36*height, height/2], [0, 0, 1]], dtype=np.float64))
        return alpha, np.asarray(Rs), np.asarray(ts), np.asarray(Ks)

    def residual(p):
        alpha, Rs, ts, Ks = unpack(p)
        points = template + np.einsum("k,kij->ij", alpha, ib)
        rs = []
        for v in range(VIEWS):
            uv, _ = project(points, Ks[v], Rs[v], ts[v])
            rs.extend((uv - xy[v, rigid]).ravel())
        rs.extend((alpha * (1.2/0.35)).tolist())
        if focal_prior_mm is not None:
            rs.append((p[focal_idx] - focal_prior_mm) / focal_prior_sd_mm)
        return np.asarray(rs, dtype=np.float64)

    def jac(p):
        alpha, Rs, ts, Ks = unpack(p)
        extra = 1 if focal_prior_mm is not None else 0
        J = np.zeros((VIEWS*len(ids)*2 + len(active) + extra, len(p)), dtype=np.float64)
        eps = 1e-6
        for v in range(VIEWS):
            R, t, K = Rs[v], ts[v], Ks[v]
            points = template + np.einsum("k,kij->ij", alpha, ib)
            cam = points @ R.T + t
            xx, yy, zz = cam[:, 0], cam[:, 1], np.maximum(cam[:, 2], 1e-6)
            Jp = np.zeros((len(ids), 2, 3), dtype=np.float64)
            Jp[:, 0, 0] = K[0, 0]/zz; Jp[:, 0, 2] = -K[0, 0]*xx/(zz*zz)
            Jp[:, 1, 1] = K[1, 1]/zz; Jp[:, 1, 2] = -K[1, 1]*yy/(zz*zz)
            Jo = Jp @ R
            row = v*len(ids)*2
            for q in range(len(active)):
                J[row:row+2*len(ids), q] = np.einsum("nij,nj->ni", Jo, ib[q]).ravel()
            off = len(active) + 6*v
            rv = Rotation.from_matrix(R).as_rotvec()
            for q in range(3):
                dr = np.zeros(3); dr[q] = eps
                Rp = Rotation.from_rotvec(rv+dr).as_matrix()
                Rm = Rotation.from_rotvec(rv-dr).as_matrix()
                dp = points @ (Rp-Rm).T / (2*eps)
                J[row:row+2*len(ids), off+q] = np.einsum("nij,nj->ni", Jp, dp).ravel()
            for q in range(3):
                J[row:row+2*len(ids), off+3+q] = Jp[:, :, q].ravel()
            width, height = image_wh[v]
            deriv_f = np.column_stack((cam[:, 0]/zz*width/24, cam[:, 1]/zz*height/36))
            J[row:row+2*len(ids), focal_idx] = deriv_f.ravel()
            J[row:row+2*len(ids), cx_idx] = np.tile([1.0, 0.0], len(ids))
        J[VIEWS*len(ids)*2:VIEWS*len(ids)*2+len(active), :len(active)] = np.eye(len(active))*(1.2/0.35)
        if focal_prior_mm is not None:
            J[-1, focal_idx] = 1.0 / focal_prior_sd_mm
        return J

    scale = np.full_like(x0, .35)
    for v in range(VIEWS):
        off = len(active) + 6*v
        scale[off:off+3] = .2; scale[off+3:off+5] = .01; scale[off+5] = .03
    scale[focal_idx] = 15.0; scale[cx_idx] = 30.0
    fit = least_squares(residual, x0, jac=jac, bounds=(lo, hi), method="trf",
        max_nfev=120, ftol=1e-9, xtol=1e-9, gtol=1e-9, x_scale=scale)
    alpha, Rs, ts, Ks = unpack(fit.x)
    return Ks, Rs, ts, {"identityCoefficients": alpha.tolist(), "focalMm": float(fit.x[focal_idx]),
        "cxOffsetPx": float(fit.x[cx_idx]), "fitRmsPx": float(np.sqrt(np.mean(fit.fun[:VIEWS*len(ids)*2]**2))),
        "success": bool(fit.success), "nfev": int(fit.nfev)}


def boot(delta, seed):
    d = np.asarray(delta, dtype=np.float64); rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(d), size=(BOOT, len(d))); means = d[ix].mean(1)
    return {"nSubjects": int(len(d)), "candidateMinusBaselineMeanMm": float(d.mean()),
        "medianMm": float(np.median(d)), "ci95Mm": [float(x) for x in np.quantile(means, [.025, .975])],
        "subjectsImproved": int(np.sum(d < 0)), "perSubjectDeltaMm": d.tolist()}


def one_subject(model, rng, stress):
    anchors = choose_anchors(model, rng, topology="glr663")
    xyz = model["template_vertex_positions"].astype(np.float64)
    ib = model["vertex_identity_basis"].astype(np.float64)
    alpha = rng.normal(0, .35, ib.shape[0]); identity = xyz + np.einsum("k,kij->ij", alpha, ib)
    target = identity[anchors]
    K, R, t, focal, cx, yaw = cameras(rng, stress)
    sigma = rng.uniform(.55, 3.5, VIEWS) if stress else rng.uniform(.65, .95, VIEWS)
    xy = np.empty((VIEWS, len(anchors), 2), dtype=np.float64)
    for v in range(VIEWS):
        xy[v], _ = project(target, K[v], R[v], t[v])
        xy[v] += rng.normal(0, sigma[v], xy[v].shape)
        if stress:
            oi = rng.choice(len(anchors), max(1, len(anchors)//40), replace=False)
            xy[v, oi] += rng.normal(0, 8.0, size=(len(oi), 2))
    rigid = xyz[anchors, 1] >= .245
    K0, R0, T0, info0 = estimate_camera(xy, model, anchors, rigid)
    # Simulated EXIF supplies five independent 35-mm-equivalent focal readings,
    # each with a fixed 0.50 mm standard deviation. Their mean is used as a
    # Gaussian prior with the correspondingly reduced standard error.
    exif = focal + rng.normal(0, .50, VIEWS)
    prior = float(exif.mean()); prior_sd = .50 / np.sqrt(VIEWS)
    K1, R1, T1, info1 = estimate_camera(xy, model, anchors, rigid, prior, prior_sd)
    base = triangulate_rays(xy, K0, R0, T0)
    cand = triangulate_rays(xy, K1, R1, T1)
    e0 = float(np.sqrt(np.mean(np.sum((base-target)**2, axis=1))) * 1000)
    e1 = float(np.sqrt(np.mean(np.sum((cand-target)**2, axis=1))) * 1000)
    width = float(np.quantile(target[:, 0], .95)-np.quantile(target[:, 0], .05))*1000
    w0 = float(np.quantile(base[:, 0], .95)-np.quantile(base[:, 0], .05))*1000
    w1 = float(np.quantile(cand[:, 0], .95)-np.quantile(cand[:, 0], .05))*1000
    return {"baselineRmsMm": e0, "candidateRmsMm": e1, "deltaMm": e1-e0,
        "trueFocalMm": focal, "exifPerViewMm": exif.tolist(), "exifMeanMm": prior,
        "baselineFocalMm": info0["focalMm"], "candidateFocalMm": info1["focalMm"],
        "trueCxOffsetPx": cx, "baselineCxOffsetPx": info0["cxOffsetPx"],
        "candidateCxOffsetPx": info1["cxOffsetPx"], "trueNoiseSigmaPx": sigma.tolist(),
        "faceWidthTrueMm": width, "faceWidthBaselineErrorMm": w0-width,
        "faceWidthCandidateErrorMm": w1-width, "baselineFitRmsPx": info0["fitRmsPx"],
        "candidateFitRmsPx": info1["fitRmsPx"], "wideOffAxis": stress, "yawDeg": yaw.tolist()}


def condition(model, seed, stress):
    rng = np.random.default_rng(seed); rows = []
    for i in range(N):
        rows.append(one_subject(model, rng, stress))
        if (i+1) % 10 == 0: print(f"M9 {'stress' if stress else 'clean'} {i+1}/{N}", flush=True)
    delta = np.asarray([r["deltaMm"] for r in rows])
    return {"subjects": N, "rows": rows, "pairedRmsBootstrap": boot(delta, seed ^ 0xB007),
        "meanFaceWidthAbsErrorBaselineMm": float(np.mean([abs(r["faceWidthBaselineErrorMm"]) for r in rows])),
        "meanFaceWidthAbsErrorCandidateMm": float(np.mean([abs(r["faceWidthCandidateErrorMm"]) for r in rows]))}


def main():
    if ATTEMPT.exists(): raise FileExistsError(f"M9 single frozen run already consumed: {ATTEMPT}")
    seed = secrets.randbits(64)
    ATTEMPT.write_text(json.dumps({"status": "STARTED", "seed": seed,
        "subjectsPerCondition": N, "exifPerViewSigmaMm": .50,
        "startedUnix": time.time(), "vaultReads": 0}, indent=2)+"\n", encoding="utf-8")
    started = time.perf_counter(); model = load_model(ASSET)
    stress = condition(model, seed ^ 0xA517, True)
    clean = condition(model, seed ^ 0xC0FFEE, False)
    s, c = stress["pairedRmsBootstrap"], clean["pairedRmsBootstrap"]
    passed = bool(s["candidateMinusBaselineMeanMm"] <= -.06 and s["ci95Mm"][1] < 0 and
                  c["candidateMinusBaselineMeanMm"] <= .01)
    result = {"status": "COMPLETE", "experiment": "M9_GNM_Synth_shared_focal_EXIF_prior",
        "seed": int(seed), "topology": "GLR-663", "subjectsPerCondition": N,
        "candidate": "same shared focal and horizontal principal-point camera fit with a Gaussian prior from the mean of five EXIF 35-mm-equivalent focal readings; per-reading SD 0.50 mm; no learned parameters",
        "baseline": "same GNM rigid-upper camera fit with no focal metadata prior",
        "stress": stress, "cleanControl": clean,
        "gate": {"stressImprovementAtMostMinus006Mm": s["candidateMinusBaselineMeanMm"] <= -.06,
            "stressPairedCiUpperBelowZero": s["ci95Mm"][1] < 0,
            "cleanRegressionAtMost001Mm": c["candidateMinusBaselineMeanMm"] <= .01,
            "passed": passed},
        "wallClockSeconds": float(time.perf_counter()-started), "gpuVramMb": 0,
        "learnedParameterCount": 0, "candidateFp16Kb": 0, "browserTsMs": None, "vaultReads": 0,
        "claimBoundary": "Fresh GNM-Synth with simulated EXIF measurement noise only; no real metadata availability, RDF, production, or device claim."}
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    digest = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:16]
    path = OUT / f"m9_gnm_synth_{stamp}_{digest}.json"
    path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    ATTEMPT.write_text(json.dumps({"status": "COMPLETE", "seed": int(seed),
        "result": str(path.relative_to(ROOT)), "gatePassed": passed,
        "wallClockSeconds": result["wallClockSeconds"], "vaultReads": 0}, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"result": str(path), "gate": result["gate"],
        "stress": s, "clean": c, "wallClockSeconds": result["wallClockSeconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    try: main()
    except Exception as exc:
        if ATTEMPT.exists():
            try: a = json.loads(ATTEMPT.read_text(encoding="utf-8"))
            except Exception: a = {}
            if a.get("status") == "STARTED":
                a.update({"status": "FAILED_OR_INTERRUPTED", "failureType": type(exc).__name__, "failure": str(exc)})
                ATTEMPT.write_text(json.dumps(a, indent=2)+"\n", encoding="utf-8")
        raise
