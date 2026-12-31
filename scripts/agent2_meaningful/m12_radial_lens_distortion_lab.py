#!/usr/bin/env python3
"""Fresh-seed synthetic test of estimating shared radial lens distortion."""
from __future__ import annotations

import hashlib
import json
import secrets
import time
from pathlib import Path

import numpy as np

import m11_fixed_camera_huber_triangulation_lab as common

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/agent2_meaningful"
N = 100
BOOT = 10_000
ATTEMPT = OUT / "m12_radial_lens_distortion_attempt.json"


def distort_pixels(uv, K, k1):
    q = (uv - np.array([K[0, 2], K[1, 2]])) / np.array([K[0, 0], K[1, 1]])
    r2 = np.sum(q*q, axis=1, keepdims=True)
    qd = q * (1.0 + k1*r2)
    return qd * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])


def undistort_pixels(uv, K, k1):
    center=np.array([K[0,2],K[1,2]]); focal=np.array([K[0,0],K[1,1]])
    qd=(uv-center)/focal; q=qd.copy()
    for _ in range(8):
        r2=np.sum(q*q,axis=1,keepdims=True)
        q=qd/np.maximum(1.0+k1*r2,1e-6)
    return q*focal+center


def fit_shared_k1(xy, K, R, t, Xrigid):
    terms=[]
    for v in range(common.VIEWS):
        ideal,_=common.project(Xrigid,K[v],R[v],t[v])
        f=np.array([K[v,0,0],K[v,1,1]])
        center=np.array([K[v,0,2],K[v,1,2]])
        q=(ideal-center)/f; qd=(xy[v]-center)/f
        radial=q*np.sum(q*q,axis=1,keepdims=True)
        terms.append((radial,qd-q))
    a=np.concatenate([x.reshape(-1) for x,_ in terms])
    b=np.concatenate([y.reshape(-1) for _,y in terms])
    return float(np.dot(a,b)/max(np.dot(a,a),1e-18))


def one_subject(model,rng,stress):
    ids=common.choose_anchors(model,rng,topology="glr663")
    xyz=model["template_vertex_positions"].astype(np.float64)
    ib=model["vertex_identity_basis"].astype(np.float64)
    alpha=rng.normal(0,.35,ib.shape[0]); identity=xyz+np.einsum("k,kij->ij",alpha,ib)
    target=identity[ids]
    K,R,t,focal,cx,yaw=common.cameras(rng,stress)
    k1=float(rng.uniform(-.18,.18)) if stress else 0.0
    sigma=rng.uniform(.55,1.75,common.VIEWS) if stress else rng.uniform(.65,.95,common.VIEWS)
    xy=np.empty((common.VIEWS,len(ids),2))
    for v in range(common.VIEWS):
        uv,_=common.project(target,K[v],R[v],t[v])
        xy[v]=distort_pixels(uv,K[v],k1)+rng.normal(0,sigma[v],uv.shape)
    rigid=xyz[ids,1]>=.245
    K0,R0,T0,info0=common.estimate_pinhole_cameras(xy,model,ids,rigid,(960,1280),fit_cx_offset=True)
    coeff=np.asarray(info0["identity_coefficients"],dtype=np.float64)
    rigid_ids=ids[rigid]
    Xrigid=xyz[rigid_ids]+np.einsum("k,kij->ij",coeff,ib[:,rigid_ids,:])
    k_hat=fit_shared_k1(xy[:,rigid],K0,R0,T0,Xrigid)
    xy_corrected=np.empty_like(xy)
    for v in range(common.VIEWS): xy_corrected[v]=undistort_pixels(xy[v],K0[v],k_hat)
    K1,R1,T1,info1=common.estimate_pinhole_cameras(
        xy_corrected,model,ids,rigid,(960,1280),fit_cx_offset=True)
    base=common.ray_fuse(xy,K0,R0,T0,np.ones((common.VIEWS,len(ids))))
    cand=common.ray_fuse(xy_corrected,K1,R1,T1,np.ones((common.VIEWS,len(ids))))
    e0=float(np.sqrt(np.mean(np.sum((base-target)**2,axis=1)))*1000)
    e1=float(np.sqrt(np.mean(np.sum((cand-target)**2,axis=1)))*1000)
    fw=lambda z:float(np.quantile(z[:,0],.95)-np.quantile(z[:,0],.05))*1000
    true_w,base_w,cand_w=fw(target),fw(base),fw(cand)
    return {"baselineRmsMm":e0,"candidateRmsMm":e1,"deltaMm":e1-e0,
        "trueFocalMm":focal,"baselineFocalMm":info0["focal_mm_estimate"],
        "candidateFocalMm":info1["focal_mm_estimate"],"trueCxOffsetPx":cx,
        "baselineCxOffsetPx":info0["cx_offset_px"],"candidateCxOffsetPx":info1["cx_offset_px"],
        "trueRadialK1":k1,"estimatedSharedRadialK1":k_hat,
        "sigmaTruePx":sigma.tolist(),"faceWidthTrueMm":true_w,
        "faceWidthBaselineErrorMm":base_w-true_w,"faceWidthCandidateErrorMm":cand_w-true_w,
        "wideOffAxis":stress,"yawDeg":yaw.tolist()}


def condition(model,seed,stress):
    rng=np.random.default_rng(seed); rows=[]
    for i in range(N):
        rows.append(one_subject(model,rng,stress))
        if (i+1)%10==0: print(f"M12 {'stress' if stress else 'clean'} {i+1}/{N}",flush=True)
    delta=np.asarray([r["deltaMm"] for r in rows])
    return {"subjects":N,"rows":rows,"pairedRmsBootstrap":common.boot(delta,seed^0xB007),
        "meanFaceWidthAbsErrorBaselineMm":float(np.mean([abs(r["faceWidthBaselineErrorMm"]) for r in rows])),
        "meanFaceWidthAbsErrorCandidateMm":float(np.mean([abs(r["faceWidthCandidateErrorMm"]) for r in rows])),
        "meanAbsoluteK1Error":float(np.mean([abs(r["estimatedSharedRadialK1"]-r["trueRadialK1"]) for r in rows]))}


def main():
    if ATTEMPT.exists(): raise FileExistsError(f"M12 one-shot already consumed: {ATTEMPT}")
    seed=secrets.randbits(64)
    ATTEMPT.write_text(json.dumps({"status":"STARTED","seed":seed,"subjectsPerCondition":N,
        "startedUnix":time.time(),"vaultReads":0},indent=2)+"\n",encoding="utf-8")
    started=time.perf_counter(); model=common.load_model(common.ASSET)
    stress=condition(model,seed^0xA517,True); clean=condition(model,seed^0xC0FFEE,False)
    s,c=stress["pairedRmsBootstrap"],clean["pairedRmsBootstrap"]
    passed=bool(s["candidateMinusBaselineMeanMm"]<=-.06 and s["ci95Mm"][1]<0 and
                c["candidateMinusBaselineMeanMm"]<=.01)
    result={"status":"COMPLETE","experiment":"M12_GNM_Synth_radial_distortion_calibration",
        "seed":int(seed),"topology":"GLR-663","subjectsPerCondition":N,
        "candidate":"estimate one shared Brown-Conrady radial k1 from rigid upper-face correspondences, invert radial mapping, refit shared focal/cx and poses, then equal-view ray fusion; zero learned parameters",
        "baseline":"pinhole focal/cx camera fit and equal-view ray fusion on the same distorted observations",
        "stress":stress,"cleanControl":clean,
        "gate":{"stressImprovementAtMostMinus006Mm":s["candidateMinusBaselineMeanMm"]<=-.06,
            "stressPairedCiUpperBelowZero":s["ci95Mm"][1]<0,
            "cleanRegressionAtMost001Mm":c["candidateMinusBaselineMeanMm"]<=.01,
            "passed":passed},"wallClockSeconds":float(time.perf_counter()-started),
        "gpuVramMb":0,"learnedParameterCount":0,"candidateFp16Kb":0,"browserTsMs":None,
        "vaultReads":0,"claimBoundary":"Fresh GNM-Synth only; no RDF, real camera, product, or device evidence."}
    stamp=time.strftime("%Y%m%d_%H%M%S",time.gmtime())
    digest=hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:16]
    path=OUT/f"m12_gnm_synth_{stamp}_{digest}.json"
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    ATTEMPT.write_text(json.dumps({"status":"COMPLETE","seed":int(seed),
        "result":str(path.relative_to(ROOT)),"gatePassed":passed,
        "wallClockSeconds":result["wallClockSeconds"],"vaultReads":0},indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"result":str(path),"gate":result["gate"],"stress":s,"clean":c,
        "wallClockSeconds":result["wallClockSeconds"]},indent=2),flush=True)


if __name__=="__main__":
    try: main()
    except Exception as exc:
        if ATTEMPT.exists():
            try: a=json.loads(ATTEMPT.read_text(encoding="utf-8"))
            except Exception: a={}
            if a.get("status")=="STARTED":
                a.update({"status":"FAILED_OR_INTERRUPTED","failureType":type(exc).__name__,"failure":str(exc)})
                ATTEMPT.write_text(json.dumps(a,indent=2)+"\n",encoding="utf-8")
        raise
