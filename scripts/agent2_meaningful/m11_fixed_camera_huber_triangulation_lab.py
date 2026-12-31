#!/usr/bin/env python3
"""Fresh-seed GNM-Synth study of Huber triangulation with cameras held fixed."""
from __future__ import annotations

import hashlib
import json
import secrets
import time
from pathlib import Path

import numpy as np

from gnm_synth_lab import (ASSET, VIEWS, choose_anchors, estimate_pinhole_cameras,
                           load_model, project)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/agent2_meaningful"
N = 100
BOOT = 10_000
HUBER_C = 1.345  # same frozen constant as M10; not retuned
ATTEMPT = OUT / "m11_fixed_camera_huber_triangulation_attempt.json"


def cameras(rng, stress):
    width, height = 960, 1280
    focal = float(rng.uniform(22, 26))
    cx = float(rng.choice([-1, 1]) * rng.uniform(.05, .08) * width) if stress else 0.0
    K = np.empty((VIEWS, 3, 3)); Rall=[]; tall=[]
    yaw=np.deg2rad(np.array([-30,-15,0,15,30])+rng.normal(0,1.5,VIEWS))
    for v,a in enumerate(yaw):
        cp,sp=np.cos(rng.normal(0,np.deg2rad(2))),np.sin(rng.normal(0,np.deg2rad(2)))
        Rp=np.array([[1,0,0],[0,cp,-sp],[0,sp,cp]],dtype=float)
        c,s=np.cos(a),np.sin(a); Ry=np.array([[c,0,s],[0,1,0],[-s,0,c]],dtype=float)
        Rall.append(Rp@Ry); tall.append(np.array([rng.normal(0,.012),rng.normal(0,.010),rng.uniform(.28,.40)]))
        K[v]=np.array([[focal/24*width,0,width/2+cx],[0,focal/36*height,height/2],[0,0,1.]])
    return K,np.asarray(Rall),np.asarray(tall),focal,cx,np.rad2deg(yaw)


def ray_fuse(xy,K,R,t,weights):
    V,n,_=xy.shape; out=np.empty((n,3)); eye=np.eye(3)
    for i in range(n):
        A=np.zeros((3,3)); b=np.zeros(3)
        for v in range(V):
            p=np.array([(xy[v,i,0]-K[v,0,2])/K[v,0,0],(xy[v,i,1]-K[v,1,2])/K[v,1,1],1.])
            d=R[v].T@p; d/=np.linalg.norm(d); center=-R[v].T@t[v]
            P=eye-np.outer(d,d); w=float(weights[v,i])
            A+=w*P; b+=w*P@center
        out[i]=np.linalg.solve(A+1e-12*eye,b)
    return out


def boot(delta,seed):
    d=np.asarray(delta,dtype=np.float64); rng=np.random.default_rng(seed)
    ix=rng.integers(0,len(d),size=(BOOT,len(d))); means=d[ix].mean(1)
    return {"nSubjects":int(len(d)),"candidateMinusBaselineMeanMm":float(d.mean()),
        "medianMm":float(np.median(d)),"ci95Mm":[float(x) for x in np.quantile(means,[.025,.975])],
        "subjectsImproved":int(np.sum(d<0)),"perSubjectDeltaMm":d.tolist()}


def one_subject(model,rng,stress):
    ids=choose_anchors(model,rng,topology="glr663")
    xyz=model["template_vertex_positions"].astype(np.float64)
    ib=model["vertex_identity_basis"].astype(np.float64)
    alpha=rng.normal(0,.35,ib.shape[0]); identity=xyz+np.einsum("k,kij->ij",alpha,ib)
    target=identity[ids]; K,R,t,focal,cx,yaw=cameras(rng,stress)
    sigma=rng.uniform(.55,3.5,VIEWS) if stress else rng.uniform(.65,.95,VIEWS)
    xy=np.empty((VIEWS,len(ids),2)); outlier_mask=np.zeros((VIEWS,len(ids)),dtype=bool)
    for v in range(VIEWS):
        xy[v],_=project(target,K[v],R[v],t[v]); xy[v]+=rng.normal(0,sigma[v],xy[v].shape)
        if stress:
            oi=rng.choice(len(ids),max(1,len(ids)//40),replace=False)
            xy[v,oi]+=rng.normal(0,8.,size=(len(oi),2)); outlier_mask[v,oi]=True
    rigid=xyz[ids,1]>=.245
    K0,R0,T0,info0=estimate_pinhole_cameras(xy,model,ids,rigid,(960,1280),fit_cx_offset=True)
    coeff=np.asarray(info0["identity_coefficients"],dtype=np.float64)
    rigid_ids=ids[rigid]
    Xrigid=xyz[rigid_ids]+np.einsum("k,kij->ij",coeff,ib[:,rigid_ids,:])
    sigma_hat=np.empty(VIEWS)
    for v in range(VIEWS):
        uv,_=project(Xrigid,K0[v],R0[v],T0[v])
        sigma_hat[v]=max(float(np.median(np.linalg.norm(xy[v,rigid]-uv,axis=1))/1.1774100225),1e-6)
    # M11 isolates point-outlier handling: use the same calibrated cameras for
    # baseline and candidate and only reduce weights for large reprojection
    # residuals. Inliers retain the exact equal-view fusion weight of 1.
    base=ray_fuse(xy,K0,R0,T0,np.ones((VIEWS,len(ids))))
    cand=base.copy(); weights=np.ones((VIEWS,len(ids)))
    for _ in range(3):
        rad=np.empty((VIEWS,len(ids)))
        for v in range(VIEWS):
            uv,_=project(cand,K0[v],R0[v],T0[v])
            rad[v]=np.linalg.norm(xy[v]-uv,axis=1)
        weights=np.minimum(1.,HUBER_C*sigma_hat[:,None]/np.maximum(rad,1e-12))
        cand=ray_fuse(xy,K0,R0,T0,weights)
    e0=float(np.sqrt(np.mean(np.sum((base-target)**2,axis=1)))*1000)
    e1=float(np.sqrt(np.mean(np.sum((cand-target)**2,axis=1)))*1000)
    fw=lambda x: float(np.quantile(x[:,0],.95)-np.quantile(x[:,0],.05))*1000
    true_w,base_w,cand_w=fw(target),fw(base),fw(cand)
    return {"baselineRmsMm":e0,"candidateRmsMm":e1,"deltaMm":e1-e0,
        "trueFocalMm":focal,"fittedFocalMm":info0["focal_mm_estimate"],
        "trueCxOffsetPx":cx,"fittedCxOffsetPx":info0["cx_offset_px"],
        "sigmaTruePx":sigma.tolist(),"sigmaHatPx":sigma_hat.tolist(),
        "meanHuberWeightOnInjectedOutliers":float(np.mean(weights[outlier_mask])) if np.any(outlier_mask) else None,
        "meanHuberWeightOnOtherObservations":float(np.mean(weights[~outlier_mask])) if np.any(outlier_mask) else float(np.mean(weights)),
        "injectedOutlierCount":int(outlier_mask.sum()),"faceWidthTrueMm":true_w,
        "faceWidthBaselineErrorMm":base_w-true_w,"faceWidthCandidateErrorMm":cand_w-true_w,
        "wideOffAxis":stress,"yawDeg":yaw.tolist()}


def condition(model,seed,stress):
    rng=np.random.default_rng(seed); rows=[]
    for i in range(N):
        rows.append(one_subject(model,rng,stress))
        if (i+1)%10==0: print(f"M11 {'stress' if stress else 'clean'} {i+1}/{N}",flush=True)
    delta=np.asarray([r["deltaMm"] for r in rows])
    outlier_weights=[r["meanHuberWeightOnInjectedOutliers"] for r in rows if r["meanHuberWeightOnInjectedOutliers"] is not None]
    return {"subjects":N,"rows":rows,"pairedRmsBootstrap":boot(delta,seed^0xB007),
        "meanFaceWidthAbsErrorBaselineMm":float(np.mean([abs(r["faceWidthBaselineErrorMm"]) for r in rows])),
        "meanFaceWidthAbsErrorCandidateMm":float(np.mean([abs(r["faceWidthCandidateErrorMm"]) for r in rows])),
        "meanOutlierWeight":float(np.mean(outlier_weights)) if outlier_weights else None}


def main():
    if ATTEMPT.exists(): raise FileExistsError(f"M11 single frozen run already consumed: {ATTEMPT}")
    seed=secrets.randbits(64)
    ATTEMPT.write_text(json.dumps({"status":"STARTED","seed":seed,"subjectsPerCondition":N,
        "huberC":HUBER_C,"startedUnix":time.time(),"vaultReads":0},indent=2)+"\n",encoding="utf-8")
    started=time.perf_counter(); model=load_model(ASSET)
    stress=condition(model,seed^0xA517,True); clean=condition(model,seed^0xC0FFEE,False)
    s,c=stress["pairedRmsBootstrap"],clean["pairedRmsBootstrap"]
    passed=bool(s["candidateMinusBaselineMeanMm"]<=-.06 and s["ci95Mm"][1]<0 and
                c["candidateMinusBaselineMeanMm"]<=.01)
    result={"status":"COMPLETE","experiment":"M11_GNM_Synth_fixed_camera_Huber_triangulation",
        "seed":int(seed),"topology":"GLR-663","subjectsPerCondition":N,
        "candidate":"three IRLS steps of landmark-view Huber c=1.345 during ray fusion; ordinary calibrated camera parameters held fixed; equal weight for inliers; zero learned parameters",
        "baseline":"equal-view ray fusion using the same ordinary calibrated cameras",
        "stress":stress,"cleanControl":clean,
        "gate":{"stressImprovementAtMostMinus006Mm":s["candidateMinusBaselineMeanMm"]<=-.06,
            "stressPairedCiUpperBelowZero":s["ci95Mm"][1]<0,
            "cleanRegressionAtMost001Mm":c["candidateMinusBaselineMeanMm"]<=.01,
            "passed":passed},"wallClockSeconds":float(time.perf_counter()-started),
        "gpuVramMb":0,"learnedParameterCount":0,"candidateFp16Kb":0,"browserTsMs":None,
        "vaultReads":0,"claimBoundary":"Fresh GNM-Synth only; no RDF, real camera, product, or device evidence."}
    stamp=time.strftime("%Y%m%d_%H%M%S",time.gmtime())
    digest=hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:16]
    path=OUT/f"m11_gnm_synth_{stamp}_{digest}.json"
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
