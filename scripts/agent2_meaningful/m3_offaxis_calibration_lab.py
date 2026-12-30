#!/usr/bin/env python3
"""Fresh-seed GNM-Synth study of two-DOF wide-angle/off-axis calibration."""
from __future__ import annotations

import hashlib
import json
import secrets
import time
from pathlib import Path

import numpy as np

from gnm_synth_lab import (ASSET, VIEWS, choose_anchors, estimate_pinhole_cameras,
                           load_model, project, triangulate_rays)

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"artifacts/agent2_meaningful"
N_SUBJECTS=100
BOOT_N=10_000
BOOT_SEED=20261230


def cameras(rng: np.random.Generator, off_axis: bool):
    width,height=960,1280
    focal=float(rng.uniform(22.0,26.0))
    cxoff=(float(rng.choice([-1.0,1.0])*rng.uniform(0.05,0.08)*width)
           if off_axis else 0.0)
    K=np.empty((VIEWS,3,3),dtype=np.float64)
    yaw=np.deg2rad(np.array([-30,-15,0,15,30])+rng.normal(0,1.5,VIEWS))
    Rs=[];ts=[]
    for i,a in enumerate(yaw):
        cp,sp=np.cos(rng.normal(0,np.deg2rad(2))),np.sin(rng.normal(0,np.deg2rad(2)))
        Rp=np.array([[1,0,0],[0,cp,-sp],[0,sp,cp]],dtype=np.float64)
        c,s=np.cos(a),np.sin(a)
        Ry=np.array([[c,0,s],[0,1,0],[-s,0,c]],dtype=np.float64)
        Rs.append(Rp@Ry)
        # Close selfie distance varies enough to expose pose-dependent scaling.
        ts.append(np.array([rng.normal(0,0.012),rng.normal(0,0.010),rng.uniform(0.28,0.40)]))
        K[i]=np.array([[focal/24*width,0,width/2+cxoff],
                       [0,focal/36*height,height/2],[0,0,1]],dtype=np.float64)
    return K,np.asarray(Rs),np.asarray(ts),focal,cxoff,np.rad2deg(yaw)


def bootstrap(d: np.ndarray) -> dict:
    rng=np.random.default_rng(BOOT_SEED)
    ix=rng.integers(0,len(d),size=(BOOT_N,len(d)))
    means=d[ix].mean(axis=1)
    return {"n":int(len(d)),"meanMm":float(d.mean()),"medianMm":float(np.median(d)),
            "ci95Mm":[float(np.quantile(means,.025)),float(np.quantile(means,.975))],
            "subjectsImproved":int(np.sum(d<0))}


def subject(model:dict[str,np.ndarray],rng:np.random.Generator,stress:bool)->dict:
    ids=choose_anchors(model,rng,topology="glr663")
    template=model["template_vertex_positions"].astype(np.float64)
    alpha=rng.normal(0,.35,model["vertex_identity_basis"].shape[0])
    identity=template+np.einsum("k,kij->ij",alpha,model["vertex_identity_basis"].astype(np.float64))
    K,R,t,focal,cxoff,yaw=cameras(rng,stress)
    target=identity[ids]
    xy=np.empty((VIEWS,len(ids),2),dtype=np.float64)
    sigma=float(rng.uniform(.7,1.5))
    for v in range(VIEWS):
        xy[v],_=project(target,K[v],R[v],t[v])
        xy[v]+=rng.normal(0,sigma,xy[v].shape)
    # The same per-subject optical center shift is shared across views. The
    # candidate estimates focal/FOV and that horizontal shift from rigid GNM.
    rigid=template[ids,1]>=.245
    k0,r0,t0,info0=estimate_pinhole_cameras(xy,model,ids,rigid,(960,1280))
    k1,r1,t1,info1=estimate_pinhole_cameras(xy,model,ids,rigid,(960,1280),fit_cx_offset=True)
    # Ray fusion under each estimated camera isolates intrinsic calibration.
    base=triangulate_rays(xy,k0,r0,t0)
    candidate=triangulate_rays(xy,k1,r1,t1)
    be=np.linalg.norm(base-target,axis=1)*1000
    ce=np.linalg.norm(candidate-target,axis=1)*1000
    true_width=float(np.quantile(target[:,0],.95)-np.quantile(target[:,0],.05))*1000
    base_width=float(np.quantile(base[:,0],.95)-np.quantile(base[:,0],.05))*1000
    cand_width=float(np.quantile(candidate[:,0],.95)-np.quantile(candidate[:,0],.05))*1000
    return {"baselineRmsMm":float(np.sqrt(np.mean(be**2))),
            "candidateRmsMm":float(np.sqrt(np.mean(ce**2))),
            "candidateMinusBaselineMm":float(np.sqrt(np.mean(ce**2))-np.sqrt(np.mean(be**2))),
            "trueFocalMm":focal,"baselineFocalMm":info0["focal_mm_estimate"],
            "candidateFocalMm":info1["focal_mm_estimate"],"trueCxOffsetPx":cxoff,
            "baselineCxOffsetPx":info0["cx_offset_px"],"candidateCxOffsetPx":info1["cx_offset_px"],
            "faceWidthTrueMm":true_width,"faceWidthBaselineErrorMm":base_width-true_width,
            "faceWidthCandidateErrorMm":cand_width-true_width,
            "faceWidthErrorReductionMm":abs(base_width-true_width)-abs(cand_width-true_width),
            "cameraFitRmsBaselinePx":info0["fit_rms_px"],
            "cameraFitRmsCandidatePx":info1["fit_rms_px"],
            "wideOffAxis":bool(stress),"subjectsViews":VIEWS,"noiseSigmaPx":sigma,
            "yawDeg":yaw.tolist()}


def main():
    root_seed=secrets.randbits(64); model=load_model(ASSET); start=time.perf_counter()
    conditions={}
    for off,(name,stress) in enumerate((("wide_offaxis",True),("centered_control",False))):
        rng=np.random.default_rng((root_seed+0x9E3779B97F4A7C15*(off+1))%(2**64))
        rows=[]
        for i in range(N_SUBJECTS):
            rows.append(subject(model,rng,stress))
            if (i+1)%10==0: print(f"{name}: {i+1}/{N_SUBJECTS}",flush=True)
        delta=np.asarray([r["candidateMinusBaselineMm"] for r in rows])
        width_delta=np.asarray([r["faceWidthCandidateErrorMm"]-r["faceWidthBaselineErrorMm"] for r in rows])
        conditions[name]={"subjects":N_SUBJECTS,"rows":rows,"pairedRmsBootstrap":bootstrap(delta),
                          "meanFaceWidthAbsErrorBaselineMm":float(np.mean([abs(r["faceWidthBaselineErrorMm"]) for r in rows])),
                          "meanFaceWidthAbsErrorCandidateMm":float(np.mean([abs(r["faceWidthCandidateErrorMm"]) for r in rows])),
                          "faceWidthSignedErrorChangeMm":bootstrap(width_delta)}
        print(name,conditions[name]["pairedRmsBootstrap"],flush=True)
    result={"experiment":"M3_GNM_Synth_two_dof_fov_offaxis_self_calibration",
            "seed":int(root_seed),"topology":"glr663","subjectsPerCondition":N_SUBJECTS,
            "candidate":"jointly fit shared effective focal length (FOV) and horizontal principal-point offset from rigid upper-face multi-view correspondences",
            "conditions":conditions,"vaultReads":int(__import__("gnm_synth_lab").VAULT_READ_COUNT),
            "learnedParameterCount":0,"gpuVramMb":0,"wallClockSeconds":float(time.perf_counter()-start),
            "claimBoundary":"GNM-Synth pinhole camera stress only; no RDF-232, real lens-calibration, production, or device claim."}
    stamp=time.strftime("%Y%m%d_%H%M%S",time.gmtime())
    digest=hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:16]
    path=OUT/f"m3_gnm_synth_{stamp}_{digest}.json"
    path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(f"result={path}",flush=True)


if __name__=="__main__": main()
