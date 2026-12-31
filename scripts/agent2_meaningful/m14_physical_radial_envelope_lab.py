#!/usr/bin/env python3
"""Fresh-seed synthetic test of a physically bounded radial lens fit."""
from __future__ import annotations

import hashlib
import json
import secrets
import time
from pathlib import Path

import numpy as np

import m11_fixed_camera_huber_triangulation_lab as common
import m12_radial_lens_distortion_lab as radial
import m13_joint_radial_camera_fit_lab as m13

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"artifacts/agent2_meaningful"
N=100
BOOT=10_000
CORNER_GAIN=0.20
ATTEMPT=OUT/"m14_physical_radial_envelope_attempt.json"


def rms(a,b):
    return np.sqrt(np.mean(np.sum((a-b)**2,axis=1)))*1000.


def one_subject(model,rng,stress):
    ids=common.choose_anchors(model,rng,topology="glr663")
    xyz=model["template_vertex_positions"].astype(np.float64)
    ib=model["vertex_identity_basis"].astype(np.float64)
    alpha=rng.normal(0,.35,ib.shape[0])
    identity=xyz+np.einsum("k,kij->ij",alpha,ib)
    target=identity[ids]
    K,R,t,focal,cx,yaw=common.cameras(rng,stress)
    k1=float(rng.uniform(-.18,.18)) if stress else 0.
    sigma=rng.uniform(.55,1.75,common.VIEWS) if stress else rng.uniform(.65,.95,common.VIEWS)
    xy=np.empty((common.VIEWS,len(ids),2))
    for v in range(common.VIEWS):
        uv,_=common.project(target,K[v],R[v],t[v])
        xy[v]=radial.distort_pixels(uv,K[v],k1)+rng.normal(0,sigma[v],uv.shape)
    rigid=xyz[ids,1]>=.245
    K0,R0,T0,info0=common.estimate_pinhole_cameras(
        xy,model,ids,rigid,(960,1280),fit_cx_offset=True)
    outputs=[]
    for gain in (None,CORNER_GAIN):
        K1,R1,T1,info=m13.joint_camera_fit(
            xy,model,ids,rigid,(960,1280),radial_corner_gain=gain)
        xu=np.stack([radial.undistort_pixels(xy[v],K1[v],info["radial_k1_estimate"])
            for v in range(common.VIEWS)])
        fused=common.ray_fuse(xu,K1,R1,T1,np.ones((common.VIEWS,len(ids))))
        outputs.append((fused,info))
    return {"unboundedRmsMm":float(rms(outputs[0][0],target)),
        "boundedRmsMm":float(rms(outputs[1][0],target)),
        "deltaMm":float(rms(outputs[1][0],target)-rms(outputs[0][0],target)),
        "trueK1":k1,"unboundedK1":float(outputs[0][1]["radial_k1_estimate"]),
        "boundedK1":float(outputs[1][1]["radial_k1_estimate"]),
        "unboundedFitSuccess":bool(outputs[0][1]["success"]),
        "boundedFitSuccess":bool(outputs[1][1]["success"]),
        "unboundedFitRmsPx":float(outputs[0][1]["fit_rms_px"]),
        "boundedFitRmsPx":float(outputs[1][1]["fit_rms_px"]),
        "trueFocalMm":float(focal),"baselinePinholeFocalMm":float(info0["focal_mm_estimate"]),
        "yawDeg":yaw.tolist(),"stress":bool(stress)}


def condition(model,seed,stress):
    rng=np.random.default_rng(seed); rows=[]
    for i in range(N):
        rows.append(one_subject(model,rng,stress))
        if (i+1)%10==0: print(f"M14 {'stress' if stress else 'clean'} {i+1}/{N}",flush=True)
    d=np.asarray([r["deltaMm"] for r in rows]); boot_seed=int(seed^0xB014)
    boot=common.boot(d,boot_seed)
    return {"subjects":N,"rows":rows,"pairedRmsBootstrap":boot,
        "unboundedMeanRmsMm":float(np.mean([r["unboundedRmsMm"] for r in rows])),
        "boundedMeanRmsMm":float(np.mean([r["boundedRmsMm"] for r in rows])),
        "unboundedK1Mae":float(np.mean([abs(r["unboundedK1"]-r["trueK1"]) for r in rows])),
        "boundedK1Mae":float(np.mean([abs(r["boundedK1"]-r["trueK1"]) for r in rows])),
        "unboundedFitSuccessCount":int(sum(r["unboundedFitSuccess"] for r in rows)),
        "boundedFitSuccessCount":int(sum(r["boundedFitSuccess"] for r in rows)),
        "unboundedFitRmsPxMedian":float(np.median([r["unboundedFitRmsPx"] for r in rows])),
        "boundedFitRmsPxMedian":float(np.median([r["boundedFitRmsPx"] for r in rows]))}


def main():
    if ATTEMPT.exists(): raise FileExistsError(f"M14 synthetic run already consumed: {ATTEMPT}")
    seed=secrets.randbits(64)
    ATTEMPT.write_text(json.dumps({"status":"STARTED","seed":seed,"subjectsPerCondition":N,
        "radialCornerGainEnvelope":CORNER_GAIN,"startedUnix":time.time(),"vaultReads":0},indent=2)+"\n",encoding="utf-8")
    started=time.perf_counter(); model=common.load_model(common.ASSET)
    stress=condition(model,seed^0xA514,True); clean=condition(model,seed^0xC014,False)
    s=stress["pairedRmsBootstrap"]; c=clean["pairedRmsBootstrap"]
    passed=bool(s["candidateMinusBaselineMeanMm"]<=-.06 and s["ci95Mm"][1]<0 and
        c["candidateMinusBaselineMeanMm"]<=.01)
    result={"status":"COMPLETE","experiment":"M14_GNM_Synth_physical_radial_corner_envelope",
        "seed":int(seed),"topology":"GLR-663","subjectsPerCondition":N,
        "candidate":"M13 joint fit with |k1| bounded so the radial scale change at the most oblique sensor corner is at most 20 percent, using the 22 mm minimum focal and 36x24 mm sensor envelope",
        "baseline":"same M13 joint focal/cx/radial fit with unbounded k1",
        "physicalEnvelope":{"maxAbsoluteCornerRadialScaleChange":CORNER_GAIN,
            "minimumFocalMm":22.0,"sensorMm":[36.0,24.0],
            "derivedAbsoluteK1Limit":CORNER_GAIN/((36.0**2+24.0**2)/(4.0*22.0**2))},
        "stress":stress,"cleanControl":clean,
        "gate":{"stressImprovementAtMostMinus006Mm":s["candidateMinusBaselineMeanMm"]<=-.06,
            "stressPairedCiUpperBelowZero":s["ci95Mm"][1]<0,
            "cleanRegressionAtMost001Mm":c["candidateMinusBaselineMeanMm"]<=.01,"passed":passed},
        "wallClockSeconds":float(time.perf_counter()-started),"gpuVramMb":0,
        "learnedParameterCount":0,"candidateFp16Kb":0,"browserTsMs":None,"vaultReads":0,
        "claimBoundary":"Fresh GNM-Synth only; no RDF, external cohort, real camera, device, or product evidence."}
    stamp=time.strftime("%Y%m%d_%H%M%S",time.gmtime())
    digest=hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:16]
    path=OUT/f"m14_gnm_synth_{stamp}_{digest}.json"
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
