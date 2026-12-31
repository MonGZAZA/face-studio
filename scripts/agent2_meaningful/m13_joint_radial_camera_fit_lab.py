#!/usr/bin/env python3
"""Fresh-seed test of joint focal/cx/radial calibration on GNM-Synth."""
from __future__ import annotations

import hashlib
import json
import secrets
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import m11_fixed_camera_huber_triangulation_lab as common
import m12_radial_lens_distortion_lab as radial
import gnm_synth_lab as gnm

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"artifacts/agent2_meaningful"
N=100
BOOT=10_000
ATTEMPT=OUT/"m13_joint_radial_camera_fit_attempt.json"


def joint_camera_fit(xy,model,anchors,rigid_mask,image_wh,radial_corner_gain=None):
    image_wh=np.asarray(image_wh,dtype=np.float64)
    if image_wh.ndim==1: image_wh=np.repeat(image_wh[None],common.VIEWS,axis=0)
    ids=anchors[rigid_mask]
    template=model["template_vertex_positions"].astype(np.float64)[ids]
    active=np.arange(model["vertex_identity_basis"].shape[0])
    ib=model["vertex_identity_basis"][active][:,ids,:].astype(np.float64)
    x0=[np.zeros(len(active))]
    for yaw in np.deg2rad(np.array([-36,-18,0,18,36],dtype=np.float64)):
        x0.extend([Rotation.from_matrix(gnm.rot_y(yaw)).as_rotvec(),[0.,0.,.62]])
    x0.extend([np.array([50.]),np.array([0.]),np.array([0.])])
    x0=np.concatenate([np.asarray(q,dtype=np.float64).reshape(-1) for q in x0])
    focal_index=len(active)+6*common.VIEWS
    cx_index=focal_index+1
    k1_index=focal_index+2
    lo=np.full_like(x0,-np.inf); hi=np.full_like(x0,np.inf)
    lo[:len(active)],hi[:len(active)]=-3.,3.
    for v in range(common.VIEWS):
        off=len(active)+6*v
        lo[off:off+3],hi[off:off+3]=-1.25,1.25
        lo[off+3:off+5],hi[off+3:off+5]=-.25,.25
        lo[off+5],hi[off+5]=.25,2.
    lo[focal_index],hi[focal_index]=22.,85.
    max_shift=.12*float(np.max(image_wh[:,0])); lo[cx_index],hi[cx_index]=-max_shift,max_shift
    if radial_corner_gain is not None:
        # Bound the radial magnification at the most oblique sensor corner,
        # evaluated at the minimum allowed focal length. This is a fixed
        # physical envelope, not a cohort-fitted k1 range.
        sensor_w,sensor_h=36.,24.
        r2_corner=(sensor_w*sensor_w+sensor_h*sensor_h)/(4.*22.*22.)
        k1_limit=float(radial_corner_gain)/r2_corner
        lo[k1_index],hi[k1_index]=-k1_limit,k1_limit

    def unpack(p):
        alpha=p[:len(active)]; cams=[]
        for v in range(common.VIEWS):
            off=len(active)+6*v
            cams.append((Rotation.from_rotvec(p[off:off+3]).as_matrix(),p[off+3:off+6]))
        fmm=float(p[focal_index]); cx=float(p[cx_index]); k1=float(p[k1_index]); Ks=[]
        for width,height in image_wh:
            sw,sh=((36.,24.) if width>=height else (24.,36.))
            Ks.append(np.array([[fmm/sw*width,0,width/2+cx],[0,fmm/sh*height,height/2],[0,0,1.]]))
        return alpha,cams,np.asarray(Ks),fmm,cx,k1

    def residual(p):
        alpha,cams,Ks,_,_,k1=unpack(p)
        points=template+np.einsum("k,kij->ij",alpha,ib)
        rows=[]
        for v,(R,t) in enumerate(cams):
            cam=points@R.T+t; zz=np.maximum(cam[:,2],1e-6)
            q=cam[:,:2]/zz[:,None]; r2=np.sum(q*q,axis=1,keepdims=True)
            qd=q*(1.+k1*r2)
            uv=qd*np.array([Ks[v,0,0],Ks[v,1,1]])+np.array([Ks[v,0,2],Ks[v,1,2]])
            rows.extend((uv-xy[v,rigid_mask]).ravel())
        rows.extend((alpha*(1.2/.35)).tolist())
        return np.asarray(rows)

    def jac(p):
        alpha,cams,Ks,fmm,_,k1=unpack(p)
        points=template+np.einsum("k,kij->ij",alpha,ib)
        n=len(ids); J=np.zeros((common.VIEWS*n*2+len(active),len(p)))
        eps=1e-6
        for v,(R,t) in enumerate(cams):
            cam=points@R.T+t; xx,yy,zz=cam[:,0],cam[:,1],np.maximum(cam[:,2],1e-6)
            qx,qy=xx/zz,yy/zz; r2=qx*qx+qy*qy; fac=1.+k1*r2
            K=Ks[v]
            Ji=np.zeros((n,2,3))
            Ji[:,0,0]=K[0,0]/zz; Ji[:,0,2]=-K[0,0]*xx/(zz*zz)
            Ji[:,1,1]=K[1,1]/zz; Ji[:,1,2]=-K[1,1]*yy/(zz*zz)
            # Chain the ideal pinhole Jacobian through radial distortion.
            A=np.zeros((n,2,2))
            A[:,0,0]=fac+2*k1*qx*qx; A[:,1,1]=fac+2*k1*qy*qy
            A[:,0,1]=2*k1*qx*qy*K[0,0]/K[1,1]
            A[:,1,0]=2*k1*qx*qy*K[1,1]/K[0,0]
            Jp=np.einsum("nij,njk->nik",A,Ji)
            Jo=Jp@R; row=v*n*2; sw=np.ones(n)
            for q in range(len(active)):
                J[row:row+2*n,q]=np.einsum("nij,nj->ni",Jo,ib[q]).ravel()
            off=len(active)+6*v; rv=Rotation.from_matrix(R).as_rotvec()
            for q in range(3):
                dr=np.zeros(3);dr[q]=eps
                Rp=Rotation.from_rotvec(rv+dr).as_matrix(); Rm=Rotation.from_rotvec(rv-dr).as_matrix()
                dp=points@(Rp-Rm).T/(2*eps)
                J[row:row+2*n,off+q]=np.einsum("nij,nj->ni",Jp,dp).ravel()
            for q in range(3): J[row:row+2*n,off+3+q]=Jp[:,:,q].ravel()
            width,height=image_wh[v]; sensor_w,sensor_h=((36.,24.) if width>=height else (24.,36.))
            fd=np.column_stack((xx/zz*width/sensor_w,yy/zz*height/sensor_h))*fac[:,None]
            J[row:row+2*n,focal_index]=fd.ravel()
            J[row:row+2*n,cx_index]=np.tile([1.,0.],n)
            kd=np.column_stack((K[0,0]*qx*r2,K[1,1]*qy*r2))
            J[row:row+2*n,k1_index]=kd.ravel()
        J[common.VIEWS*n*2:,:len(active)]=np.eye(len(active))*(1.2/.35)
        return J

    scale=np.full_like(x0,.35)
    for v in range(common.VIEWS):
        off=len(active)+6*v; scale[off:off+3]=.2; scale[off+3:off+5]=.01; scale[off+5]=.03
    scale[focal_index]=15.; scale[cx_index]=30.; scale[k1_index]=.1
    fit=least_squares(residual,x0,jac=jac,bounds=(lo,hi),method="trf",max_nfev=160,
        ftol=1e-9,xtol=1e-9,gtol=1e-9,x_scale=scale)
    alpha,cams,Ks,fmm,cx,k1=unpack(fit.x)
    Rs=np.asarray([c[0] for c in cams]); ts=np.asarray([c[1] for c in cams])
    return Ks,Rs,ts,{"identity_coefficients":alpha.tolist(),"focal_mm_estimate":fmm,
        "cx_offset_px":cx,"radial_k1_estimate":k1,
        "fit_rms_px":float(np.sqrt(np.mean(fit.fun[:common.VIEWS*len(ids)*2]**2))),
        "nfev":int(fit.nfev),"success":bool(fit.success)}


def one_subject(model,rng,stress):
    ids=common.choose_anchors(model,rng,topology="glr663")
    xyz=model["template_vertex_positions"].astype(np.float64)
    ib=model["vertex_identity_basis"].astype(np.float64)
    alpha=rng.normal(0,.35,ib.shape[0]); identity=xyz+np.einsum("k,kij->ij",alpha,ib)
    target=identity[ids]; K,R,t,focal,cx,yaw=common.cameras(rng,stress)
    k1=float(rng.uniform(-.18,.18)) if stress else 0.
    sigma=rng.uniform(.55,1.75,common.VIEWS) if stress else rng.uniform(.65,.95,common.VIEWS)
    xy=np.empty((common.VIEWS,len(ids),2))
    for v in range(common.VIEWS):
        uv,_=common.project(target,K[v],R[v],t[v])
        xy[v]=radial.distort_pixels(uv,K[v],k1)+rng.normal(0,sigma[v],uv.shape)
    rigid=xyz[ids,1]>=.245
    K0,R0,T0,info0=common.estimate_pinhole_cameras(xy,model,ids,rigid,(960,1280),fit_cx_offset=True)
    K1,R1,T1,info1=joint_camera_fit(xy,model,ids,rigid,(960,1280))
    base=common.ray_fuse(xy,K0,R0,T0,np.ones((common.VIEWS,len(ids))))
    corrected=np.empty_like(xy)
    for v in range(common.VIEWS): corrected[v]=radial.undistort_pixels(xy[v],K1[v],info1["radial_k1_estimate"])
    cand=common.ray_fuse(corrected,K1,R1,T1,np.ones((common.VIEWS,len(ids))))
    e0=float(np.sqrt(np.mean(np.sum((base-target)**2,axis=1)))*1000)
    e1=float(np.sqrt(np.mean(np.sum((cand-target)**2,axis=1)))*1000)
    fw=lambda z:float(np.quantile(z[:,0],.95)-np.quantile(z[:,0],.05))*1000
    true_w,base_w,cand_w=fw(target),fw(base),fw(cand)
    return {"baselineRmsMm":e0,"candidateRmsMm":e1,"deltaMm":e1-e0,
        "trueFocalMm":focal,"baselineFocalMm":info0["focal_mm_estimate"],
        "candidateFocalMm":info1["focal_mm_estimate"],"trueCxOffsetPx":cx,
        "baselineCxOffsetPx":info0["cx_offset_px"],"candidateCxOffsetPx":info1["cx_offset_px"],
        "trueRadialK1":k1,"candidateRadialK1":info1["radial_k1_estimate"],
        "sigmaTruePx":sigma.tolist(),"faceWidthTrueMm":true_w,
        "faceWidthBaselineErrorMm":base_w-true_w,"faceWidthCandidateErrorMm":cand_w-true_w,
        "wideOffAxis":stress,"yawDeg":yaw.tolist(),"candidateFitSuccess":info1["success"]}


def condition(model,seed,stress):
    rng=np.random.default_rng(seed); rows=[]
    for i in range(N):
        rows.append(one_subject(model,rng,stress))
        if (i+1)%10==0: print(f"M13 {'stress' if stress else 'clean'} {i+1}/{N}",flush=True)
    delta=np.asarray([r["deltaMm"] for r in rows])
    return {"subjects":N,"rows":rows,"pairedRmsBootstrap":common.boot(delta,seed^0xB007),
        "meanFaceWidthAbsErrorBaselineMm":float(np.mean([abs(r["faceWidthBaselineErrorMm"]) for r in rows])),
        "meanFaceWidthAbsErrorCandidateMm":float(np.mean([abs(r["faceWidthCandidateErrorMm"]) for r in rows])),
        "meanAbsoluteK1Error":float(np.mean([abs(r["candidateRadialK1"]-r["trueRadialK1"]) for r in rows])),
        "cameraFitSuccessCount":int(sum(r["candidateFitSuccess"] for r in rows))}


def main():
    seed=secrets.randbits(64)
    if ATTEMPT.exists():
        prior=json.loads(ATTEMPT.read_text(encoding="utf-8"))
        if prior.get("status")!="RETRY_CODE_FIX":
            raise FileExistsError(f"M13 one-shot already consumed: {ATTEMPT}")
        seed=int(prior["seed"])
    ATTEMPT.write_text(json.dumps({"status":"STARTED","seed":seed,"subjectsPerCondition":N,
        "startedUnix":time.time(),"vaultReads":0,
        "recoveredSetupFailure":"Rotation helper module alias corrected before any subject completed"},indent=2)+"\n",encoding="utf-8")
    started=time.perf_counter(); model=common.load_model(common.ASSET)
    stress=condition(model,seed^0xA517,True); clean=condition(model,seed^0xC0FFEE,False)
    s,c=stress["pairedRmsBootstrap"],clean["pairedRmsBootstrap"]
    passed=bool(s["candidateMinusBaselineMeanMm"]<=-.06 and s["ci95Mm"][1]<0 and
                c["candidateMinusBaselineMeanMm"]<=.01)
    result={"status":"COMPLETE","experiment":"M13_GNM_Synth_joint_focal_cx_radial_camera_fit",
        "seed":int(seed),"topology":"GLR-663","subjectsPerCondition":N,
        "candidate":"joint rigid-face least-squares estimation of focal length, horizontal principal point, pose, identity, and one shared Brown-Conrady k1 from distorted observations; radial inverse before equal-view ray fusion; zero learned parameters",
        "baseline":"existing pinhole focal/cx fit and equal-view ray fusion on same observations",
        "stress":stress,"cleanControl":clean,
        "gate":{"stressImprovementAtMostMinus006Mm":s["candidateMinusBaselineMeanMm"]<=-.06,
            "stressPairedCiUpperBelowZero":s["ci95Mm"][1]<0,
            "cleanRegressionAtMost001Mm":c["candidateMinusBaselineMeanMm"]<=.01,
            "passed":passed},"wallClockSeconds":float(time.perf_counter()-started),
        "gpuVramMb":0,"learnedParameterCount":0,"candidateFp16Kb":0,"browserTsMs":None,
        "vaultReads":0,"claimBoundary":"Fresh GNM-Synth only; no RDF, real camera, product, or device evidence."}
    stamp=time.strftime("%Y%m%d_%H%M%S",time.gmtime())
    digest=hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:16]
    path=OUT/f"m13_gnm_synth_{stamp}_{digest}.json"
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
