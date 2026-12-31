#!/usr/bin/env python3
"""Fresh-seed test of row-dependent camera yaw correction for 5-view capture."""
from __future__ import annotations

import hashlib
import json
import secrets
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import gnm_synth_lab as gnm
import m11_fixed_camera_huber_triangulation_lab as common
import m12_radial_lens_distortion_lab as radial
import m13_joint_radial_camera_fit_lab as m13

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"artifacts/agent2_meaningful"
N=100
MAX_SWEEP_DEG=3.0
ATTEMPT=OUT/"m15_rolling_shutter_yaw_attempt.json"


def rolling_camera_fit(xy,model,anchors,rigid_mask,image_wh):
    image_wh=np.asarray(image_wh,dtype=np.float64)
    if image_wh.ndim==1: image_wh=np.repeat(image_wh[None],common.VIEWS,axis=0)
    local=np.flatnonzero(rigid_mask); ids=anchors[rigid_mask]
    template=model["template_vertex_positions"].astype(np.float64)[ids]
    active=np.arange(model["vertex_identity_basis"].shape[0])
    ib=model["vertex_identity_basis"][active][:,ids,:].astype(np.float64)
    x0=[np.zeros(len(active))]
    for yaw in np.deg2rad(np.array([-36,-18,0,18,36],dtype=np.float64)):
        x0.extend([Rotation.from_matrix(gnm.rot_y(yaw)).as_rotvec(),[0.,0.,.62]])
    x0.extend([np.array([50.]),np.array([0.]),np.array([0.]),np.zeros(common.VIEWS)])
    x0=np.concatenate([np.asarray(q,dtype=np.float64).reshape(-1) for q in x0])
    focal_i=len(active)+6*common.VIEWS; cx_i=focal_i+1; k1_i=focal_i+2
    span_i=k1_i+1
    lo=np.full_like(x0,-np.inf); hi=np.full_like(x0,np.inf)
    lo[:len(active)],hi[:len(active)]=-3.,3.
    for v in range(common.VIEWS):
        off=len(active)+6*v
        lo[off:off+3],hi[off:off+3]=-1.25,1.25
        lo[off+3:off+5],hi[off+3:off+5]=-.25,.25
        lo[off+5],hi[off+5]=.25,2.
    lo[focal_i],hi[focal_i]=22.,85.
    cxlim=.12*float(np.max(image_wh[:,0])); lo[cx_i],hi[cx_i]=-cxlim,cxlim

    def unpack(p):
        alpha=p[:len(active)]; cams=[]
        for v in range(common.VIEWS):
            off=len(active)+6*v
            cams.append((Rotation.from_rotvec(p[off:off+3]).as_matrix(),p[off+3:off+6]))
        fmm=float(p[focal_i]); cx=float(p[cx_i]); k1=float(p[k1_i]); spans=p[span_i:span_i+common.VIEWS]
        Ks=[]
        for width,height in image_wh:
            sw,sh=((36.,24.) if width>=height else (24.,36.))
            Ks.append(np.array([[fmm/sw*width,0,width/2+cx],[0,fmm/sh*height,height/2],[0,0,1.]]))
        return alpha,cams,np.asarray(Ks),fmm,cx,k1,spans

    rowfrac=np.stack([xy[v,local,1]/image_wh[v,1]-.5 for v in range(common.VIEWS)])

    def project_rows(points,cams,Ks,k1,spans):
        projected=[]; row_rot=[]; row_t=[]
        for v,(R0,t0) in enumerate(cams):
            Ds=np.asarray([Rotation.from_rotvec([0.,float(spans[v]*a),0.]).as_matrix() for a in rowfrac[v]])
            Rr=np.einsum("nij,jk->nik",Ds,R0); tr=Ds@t0
            cam=np.einsum("nij,nj->ni",Rr,points)+tr; zz=np.maximum(cam[:,2],1e-6)
            q=cam[:,:2]/zz[:,None]; r2=np.sum(q*q,axis=1,keepdims=True)
            qd=q*(1.+k1*r2); uv=qd*np.array([Ks[v,0,0],Ks[v,1,1]])+np.array([Ks[v,0,2],Ks[v,1,2]])
            projected.append(uv); row_rot.append(Rr); row_t.append(tr)
        return np.asarray(projected),row_rot,row_t

    def residual(p):
        alpha,cams,Ks,_,_,k1,spans=unpack(p)
        points=template+np.einsum("k,kij->ij",alpha,ib)
        uv,_,_=project_rows(points,cams,Ks,k1,spans)
        return np.concatenate([(uv[v]-xy[v,local]).ravel() for v in range(common.VIEWS)]+
                              [(alpha*(1.2/.35)).ravel()])

    def jac(p):
        alpha,cams,Ks,fmm,_,k1,spans=unpack(p)
        points=template+np.einsum("k,kij->ij",alpha,ib)
        uv,row_rot,row_t=project_rows(points,cams,Ks,k1,spans)
        n=len(ids); J=np.zeros((common.VIEWS*n*2+len(active),len(p))); eps=1e-6
        for v,(R0,t0) in enumerate(cams):
            Rr=row_rot[v]; cam=np.einsum("nij,nj->ni",Rr,points)+row_t[v]
            xx,yy,zz=cam[:,0],cam[:,1],np.maximum(cam[:,2],1e-6)
            qx,qy=xx/zz,yy/zz; r2=qx*qx+qy*qy; fac=1.+k1*r2; K=Ks[v]
            Ji=np.zeros((n,2,3)); Ji[:,0,0]=K[0,0]/zz; Ji[:,0,2]=-K[0,0]*xx/(zz*zz)
            Ji[:,1,1]=K[1,1]/zz; Ji[:,1,2]=-K[1,1]*yy/(zz*zz)
            A=np.zeros((n,2,2)); A[:,0,0]=fac+2*k1*qx*qx; A[:,1,1]=fac+2*k1*qy*qy
            A[:,0,1]=2*k1*qx*qy*K[0,0]/K[1,1]; A[:,1,0]=2*k1*qx*qy*K[1,1]/K[0,0]
            Jp=np.einsum("nij,njk->nik",A,Ji); row=v*n*2
            Jo=Jp@Rr
            for q in range(len(active)):
                J[row:row+2*n,q]=np.einsum("nij,nj->ni",Jo,ib[q]).ravel()
            off=len(active)+6*v; rv=Rotation.from_matrix(R0).as_rotvec()
            for q in range(3):
                dr=np.zeros(3);dr[q]=eps
                Rp=Rotation.from_rotvec(rv+dr).as_matrix(); Rm=Rotation.from_rotvec(rv-dr).as_matrix()
                dp=np.empty_like(points)
                for j,a in enumerate(rowfrac[v]):
                    D=Rotation.from_rotvec([0.,float(spans[v]*a),0.]).as_matrix()
                    dp[j]=points[j]@(D@Rp).T + D@t0 - (points[j]@(D@Rm).T + D@t0)
                dp/=2*eps
                J[row:row+2*n,off+q]=np.einsum("nij,nj->ni",Jp,dp).ravel()
            for q in range(3):
                D=np.asarray([Rotation.from_rotvec([0.,float(spans[v]*a),0.]).as_matrix() for a in rowfrac[v]])
                J[row:row+2*n,off+3+q]=np.einsum("nij,nj->ni",Jp,D[:,:,q]).ravel()
            width,height=image_wh[v]; sw,sh=((36.,24.) if width>=height else (24.,36.))
            fd=np.column_stack((xx/zz*width/sw,yy/zz*height/sh))*fac[:,None]
            J[row:row+2*n,focal_i]=fd.ravel(); J[row:row+2*n,cx_i]=np.tile([1.,0.],n)
            J[row:row+2*n,k1_i]=np.column_stack((K[0,0]*qx*r2,K[1,1]*qy*r2)).ravel()
            sp=spans[v]; uvp=project_rows(points,cams,Ks,k1,np.where(np.arange(common.VIEWS)==v,sp+eps,spans))[0][v]
            uvm=project_rows(points,cams,Ks,k1,np.where(np.arange(common.VIEWS)==v,sp-eps,spans))[0][v]
            J[row:row+2*n,span_i+v]=((uvp-uvm)/(2*eps)).ravel()
        J[common.VIEWS*n*2:,:len(active)]=np.eye(len(active))*(1.2/.35)
        return J

    scale=np.full_like(x0,.35)
    for v in range(common.VIEWS):
        off=len(active)+6*v; scale[off:off+3]=.2; scale[off+3:off+5]=.01; scale[off+5]=.03
    scale[focal_i]=15.;scale[cx_i]=30.;scale[k1_i]=.1;scale[span_i:]=np.deg2rad(2.)
    fit=least_squares(residual,x0,jac=jac,bounds=(lo,hi),method="trf",max_nfev=160,
        ftol=1e-9,xtol=1e-9,gtol=1e-9,x_scale=scale)
    alpha,cams,Ks,fmm,cx,k1,spans=unpack(fit.x)
    Rs=np.asarray([c[0] for c in cams]); ts=np.asarray([c[1] for c in cams])
    return Ks,Rs,ts,{"focalMm":fmm,"cxOffsetPx":cx,"radialK1":k1,
        "rowYawSpanRad":spans.tolist(),"fitRmsPx":float(np.sqrt(np.mean(fit.fun[:common.VIEWS*len(ids)*2]**2))),
        "success":bool(fit.success),"nfev":int(fit.nfev)}


def rolling_fuse(xy,K,R,t,k1,spans,height):
    V,n,_=xy.shape; centers=np.asarray([-R[v].T@t[v] for v in range(V)]); eye=np.eye(3); out=np.empty((n,3))
    xu=np.stack([radial.undistort_pixels(xy[v],K[v],k1) for v in range(V)])
    for i in range(n):
        A=np.zeros((3,3));b=np.zeros(3)
        for v in range(V):
            q=np.array([(xu[v,i,0]-K[v,0,2])/K[v,0,0],(xu[v,i,1]-K[v,1,2])/K[v,1,1],1.])
            row=xy[v,i,1]/height-.5; D=Rotation.from_rotvec([0.,float(spans[v]*row),0.]).as_matrix()
            d=R[v].T@D.T@q;d/=np.linalg.norm(d);P=eye-np.outer(d,d);A+=P;b+=P@centers[v]
        out[i]=np.linalg.solve(A+1e-12*eye,b)
    return out


def render_rolling(target,K,R,t,span,height):
    xy=[]
    for v in range(common.VIEWS):
        rf=np.zeros(len(target)); uv=None
        for _ in range(4):
            Ds=np.asarray([Rotation.from_rotvec([0.,float(span[v]*a),0.]).as_matrix() for a in rf])
            Rr=np.einsum("nij,jk->nik",Ds,R[v]);tr=Ds@t[v]
            cam=np.einsum("nij,nj->ni",Rr,target)+tr;zz=np.maximum(cam[:,2],1e-6)
            uv=np.column_stack((K[v,0,0]*cam[:,0]/zz+K[v,0,2],K[v,1,1]*cam[:,1]/zz+K[v,1,2]))
            rf=uv[:,1]/height-.5
        xy.append(uv)
    return np.asarray(xy)


def one_subject(model,rng,stress):
    ids=common.choose_anchors(model,rng,topology="glr663"); xyz=model["template_vertex_positions"].astype(np.float64)
    ib=model["vertex_identity_basis"].astype(np.float64); coeff=rng.normal(0,.35,ib.shape[0])
    identity=xyz+np.einsum("k,kij->ij",coeff,ib); target=identity[ids]
    K,R,t,focal,cx,yaw=common.cameras(rng,stress)
    spans=np.deg2rad(rng.uniform(-MAX_SWEEP_DEG,MAX_SWEEP_DEG,common.VIEWS)) if stress else np.zeros(common.VIEWS)
    sigma=rng.uniform(.55,1.75,common.VIEWS) if stress else rng.uniform(.65,.95,common.VIEWS)
    xy=render_rolling(target,K,R,t,spans,1280)
    xy+=rng.normal(0,1.,xy.shape)*sigma[:,None,None]
    rigid=xyz[ids,1]>=.245
    K0,R0,T0,info0=m13.joint_camera_fit(xy,model,ids,rigid,(960,1280))
    xu0=np.stack([radial.undistort_pixels(xy[v],K0[v],info0["radial_k1_estimate"]) for v in range(common.VIEWS)])
    base=common.ray_fuse(xu0,K0,R0,T0,np.ones((common.VIEWS,len(ids))))
    K1,R1,T1,info1=rolling_camera_fit(xy,model,ids,rigid,(960,1280))
    cand=rolling_fuse(xy,K1,R1,T1,info1["radialK1"],np.asarray(info1["rowYawSpanRad"]),1280)
    e0=float(np.sqrt(np.mean(np.sum((base-target)**2,axis=1)))*1000.)
    e1=float(np.sqrt(np.mean(np.sum((cand-target)**2,axis=1)))*1000.)
    return {"baselineRmsMm":e0,"candidateRmsMm":e1,"deltaMm":e1-e0,
        "trueRowYawSpanDeg":np.rad2deg(spans).tolist(),"estimatedRowYawSpanDeg":np.rad2deg(info1["rowYawSpanRad"]).tolist(),
        "baselineK1":float(info0["radial_k1_estimate"]),"candidateK1":info1["radialK1"],
        "baselineFitRmsPx":info0["fit_rms_px"],"candidateFitRmsPx":info1["fitRmsPx"],
        "baselineSuccess":bool(info0["success"]),"candidateSuccess":bool(info1["success"]),
        "focalMm":float(focal),"cameraYawDeg":yaw.tolist(),"stress":bool(stress)}


def condition(model,seed,stress):
    rng=np.random.default_rng(seed);rows=[]
    for i in range(N):
        rows.append(one_subject(model,rng,stress))
        if (i+1)%10==0: print(f"M15 {'stress' if stress else 'clean'} {i+1}/{N}",flush=True)
    d=np.asarray([r["deltaMm"] for r in rows]); boot=common.boot(d,int(seed^0xB015))
    return {"subjects":N,"rows":rows,"pairedRmsBootstrap":boot,
        "baselineMeanRmsMm":float(np.mean([r["baselineRmsMm"] for r in rows])),
        "candidateMeanRmsMm":float(np.mean([r["candidateRmsMm"] for r in rows])),
        "baselineSuccessCount":int(sum(r["baselineSuccess"] for r in rows)),
        "candidateSuccessCount":int(sum(r["candidateSuccess"] for r in rows)),
        "baselineMedianFitRmsPx":float(np.median([r["baselineFitRmsPx"] for r in rows])),
        "candidateMedianFitRmsPx":float(np.median([r["candidateFitRmsPx"] for r in rows]))}


def main():
    if ATTEMPT.exists(): raise FileExistsError(f"M15 run already consumed: {ATTEMPT}")
    seed=secrets.randbits(64)
    ATTEMPT.write_text(json.dumps({"status":"STARTED","seed":seed,"subjectsPerCondition":N,
        "maxAbsRollingYawSweepDeg":MAX_SWEEP_DEG,"startedUnix":time.time(),"vaultReads":0},indent=2)+"\n",encoding="utf-8")
    started=time.perf_counter();model=common.load_model(common.ASSET)
    stress=condition(model,seed^0xA515,True);clean=condition(model,seed^0xC015,False)
    s=stress["pairedRmsBootstrap"];c=clean["pairedRmsBootstrap"]
    passed=bool(s["candidateMinusBaselineMeanMm"]<=-.06 and s["ci95Mm"][1]<0 and
        c["candidateMinusBaselineMeanMm"]<=.01 and stress["candidateSuccessCount"]>=95 and clean["candidateSuccessCount"]>=95)
    result={"status":"COMPLETE","experiment":"M15_GNM_Synth_rolling_shutter_yaw_correction",
        "seed":int(seed),"topology":"GLR-663","subjectsPerCondition":N,
        "physicalFailureMode":"row-dependent camera yaw during rolling sensor readout in five-view capture",
        "model":"per-row pose R(tau)=exp([0, omega_y*tau, 0]) R0 with constant optical center; five independent top-to-bottom yaw spans are estimated from rigid GLR correspondences",
        "baseline":"M13 joint global-shutter focal/cx/radial fit and equal-view static ray fusion",
        "candidate":"same fit augmented by one row-yaw span per view; undistort and inverse-rotate each observed ray to the central row before equal-view fusion",
        "stressSpec":{"rollingYawSpanDegreesUniform":[-MAX_SWEEP_DEG,MAX_SWEEP_DEG],"readoutSeconds":0.040,
            "equivalentAngularRateDegreesPerSecondUniform":[-75.0,75.0],"readoutModel":"linear normalized sensor row",
            "camera":"M11 wide/off-axis 22-26 mm camera family","noisePx":[.55,1.75]},
        "cleanSpec":{"rollingYawSpanDegrees":[0,0],"noisePx":[.65,.95]},
        "stress":stress,"cleanControl":clean,
        "gate":{"stressImprovementAtMostMinus006Mm":s["candidateMinusBaselineMeanMm"]<=-.06,
            "stressPairedCiUpperBelowZero":s["ci95Mm"][1]<0,"cleanRegressionAtMost001Mm":c["candidateMinusBaselineMeanMm"]<=.01,
            "stressCandidateFitsAtLeast95":stress["candidateSuccessCount"]>=95,
            "cleanCandidateFitsAtLeast95":clean["candidateSuccessCount"]>=95,"passed":passed},
        "wallClockSeconds":float(time.perf_counter()-started),"gpuVramMb":0,"learnedParameterCount":0,
        "candidateFp16Kb":0,"browserTsMs":None,"vaultReads":0,
        "claimBoundary":"Fresh GNM-Synth only; no physical phone, RDF, external cohort, product, or device evidence."}
    stamp=time.strftime("%Y%m%d_%H%M%S",time.gmtime());digest=hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:16]
    path=OUT/f"m15_gnm_synth_{stamp}_{digest}.json"
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    ATTEMPT.write_text(json.dumps({"status":"COMPLETE","seed":int(seed),"result":str(path.relative_to(ROOT)),
        "gatePassed":passed,"wallClockSeconds":result["wallClockSeconds"],"vaultReads":0},indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"result":str(path),"gate":result["gate"],"stress":s,"clean":c,
        "wallClockSeconds":result["wallClockSeconds"]},indent=2),flush=True)


if __name__=="__main__":
    try:main()
    except Exception as exc:
        if ATTEMPT.exists():
            try:a=json.loads(ATTEMPT.read_text(encoding="utf-8"))
            except Exception:a={}
            if a.get("status")=="STARTED":
                a.update({"status":"FAILED_OR_INTERRUPTED","failureType":type(exc).__name__,"failure":str(exc)})
                ATTEMPT.write_text(json.dumps(a,indent=2)+"\n",encoding="utf-8")
        raise
