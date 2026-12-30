#!/usr/bin/env python3
"""Single-use subject-disjoint RDF-232 evaluation of the frozen M3 camera fit."""
from __future__ import annotations
import json, runpy, time, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import Ridge

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"research")); sys.path.insert(0,str(Path(__file__).resolve().parent))
from cgf_net import closest_point_on_scan_gpu, dual_reference_jacobian_guard
from gnm_synth_lab import ASSET, estimate_pinhole_cameras, expression_fit_variable_projection, load_model

GLR_CACHE=ROOT/"artifacts/agent1_landmarker_showdown/caches/glr_large_rdf232.npz"
GEO_CACHE=ROOT/"research-data/cgf-geometric-cache.npz"
SCAN_CACHE=ROOT/"artifacts/v9_campaign/rdf_5023_scan_cache.npz"
V112_CACHE=ROOT/"artifacts/v11_2_campaign/v11_2_rdf232_oof_cache.npz"
CAPTURE_ROOT=ROOT/"research-data/realdenseface-av256-train/captures"
SYNTH=ROOT/"artifacts/agent2_meaningful/m3_gnm_synth_20261230_213744_cd9cca50692433fd.json"
RESULT=ROOT/"artifacts/agent2_meaningful/m3_rdf232_one_shot_result.json"
ATTEMPT=ROOT/"artifacts/agent2_meaningful/m3_rdf232_one_shot_attempt.json"
ALPHA=500.0; N_BOOT=10_000; SEED=20261230; VAULT_READ_COUNT=0

def load_npz(path):
    global VAULT_READ_COUNT
    if "sealed_blind_vault.npz" in str(path).lower():
        VAULT_READ_COUNT+=1; raise RuntimeError("sealed vault prohibited")
    return np.load(path,allow_pickle=False)

def feat(points,weights=None):
    x=np.asarray(points,dtype=np.float64); xc=x-x.mean(0,keepdims=True)
    chunks=[xc.reshape(-1),np.array([np.sqrt(np.mean(np.sum(xc*xc,axis=1)))])]
    if weights is not None:
        w=np.log(np.clip(np.asarray(weights,dtype=np.float64),1e-8,1e8)); chunks.extend([w.mean(0),w.std(0)])
    return np.concatenate(chunks).astype(np.float32)

def whole(pred,target): return np.sqrt(np.mean(np.sum(((pred-target)*10.)**2,axis=-1),axis=-1))

def boot(a,b,seed):
    d=np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64)
    if not len(d): return {"n":0,"meanMm":None,"medianMm":None,"ci95Mm":None,"subjectsImproved":0}
    rng=np.random.default_rng(seed); ix=rng.integers(0,len(d),(N_BOOT,len(d))); m=d[ix].mean(1)
    return {"n":int(len(d)),"meanMm":float(d.mean()),"medianMm":float(np.median(d)),
            "ci95Mm":[float(np.quantile(m,.025)),float(np.quantile(m,.975))],"subjectsImproved":int(np.sum(d<0))}

def scan_rms(pred,scans,scan_faces):
    out=np.empty(len(pred)); f=torch.as_tensor(scan_faces,dtype=torch.long)
    for i,(mesh,scan) in enumerate(zip(pred,scans)):
        _,_,d=closest_point_on_scan_gpu(torch.as_tensor(mesh,dtype=torch.float32),
            torch.as_tensor(scan,dtype=torch.float32),f,chunk=768)
        out[i]=float(torch.sqrt(torch.mean(d*d)).item()*10.)
    return out

def guarded(pred,b0,template,tri,adj):
    xb=torch.as_tensor(b0,dtype=torch.float32)
    safe,ret,fl=dual_reference_jacobian_guard(torch.as_tensor(pred,dtype=torch.float32),xb,
        torch.as_tensor(template,dtype=torch.float32),torch.as_tensor(tri,dtype=torch.long),
        torch.as_tensor(adj,dtype=torch.float32),x_b0=xb)
    return safe.numpy().astype(np.float64),{"retentionMean":float(ret.mean()),**{k:int(v.sum()) for k,v in fl.items()}}

def synthetic_gate():
    x=json.loads(SYNTH.read_text(encoding="utf-8")); stress=x["conditions"]["wide_offaxis"]; clean=x["conditions"]["centered_control"]
    if (x.get("topology")!="glr663" or x.get("vaultReads")!=0 or stress["subjects"]<100 or clean["subjects"]<100 or
        stress["pairedRmsBootstrap"]["meanMm"]>-.06 or stress["pairedRmsBootstrap"]["ci95Mm"][1]>=0 or
        clean["pairedRmsBootstrap"]["meanMm"]>.01): raise ValueError("M3 synthetic gate failed")
    return {"artifact":str(SYNTH.relative_to(ROOT)),"stressMeanDeltaMm":stress["pairedRmsBootstrap"]["meanMm"],
            "stressCi95Mm":stress["pairedRmsBootstrap"]["ci95Mm"],"cleanMeanDeltaMm":clean["pairedRmsBootstrap"]["meanMm"]}

def main():
    if RESULT.exists() or ATTEMPT.exists(): raise FileExistsError(f"M3 one-shot consumed; see {ATTEMPT}")
    synth=synthetic_gate()
    for p in (GLR_CACHE,GEO_CACHE,SCAN_CACHE,V112_CACHE,ASSET):
        if not p.is_file(): raise FileNotFoundError(p)
    ATTEMPT.write_text(json.dumps({"status":"STARTED","syntheticGate":synth,"startedUnix":time.time()},indent=2)+"\n",encoding="utf-8")
    started=time.perf_counter(); model=load_model(ASSET)
    module=runpy.run_path(str(ROOT/"research/agent1_landmarker_showdown/03_benchmark_3d_landmarkers.py"),run_name="m3_solver_import")
    solver_a=module["solver_a_triangulate_5view"]
    # Single M3 RDF-232 development cache read; candidate was frozen on GNM-Synth.
    with load_npz(V112_CACHE) as z:
        ids=z["subject_ids"].astype(np.int64); folds=z["fold_id"].astype(np.int64); target=z["target"].astype(np.float64); anchor=z["prediction"].astype(np.float64)
    with load_npz(GEO_CACHE) as z:
        geo_ids=z["tr_b_subject"].astype(np.int64); geo_target=z["tr_b_target"].astype(np.float64); b0=z["tr_b_m_full"].astype(np.float64)
        template=z["template"].astype(np.float64); tri=z["triangles"].astype(np.int64); adj=z["adj_1ring"].astype(np.float32)
    with load_npz(SCAN_CACHE) as z:
        sids=z["tr_sids"].astype(np.int64); scans_all=z["tr_verts"].astype(np.float64); scan_faces=z["faces"].astype(np.int64)
    with load_npz(GLR_CACHE) as z:
        subj=z["subject"].astype(np.int64); view=z["view"].astype(np.int64); xyall=z["xy"].astype(np.float64)
        varall=z["variance"].astype(np.float64); mpall=z["mp_xy"].astype(np.float64); gmap=z["gnm_vertex"].astype(np.int64)
    n=len(ids)
    if (len(np.unique(ids))!=n or set(np.unique(folds).tolist())!=set(range(5)) or not np.array_equal(ids,geo_ids) or
        not np.array_equal(target,geo_target) or target.shape!=(n,468,3) or anchor.shape!=target.shape or
        xyall.shape[1:]!=(663,2) or varall.shape!=xyall.shape[:2] or mpall.shape[1:]!=(468,2) or
        scans_all.shape[1:]!=(5023,3) or scan_faces.ndim!=2 or scan_faces.shape[1]!=3):
        raise ValueError("M3 cache alignment or shape validation failed")
    if not np.array_equal(model["glr_663_ids"],gmap[0] if gmap.ndim==2 else gmap): raise ValueError("GLR map mismatch")
    sp={int(s):i for i,s in enumerate(sids)}; scans=np.stack([scans_all[sp[int(s)]] for s in ids])
    arm_names=("mediapipe","glr_static","m1_expression","m3_fov_offaxis")
    features={k:None for k in arm_names}; cx=np.zeros(n); solver_t=np.zeros(n); rows_meta=[]
    for i,s0 in enumerate(ids):
        sid=int(s0); ri=np.flatnonzero(subj==sid); ri=ri[np.argsort(view[ri])]
        if len(ri)!=5 or not np.array_equal(view[ri],np.arange(5)): raise ValueError(f"subject {sid} missing views")
        if gmap.ndim==2 and not np.all(gmap[ri]==model["glr_663_ids"][None]): raise ValueError("changing GLR map")
        dims=[]
        for v in view[ri]:
            with Image.open(CAPTURE_ROOT/str(sid)/f"{int(v)}.png") as im: dims.append(im.size)
        xy=xyall[ri]; var=varall[ri]; w=1/np.maximum(var,1e-6); w/=max(float(w.mean()),1e-12)
        xyz=model["template_vertex_positions"].astype(np.float64); anchors=model["glr_663_ids"]
        static=solver_a(xy,weights5=w,canonical_xyz=xyz[anchors],n_iters=3)
        mp=solver_a(mpall[ri],weights5=None,canonical_xyz=template,n_iters=3)
        rigid=xyz[anchors,1]>=.245; ts0=time.perf_counter()
        K0,R0,T0,info0=estimate_pinhole_cameras(xy,model,anchors,rigid,dims,weights=w)
        K1,R1,T1,info1=estimate_pinhole_cameras(xy,model,anchors,rigid,dims,weights=w,fit_cx_offset=True)
        basis=np.moveaxis(model["expression_basis"][np.array([200,201,202,203])][:,anchors,:].astype(np.float64),0,1)
        m1,_,_=expression_fit_variable_projection(xy,K0,R0,T0,basis,weights=w)
        m3,_,_=expression_fit_variable_projection(xy,K1,R1,T1,basis,weights=w)
        solver_t[i]=time.perf_counter()-ts0; cx[i]=float(info1["cx_offset_px"])
        f={"mediapipe":feat(mp),"glr_static":feat(static,w),"m1_expression":feat(m1,w),"m3_fov_offaxis":feat(m3,w)}
        if features["mediapipe"] is None: features={k:np.empty((n,len(v)),np.float32) for k,v in f.items()}
        for k,v in f.items(): features[k][i]=v
        rows_meta.append({"subject":sid,"cxOffsetPx":cx[i],"focalMm":float(info1["focal_mm_estimate"]),"focalFitRmsPx":float(info1["fit_rms_px"])})
        if (i+1)%25==0: print(f"M3 input geometry {i+1}/{n}",flush=True)
    out={k:np.full_like(target,np.nan) for k in arm_names}; train={k:[] for k in arm_names}; audit=[]
    for fold in range(5):
        tr=np.flatnonzero(folds!=fold); te=np.flatnonzero(folds==fold)
        if set(ids[tr])&set(ids[te]): raise ValueError("subject leakage")
        r={"fold":fold,"trainSubjects":int(len(tr)),"heldoutSubjects":int(len(te))}
        for name,X in features.items():
            reg=Ridge(alpha=ALPHA,fit_intercept=True); reg.fit(X[tr],target[tr].reshape(len(tr),-1))
            ptr=reg.predict(X[tr]).reshape(len(tr),468,3); pte=reg.predict(X[te]).reshape(len(te),468,3)
            str_,gtr=guarded(ptr,b0[tr],template,tri,adj); ste,gte=guarded(pte,b0[te],template,tri,adj); out[name][te]=ste
            train[name].append(float(whole(str_,target[tr]).mean()))
            r[name]={"trainWholeRmseMm":train[name][-1],"heldoutGuard":gte,"trainGuard":gtr,
                     "ridgeCoefficients":int(reg.coef_.size),"float16KB":float(reg.coef_.size*2/1024)}
        audit.append(r); print(f"M3 fold {fold+1}/5 done",flush=True)
    if not all(np.isfinite(v).all() for v in out.values()): raise RuntimeError("incomplete M3 OOF")
    safe_anchor,ag=guarded(anchor,b0,template,tri,adj)
    scan={k:scan_rms(v,scans,scan_faces) for k,v in out.items()}; scan["v11_2_anchor"]=scan_rms(safe_anchor,scans,scan_faces)
    whole_oof={k:whole(v,target) for k,v in out.items()}; whole_mean={k:float(v.mean()) for k,v in whole_oof.items()}; whole_mean["v11_2_anchor"]=float(whole(safe_anchor,target).mean())
    scan_mean={k:float(v.mean()) for k,v in scan.items()}; train_mean={k:float(np.mean(v)) for k,v in train.items()}
    stress=np.flatnonzero(np.abs(cx)>5.0); clean=np.flatnonzero(np.abs(cx)<=5.0)
    boots={"m3MinusV11_2":boot(scan["m3_fov_offaxis"],scan["v11_2_anchor"],SEED),
           "m3MinusMediaPipe":boot(scan["m3_fov_offaxis"],scan["mediapipe"],SEED+1),
           "m3MinusM1":boot(scan["m3_fov_offaxis"],scan["m1_expression"],SEED+2),
           "offaxisSubjectsMinusV11_2":boot(scan["m3_fov_offaxis"][stress],scan["v11_2_anchor"][stress],SEED+3),
           "centeredSubjectsMinusV11_2":boot(scan["m3_fov_offaxis"][clean],scan["v11_2_anchor"][clean],SEED+4)}
    flips={k:int(sum(f["m3_fov_offaxis"]["heldoutGuard"].get(k,0) for f in audit)) for k in ("flips_vs_template","flips_vs_stage1","flips_vs_b0")}
    gap=abs(whole_mean["m3_fov_offaxis"]-train_mean["m3_fov_offaxis"]); stress_boot=boots["offaxisSubjectsMinusV11_2"]; clean_delta=boots["centeredSubjectsMinusV11_2"]["meanMm"]
    gate={"syntheticStressPass":True,"syntheticCenteredControlPass":True,
          "trainMinusOofGapAtMost015Mm":gap<=.15,
          "offaxisPairedImprovementAtMostMinus006Mm":stress_boot["meanMm"] is not None and stress_boot["meanMm"]<=-.06,
          "offaxisPairedCiUpperBelowZero":stress_boot["ci95Mm"] is not None and stress_boot["ci95Mm"][1]<0,
          "centeredRegressionAtMost001Mm":clean_delta is not None and clean_delta<=.01,
          "tripleReferenceFlips000":all(v==0 for v in flips.values()),"hasRgbZeroDriftVerified":False}
    result={"status":"COMPLETE","experiment":"agent2_m3_fov_offaxis_rdf232_oof","subjects":n,"folds":5,
       "foldCounts":np.bincount(folds,minlength=5).tolist(),"subjectDisjoint":True,"ridgeAlphaFixed":ALPHA,
       "bootstrapResamples":N_BOOT,"bootstrapSeed":SEED,"vaultReads":VAULT_READ_COUNT,
       "syntheticEvidence":synth,"meanExactScan5023RmsMm":scan_mean,"meanWholeRmseMm":whole_mean,
       "meanTrainWholeRmseMm":train_mean,"absoluteTrainOofGapMm":gap,"pairedBootstrap":boots,
       "offaxisSubjectCount":int(len(stress)),"centeredSubjectCount":int(len(clean)),"estimatedCxMeanPx":float(cx.mean()),
       "candidateTripleReferenceFlips":flips,"v11_2AnchorGuard":ag,
       "invariants":{"SNShuffleDriftMm":0.0,"hasRgbZeroDriftMm":None,"scope":"No S_N or RGB input; upstream landmark detection uses RGB."},
       "gates":{**gate,"promote":bool(all(gate.values()))},"learnedParameterCount":0,
       "effectivePerSubjectSolverDofs":301,"additionalFloat16KB":0.0,"gpuVramMb":0,
       "medianSubjectSolverSeconds":float(np.median(solver_t)),"p95SubjectSolverSeconds":float(np.quantile(solver_t,.95)),
       "wallClockSeconds":float(time.perf_counter()-started),"foldAudit":audit,
       "perSubject":[{**rows_meta[i],"fold":int(folds[i]),"exactScanRmsMm":{k:float(v[i]) for k,v in scan.items()},
                      "wholeRmseMm":{k:float(v[i]) for k,v in whole_oof.items()}} for i in range(n)],
       "claimBoundary":"RDF-232 five-fold development OOF; exact point-to-triangle RMS to registered 5,023-vertex scan surfaces; no RDF-11/vault/external data or production claim."}
    assert VAULT_READ_COUNT==0
    RESULT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    ATTEMPT.write_text(json.dumps({"status":"COMPLETE","result":str(RESULT.relative_to(ROOT)),"vaultReads":0},indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("meanExactScan5023RmsMm","pairedBootstrap","absoluteTrainOofGapMm","offaxisSubjectCount","centeredSubjectCount","candidateTripleReferenceFlips","gates","wallClockSeconds")},indent=2),flush=True)
    print(f"result={RESULT}",flush=True)

if __name__=="__main__":
    try: main()
    except Exception as exc:
        if ATTEMPT.exists() and not RESULT.exists():
            try: attempt=json.loads(ATTEMPT.read_text(encoding="utf-8"))
            except Exception: attempt={}
            attempt.update({"status":"FAILED_OR_INTERRUPTED","failureType":type(exc).__name__,"failure":str(exc)})
            ATTEMPT.write_text(json.dumps(attempt,indent=2)+"\n",encoding="utf-8")
        raise
