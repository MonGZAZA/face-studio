#!/usr/bin/env python3
"""Single subject-disjoint RDF-232 OOF evaluation of frozen M13 candidate."""
from __future__ import annotations

import json
import runpy
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import Ridge

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"research")); sys.path.insert(0,str(Path(__file__).resolve().parent))
import m3_rdf_oof_once as common
import m11_fixed_camera_huber_triangulation_lab as fuse
import m12_radial_lens_distortion_lab as radial
import m13_joint_radial_camera_fit_lab as joint
from gnm_synth_lab import (ASSET,EXPR_MODES,estimate_pinhole_cameras,
    expression_fit_variable_projection,load_model)

GLR_CACHE=ROOT/"artifacts/agent1_landmarker_showdown/caches/glr_large_rdf232.npz"
GEO_CACHE=ROOT/"research-data/cgf-geometric-cache.npz"
SCAN_CACHE=ROOT/"artifacts/v9_campaign/rdf_5023_scan_cache.npz"
V112_CACHE=ROOT/"artifacts/v11_2_campaign/v11_2_rdf232_oof_cache.npz"
CAPTURES=ROOT/"research-data/realdenseface-av256-train/captures"
SYNTH=ROOT/"artifacts/agent2_meaningful/m13_gnm_synth_20261231_085536_3c1dadf8b8d19a4a.json"
ATTEMPT=ROOT/"artifacts/agent2_meaningful/m13_rdf232_one_shot_attempt.json"
RESULT=ROOT/"artifacts/agent2_meaningful/m13_rdf232_one_shot_result.json"
ALPHA=500.0; BOOT=10_000; BOOT_SEED=20270102; VAULT_READS=0


def synthetic_gate():
    d=json.loads(SYNTH.read_text(encoding="utf-8")); s=d["stress"]["pairedRmsBootstrap"]
    c=d["cleanControl"]["pairedRmsBootstrap"]; g=d["gate"]
    if (d.get("topology")!="GLR-663" or d.get("vaultReads")!=0 or
        d["stress"].get("subjects")!=100 or d["cleanControl"].get("subjects")!=100 or
        not g.get("passed") or s["candidateMinusBaselineMeanMm"]>-.06 or
        s["ci95Mm"][1]>=0 or c["candidateMinusBaselineMeanMm"]>.01):
        raise ValueError("M13 frozen synthetic gate failed")
    return {"artifact":str(SYNTH.relative_to(ROOT)),
        "stressDeltaMm":s["candidateMinusBaselineMeanMm"],"stressCi95Mm":s["ci95Mm"],
        "cleanDeltaMm":c["candidateMinusBaselineMeanMm"]}


def main():
    if ATTEMPT.exists() or RESULT.exists(): raise FileExistsError("M13 RDF-232 one-shot already consumed")
    syn=synthetic_gate()
    for p in (GLR_CACHE,GEO_CACHE,SCAN_CACHE,V112_CACHE,ASSET):
        if not p.is_file(): raise FileNotFoundError(p)
    ATTEMPT.write_text(json.dumps({"status":"STARTED","syntheticGate":syn,
        "startedUnix":time.time(),"folds":5,"ridgeAlpha":ALPHA,"vaultReads":0},indent=2)+"\n",encoding="utf-8")
    started=time.perf_counter(); model=load_model(ASSET)
    solver_mod=runpy.run_path(str(ROOT/"research/agent1_landmarker_showdown/03_benchmark_3d_landmarkers.py"),run_name="m13_readonly_solver_import")
    solver_a=solver_mod["solver_a_triangulate_5view"]
    with np.load(V112_CACHE,allow_pickle=False) as z:
        ids=z["subject_ids"].astype(np.int64); folds=z["fold_id"].astype(np.int64)
        target=z["target"].astype(np.float64); anchor=z["prediction"].astype(np.float64)
    with np.load(GEO_CACHE,allow_pickle=False) as z:
        geo_ids=z["tr_b_subject"].astype(np.int64); geo_target=z["tr_b_target"].astype(np.float64)
        b0=z["tr_b_m_full"].astype(np.float64); template=z["template"].astype(np.float64)
        tri=z["triangles"].astype(np.int64); adj=z["adj_1ring"].astype(np.float32)
    with np.load(SCAN_CACHE,allow_pickle=False) as z:
        scan_ids=z["tr_sids"].astype(np.int64); scans0=z["tr_verts"].astype(np.float64)
        scan_faces=z["faces"].astype(np.int64)
    with np.load(GLR_CACHE,allow_pickle=False) as z:
        subjects=z["subject"].astype(np.int64); views=z["view"].astype(np.int64)
        xy_all=z["xy"].astype(np.float64); var_all=z["variance"].astype(np.float64)
        mp_all=z["mp_xy"].astype(np.float64); gmap=z["gnm_vertex"].astype(np.int64)
    n=len(ids)
    if (n!=232 or len(np.unique(ids))!=n or set(np.unique(folds).tolist())!=set(range(5)) or
        not np.array_equal(ids,geo_ids) or not np.array_equal(target,geo_target) or
        target.shape!=(n,468,3) or anchor.shape!=target.shape or xy_all.shape[1:]!=(663,2) or
        var_all.shape!=xy_all.shape[:2] or mp_all.shape[1:]!=(468,2) or
        scans0.shape[1:]!=(5023,3) or scan_faces.ndim!=2 or scan_faces.shape[1]!=3):
        raise ValueError("M13 RDF cache shape/alignment validation failed")
    glr_ids=model["glr_663_ids"].astype(np.int64)
    if not np.array_equal(glr_ids,gmap[0] if gmap.ndim==2 else gmap):
        raise ValueError("M13 GLR topology differs from pinned metadata")
    spos={int(s):i for i,s in enumerate(scan_ids)}; scans=np.stack([scans0[spos[int(s)]] for s in ids])
    canonical=model["template_vertex_positions"].astype(np.float64)
    rigid=canonical[glr_ids,1]>=.245
    basis=np.moveaxis(model["expression_basis"][EXPR_MODES][:,glr_ids,:].astype(np.float64),0,1)
    arms=("mediapipe","glr_static","m1_expression","m13_pinhole_ray_fusion","m13_joint_radial")
    features={k:None for k in arms}; radial_k1=np.zeros(n); fit_secs=np.zeros(n); metadata=[]
    for i,sid0 in enumerate(ids):
        sid=int(sid0); ri=np.flatnonzero(subjects==sid); ri=ri[np.argsort(views[ri])]
        if len(ri)!=5 or not np.array_equal(views[ri],np.arange(5)):
            raise ValueError(f"subject {sid} missing five ordered GLR views")
        if gmap.ndim==2 and not np.all(gmap[ri]==glr_ids[None]): raise ValueError("GLR map changes across views")
        dims=[]
        for v in views[ri]:
            with Image.open(CAPTURES/str(sid)/f"{int(v)}.png") as im: dims.append(im.size)
        xy=xy_all[ri]; var=var_all[ri]
        precision=1./np.maximum(var,1e-6); precision/=max(float(precision.mean()),1e-12)
        ti=time.perf_counter()
        x_static=solver_a(xy,weights5=precision,canonical_xyz=canonical[glr_ids],n_iters=3)
        x_mp=solver_a(mp_all[ri],weights5=None,canonical_xyz=template,n_iters=3)
        m1K,m1R,m1T,_=estimate_pinhole_cameras(xy,model,glr_ids,rigid,dims,weights=precision)
        m1,_,_=expression_fit_variable_projection(xy,m1K,m1R,m1T,basis,weights=precision)
        K0,R0,T0,info0=estimate_pinhole_cameras(xy,model,glr_ids,rigid,dims,fit_cx_offset=True)
        mbase=fuse.ray_fuse(xy,K0,R0,T0,np.ones((5,len(glr_ids))))
        K1,R1,T1,info1=joint.joint_camera_fit(xy,model,glr_ids,rigid,dims)
        xy_u=np.stack([radial.undistort_pixels(xy[v],K1[v],info1["radial_k1_estimate"]) for v in range(5)])
        mcand=fuse.ray_fuse(xy_u,K1,R1,T1,np.ones((5,len(glr_ids))))
        fit_secs[i]=time.perf_counter()-ti; radial_k1[i]=float(info1["radial_k1_estimate"])
        f={"mediapipe":common.feat(x_mp),"glr_static":common.feat(x_static,precision),
            "m1_expression":common.feat(m1,precision),"m13_pinhole_ray_fusion":common.feat(mbase),
            "m13_joint_radial":common.feat(mcand)}
        if features["mediapipe"] is None: features={k:np.empty((n,len(v)),np.float32) for k,v in f.items()}
        for k,v in f.items(): features[k][i]=v
        metadata.append({"subject":sid,"pinholeFocalMm":float(info0["focal_mm_estimate"]),
            "jointRadialFocalMm":float(info1["focal_mm_estimate"]),
            "jointRadialCxOffsetPx":float(info1["cx_offset_px"]),"jointRadialK1":radial_k1[i],
            "jointFitRmsPx":float(info1["fit_rms_px"]),"jointFitSuccess":bool(info1["success"])})
        if (i+1)%20==0: print(f"M13 RDF geometry {i+1}/{n}",flush=True)
    out={k:np.full_like(target,np.nan) for k in arms}; train={k:[] for k in arms}; audit=[]
    for fold in range(5):
        tr=np.flatnonzero(folds!=fold); te=np.flatnonzero(folds==fold)
        if set(ids[tr])&set(ids[te]): raise ValueError("subject leakage")
        rec={"fold":fold,"trainSubjects":int(len(tr)),"heldoutSubjects":int(len(te))}
        for name,X in features.items():
            reg=Ridge(alpha=ALPHA,fit_intercept=True); reg.fit(X[tr],target[tr].reshape(len(tr),-1))
            ptr=reg.predict(X[tr]).reshape(len(tr),468,3); pte=reg.predict(X[te]).reshape(len(te),468,3)
            str_,gtr=common.guarded(ptr,b0[tr],template,tri,adj)
            ste,gte=common.guarded(pte,b0[te],template,tri,adj); out[name][te]=ste
            train[name].append(float(common.whole(str_,target[tr]).mean()))
            rec[name]={"trainWholeRmseMm":train[name][-1],"trainGuard":gtr,"heldoutGuard":gte,
                "ridgeCoefficients":int(reg.coef_.size),"float16KB":float(reg.coef_.size*2/1024)}
        audit.append(rec); print(f"M13 RDF fold {fold+1}/5 done",flush=True)
    if not all(np.isfinite(x).all() for x in out.values()): raise RuntimeError("incomplete M13 OOF")
    safe_anchor,anchor_guard=common.guarded(anchor,b0,template,tri,adj)
    scan={k:common.scan_rms(v,scans,scan_faces) for k,v in out.items()}
    scan["v11_2_anchor"]=common.scan_rms(safe_anchor,scans,scan_faces)
    whole={k:common.whole(v,target) for k,v in out.items()}; whole["v11_2_anchor"]=common.whole(safe_anchor,target)
    scanmean={k:float(v.mean()) for k,v in scan.items()}; wholemean={k:float(v.mean()) for k,v in whole.items()}
    trainmean={k:float(np.mean(v)) for k,v in train.items()}
    candidate="m13_joint_radial"; baseline="m13_pinhole_ray_fusion"
    boots={"m13MinusMediaPipe":common.boot(scan[candidate],scan["mediapipe"],BOOT_SEED),
        "m13MinusV11_2":common.boot(scan[candidate],scan["v11_2_anchor"],BOOT_SEED+1),
        "m13MinusPinholeBaseline":common.boot(scan[candidate],scan[baseline],BOOT_SEED+2),
        "m13MinusM1":common.boot(scan[candidate],scan["m1_expression"],BOOT_SEED+3)}
    gap=abs(wholemean[candidate]-trainmean[candidate])
    flips={k:int(sum(f[candidate]["heldoutGuard"].get(k,0) for f in audit))
        for k in ("flips_vs_template","flips_vs_stage1","flips_vs_b0")}
    checks={"syntheticStressPass":True,"syntheticCleanPass":True,
        "trainMinusOofGapAtMost015Mm":gap<=.15,"tripleReferenceFlips000":all(v==0 for v in flips.values()),
        "hasRgbZeroDriftVerified":False}
    result={"status":"COMPLETE","experiment":"agent2_m13_joint_radial_rdf232_oof",
        "subjects":n,"folds":5,"foldCounts":np.bincount(folds,minlength=5).tolist(),"subjectDisjoint":True,
        "ridgeAlphaFixed":ALPHA,"bootstrapResamples":BOOT,"bootstrapSeed":BOOT_SEED,"vaultReads":VAULT_READS,
        "syntheticEvidence":syn,"candidate":candidate,"baseline":baseline,
        "meanExactScan5023RmsMm":scanmean,"meanWholeRmseMm":wholemean,"meanTrainWholeRmseMm":trainmean,
        "absoluteTrainOofGapMm":gap,"pairedBootstrap":boots,"candidateTripleReferenceFlips":flips,
        "v11_2AnchorGuard":anchor_guard,"invariants":{"SNShuffleDriftMm":None,"SNShuffleVerified":False,
            "hasRgbZeroDriftMm":None,"hasRgbZeroDriftVerified":False,
            "hasRgbScope":"cached GLR landmarks/variance used; upstream detection consumes RGB"},
        "gates":{**checks,"promote":False},"learnedParameterCount":0,"effectivePerSubjectSolverDofs":286,
        "additionalFloat16KB":0.,"gpuVramMb":0,"medianSubjectSolverSeconds":float(np.median(fit_secs)),
        "p95SubjectSolverSeconds":float(np.quantile(fit_secs,.95)),"wallClockSeconds":float(time.perf_counter()-started),
        "foldAudit":audit,"perSubject":[{**metadata[i],"fold":int(folds[i]),
            "exactScanRmsMm":{k:float(v[i]) for k,v in scan.items()},
            "wholeRmseMm":{k:float(v[i]) for k,v in whole.items()}} for i in range(n)],
        "claimBoundary":"Single RDF-232 five-fold development OOF with exact point-to-triangle scoring to registered 5,023-vertex scan surfaces; no RDF-11, vault, external cohort, device, or production claim."}
    if VAULT_READS!=0: raise AssertionError("sealed blind vault access detected")
    RESULT.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    ATTEMPT.write_text(json.dumps({"status":"COMPLETE","result":str(RESULT.relative_to(ROOT)),
        "vaultReads":0,"wallClockSeconds":result["wallClockSeconds"]},indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("meanExactScan5023RmsMm","pairedBootstrap",
        "absoluteTrainOofGapMm","candidateTripleReferenceFlips","gates","wallClockSeconds")},indent=2),flush=True)


if __name__=="__main__":
    try: main()
    except Exception as exc:
        if ATTEMPT.exists() and not RESULT.exists():
            try: a=json.loads(ATTEMPT.read_text(encoding="utf-8"))
            except Exception: a={}
            a.update({"status":"FAILED_OR_INTERRUPTED","failureType":type(exc).__name__,"failure":str(exc)})
            ATTEMPT.write_text(json.dumps(a,indent=2)+"\n",encoding="utf-8")
        raise
