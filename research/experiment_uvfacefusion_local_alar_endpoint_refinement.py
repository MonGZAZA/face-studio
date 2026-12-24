"""Use a learned target ratio to deform only a smooth local alar patch."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from experiment_realdenseface_dense_cue_multiobjective_sweep import direct_metrics
from score_realdenseface_anchor_corrected_shape import corrected_target, ratio
from score_realdenseface_dense_surface_shape_cues import canonical_fs, fit_model, predict, dense_shape
from score_realdenseface_dense_uv_correction import measurements, write_ply
from score_spiga_ratio import reference

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/"research-data"
TARGETS=DATA/"realdenseface-shape-correction-targets.json"
MF_RAW=DATA/"realdenseface-shape-correction-multiface-predictions.json"
OUT=DATA/"uvfacefusion-local-alar-refinement-results.json"
MESH_DIR=DATA/"uvfacefusion-local-alar-refinement-meshes"
RANK,RIDGE=100,10.0
SIGMAS=(.07,.10,.15,.20,.30,.50)
BETAS=(.5,.75,1.0)
MAX_WHOLE_REGRESSION_MM=.10
NOSE=np.asarray([168,6,197,195,5,4,1,2,129,358,98,327])


def local_shift(base:np.ndarray,target_ratio:float,sigma_iod:float,beta:float)->np.ndarray:
    p=np.asarray(base,float).reshape(468,3).copy()
    width=np.linalg.norm(p[129]-p[358]); eye=np.linalg.norm(p[133]-p[362])
    axis=(p[129]-p[358])/max(width,1e-9)
    goal=ratio(p.reshape(-1))+beta*(target_ratio-ratio(p.reshape(-1)))
    delta=goal*eye-width
    sigma=max(sigma_iod*eye,1e-8)
    dl=np.linalg.norm(p-p[129],axis=1);dr=np.linalg.norm(p-p[358],axis=1)
    other=float(np.exp(-.5*(width/sigma)**2));denom=max(1-other,1e-8)
    weight=(np.exp(-.5*(dl/sigma)**2)-np.exp(-.5*(dr/sigma)**2))/denom
    return p+(.5*delta*weight[:,None])*axis


def ci(a:np.ndarray,b:np.ndarray,seed:int)->dict:
    d=a-b;rng=np.random.default_rng(seed);bs=rng.choice(d,(50_000,len(d)),replace=True).mean(axis=1)
    return {"candidateMinusBaseline":float(d.mean()),"ci95":[float(x) for x in np.quantile(bs,[.025,.975])],
            "candidateBetter":int(np.sum(d<0)),"candidateWorse":int(np.sum(d>0))}


def main()->None:
    data=json.loads(TARGETS.read_text());tr=data["datasets"]["train"]["rows"];va=data["datasets"]["validation"]["rows"]
    y=np.asarray([corrected_target(r).reshape(-1) for r in tr]);vy=np.asarray([corrected_target(r).reshape(-1) for r in va])
    uv,uvfaces=read_ply(DATA/"UVFaceFusion/assets/canonical_mesh_flame.ply");fs,fsfaces=canonical_fs()
    face_ids,bary,_=project_template(fs,uv,uvfaces)
    trainroot=DATA/"dense-benchmark/uvfacefusion/realdenseface-av256-train-all/subjects";valroot=DATA/"dense-benchmark/uvfacefusion/realdenseface-av256-validation-all/subjects"
    x=np.asarray([dense_shape(int(r["subject"]),trainroot,face_ids,bary,np.asarray(r["positionsCm"]).reshape(468,3),uvfaces) for r in tr])
    vx=np.asarray([dense_shape(int(r["subject"]),valroot,face_ids,bary,np.asarray(r["positionsCm"]).reshape(468,3),uvfaces) for r in va])
    ids=np.asarray([int(r["subject"]) for r in tr]);oof=np.zeros((len(tr),1404))
    for fold in range(5):
        fit,hold=np.flatnonzero(ids%5!=fold),np.flatnonzero(ids%5==fold)
        m=fit_model(x[fit].reshape(len(fit),-1),y[fit],x[fit],"coordinates",RIDGE,rank=RANK)
        oof[hold]=predict(m,x[hold].reshape(len(hold),-1),x[hold])
    oof=oof.reshape(-1,468,3);base=x
    base_whole=float(np.linalg.norm(base-y.reshape(-1,468,3),axis=2).mean()*10)
    configs=[]
    for sigma in SIGMAS:
        for beta in BETAS:
            p=np.asarray([local_shift(a,ratio(b.reshape(-1)),sigma,beta) for a,b in zip(base,oof,strict=True)])
            whole=float(np.linalg.norm(p-y.reshape(-1,468,3),axis=2).mean()*10)
            nose=float(np.linalg.norm(p[:,NOSE]-y.reshape(-1,468,3)[:,NOSE],axis=2).mean()*10)
            rm=float(np.mean([abs(ratio(q.reshape(-1))/row["referenceRatio"]-1)*100 for q,row in zip(p,tr,strict=True)]))
            configs.append({"sigmaIOD":sigma,"targetRatioFraction":beta,"oofWholeVertexErrorMm":whole,"oofNose12ErrorMm":nose,"oofRatioMapePercent":rm})
    eligible=[c for c in configs if c["oofWholeVertexErrorMm"]<=base_whole+MAX_WHOLE_REGRESSION_MM]
    if not eligible: eligible=configs
    selected=min(eligible,key=lambda c:(c["oofRatioMapePercent"],c["oofNose12ErrorMm"],c["oofWholeVertexErrorMm"]))
    model=fit_model(x.reshape(len(x),-1),y,x,"coordinates",RIDGE,rank=RANK)
    val_pred=predict(model,vx.reshape(len(vx),-1),vx).reshape(-1,468,3)
    candidate_val=np.asarray([local_shift(vx[i],ratio(val_pred[i].reshape(-1)),selected["sigmaIOD"],selected["targetRatioFraction"]) for i in range(len(va))])
    MESH_DIR.mkdir(exist_ok=True);valrows=[]
    for i,row in enumerate(va):
        valrows.append({"subject":int(row["subject"]),"candidate":direct_metrics(candidate_val[i],row,vy[i]),
            "uvfacefusionMapped":direct_metrics(vx[i],row,vy[i]),"rawFaceStudio":direct_metrics(np.asarray(row["positionsCm"]).reshape(468,3),row,vy[i]),
            "measurementsCm":measurements(candidate_val[i]),"meshPly":str((MESH_DIR/f"realdenseface-validation-{int(row['subject']):03d}.ply").relative_to(DATA))})
        write_ply(MESH_DIR/f"realdenseface-validation-{int(row['subject']):03d}.ply",candidate_val[i],fsfaces)
    valcmp={}
    for baseline in ("uvfacefusionMapped","rawFaceStudio"):
        valcmp[baseline]={}
        for metric in ("wholeVertexMeanMm","nose12VertexMeanMm","ratioApePercent"):
            a=np.asarray([r["candidate"][metric] for r in valrows]);b=np.asarray([r[baseline][metric] for r in valrows])
            valcmp[baseline][metric]=ci(a,b,20261500+len(valcmp[baseline]))|{"candidateMean":float(a.mean()),"baselineMean":float(b.mean())}
    mf=json.loads(MF_RAW.read_text());extrows=[]
    for item in mf["rows"]:
        ds,sid=item["dataset"],int(item["subject"]);raw=np.asarray(item["rawPositionsCm"]).reshape(468,3)
        uvc,faces=read_ply(DATA/"dense-benchmark/uvfacefusion"/f"{ds}-all/subjects/{sid}/result.ply")
        mapped=np.einsum("ij,ijk->ik",bary,uvc[uvfaces[face_ids]])
        from score_3dmdlab_surface import transform_mesh
        stable=np.asarray([33,133,362,263,61,291,152]);mapped=transform_mesh(mapped,mapped[stable],raw[stable])
        pred=predict(model,mapped.reshape(1,-1),mapped.reshape(1,468,3))[0].reshape(468,3)
        cand=local_shift(mapped,ratio(pred.reshape(-1)),selected["sigmaIOD"],selected["targetRatioFraction"])
        root=DATA/ds;manifest=json.loads((root/"input-manifest.json").read_text());capture=next(r for r in manifest["rows"] if int(r["subject"])==sid)
        marks=json.loads((root/"reference-marks.json").read_text());pts=reference(capture["annotation_photos"],[marks[item["identity"]][p["camera"]] for p in capture["annotation_photos"]])
        gt=float(np.linalg.norm(pts[0]-pts[1])/np.linalg.norm(pts[2]-pts[3]));rr=lambda p:ratio(p.reshape(-1))
        path=MESH_DIR/f"{ds}-{sid}.ply";write_ply(path,cand,fsfaces)
        extrows.append({"dataset":ds,"subject":sid,"referenceRatio":gt,"candidateRatio":rr(cand),"uvfacefusionRatio":rr(mapped),"rawRatio":rr(raw),
            "candidateApePercent":abs(rr(cand)/gt-1)*100,"uvfacefusionApePercent":abs(rr(mapped)/gt-1)*100,"rawApePercent":abs(rr(raw)/gt-1)*100,
            "measurementsCm":measurements(cand.reshape(-1)),"meshPly":str(path.relative_to(DATA))})
    ext={"subjects":len(extrows),"rows":extrows}
    for name in ("candidate","uvfacefusion","raw"):ext[name+"RatioMapePercent"]=float(np.mean([r[name+"ApePercent"] for r in extrows]))
    for name in ("uvfacefusion","raw"):ext.setdefault("paired",{})[name]=ci(np.asarray([r["candidateApePercent"] for r in extrows]),np.asarray([r[name+"ApePercent"] for r in extrows]),20261510+len(ext.get("paired",{})))
    result={"hypothesis":"Transfer only a predicted alar-width correction onto UVFaceFusion, through a smooth local field, to improve ratio while preserving its scan geometry.",
        "selection":"Rank100/ridge10 mapping fixed from prior train-only sweep. Five-fold OOF predictions select local sigma and fraction of predicted ratio correction. Eligible gates must keep whole-vertex OOF error within 0.10 mm of unmodified UVFaceFusion. No validation or Multiface labels used for selection.",
        "trainingSubjects":len(tr),"validationSubjects":len(va),"baselineOofWholeErrorMm":base_whole,"selected":selected,"allGateScores":configs,
        "validationComparisons":valcmp,"validationRows":valrows,"multifaceExternal":ext}
    OUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"selected":selected,"baselineOofWholeErrorMm":base_whole,"validation":valcmp,"external":{k:v for k,v in ext.items() if k!="rows"}},indent=2))


if __name__=="__main__":main()
