"""Select a smooth local nasal residual patch by joint scan-derived metrics."""
from __future__ import annotations
import json,pickle
from pathlib import Path
import numpy as np
import trimesh
from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from score_3dmdlab_face_studio_surface import face_region_surface_error,nose_metric_errors,surface_error,uniform_surface
from score_3dmdlab_surface import transform_mesh
from score_realdenseface_anchor_corrected_shape import corrected_target,ratio
from score_realdenseface_dense_surface_shape_cues import canonical_fs,fit_model,predict,dense_shape
from score_realdenseface_dense_uv_correction import measurements,write_ply

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/"research-data"
TARGETS=DATA/"realdenseface-two-view-shape-targets.json";OUT=DATA/"two-view-uvfacefusion-local-nasal-patch-3dmdlab-results.json"
MESH_DIR=DATA/"two-view-uvfacefusion-local-nasal-patch-meshes"
RIDGES=(.1,1.,10.,100.);RANKS=(25,50,75,100);SIGMAS=(.05,.08,.12,.18,.25,.35);BETAS=(0.,.25,.5,.75,1.)
NOSE=np.asarray([168,6,197,195,5,4,1,2,129,358,98,327]);ALAR=np.asarray([129,358]);EYES=np.asarray([133,362])
STABLE_FS=(33,133,362,263,61,291,152);STABLE_SCAN=(36,39,42,45,48,54,8);ANCHORS=(31,35,39,42);NASAL_FS=(168,4,2)

def shift(base,target_ratio,sigma_iod,beta):
    p=np.asarray(base,float).reshape(468,3).copy();w=np.linalg.norm(p[129]-p[358]);eye=np.linalg.norm(p[133]-p[362]);axis=(p[129]-p[358])/max(w,1e-9)
    goal=ratio(p.reshape(-1))+beta*(target_ratio-ratio(p.reshape(-1)));delta=goal*eye-w;sigma=max(sigma_iod*eye,1e-8)
    dl=np.linalg.norm(p-p[129],axis=1);dr=np.linalg.norm(p-p[358],axis=1);den=max(1-np.exp(-.5*(w/sigma)**2),1e-8)
    g=(np.exp(-.5*(dl/sigma)**2)-np.exp(-.5*(dr/sigma)**2))/den
    return p+.5*delta*g[:,None]*axis

def bootstrap(a,b,seed):
    """Paired subject bootstrap for A minus B; one value per person."""
    d=np.asarray(a,float)-np.asarray(b,float);r=np.random.default_rng(seed);boot=r.choice(d,(50_000,len(d)),replace=True).mean(1)
    return {"meanDifference":float(d.mean()),"ci95":[float(x) for x in np.quantile(boot,[.025,.975])],"subjectsImproved":int((d<0).sum()),"subjectsWorse":int((d>0).sum())}

NASAL_RATIO_KEYS=("noseWidthOverInnerCanthal","noseLengthOverInnerCanthal","nasalHeightOverInnerCanthal","tipProtrusionOverInnerCanthal")

def ratio_errors(prediction,target):
    def values(points):
        p=np.asarray(points,float).reshape(468,3);m=measurements(p)
        eyes=p[np.asarray((33,133,362,263))]
        center=eyes.mean(axis=0)
        _,_,vh=np.linalg.svd(eyes-center,full_matrices=False)
        iwd=m["innerCanthalDistanceCm"]
        return {
            "noseWidthOverInnerCanthal":m["noseWidthOverInnerCanthal"],
            "noseLengthOverInnerCanthal":m["noseLengthOverInnerCanthal"],
            "nasalHeightOverInnerCanthal":m["nasalHeightOverInnerCanthal"],
            "tipProtrusionOverInnerCanthal":float(abs(np.dot(p[4]-center,vh[-1]))/max(iwd,1e-8)),
        }
    pred,truth=values(prediction),values(target)
    return {name:float(abs(pred[name]/max(abs(truth[name]),1e-8)-1.)*100.) for name in NASAL_RATIO_KEYS}

def joint_objective(candidate,baseline):
    # Equal-weight geometric mean of four mesh-derived nasal-ratio error ratios.
    # Add 0.1 percentage point to avoid unstable log ratios when a fold is near zero.
    return float(np.mean([np.log((candidate[k]+.1)/(baseline[k]+.1)) for k in NASAL_RATIO_KEYS]))

def local_patch(base,prediction,sigma_iod,beta):
    base=np.asarray(base,float).reshape(468,3)
    prediction=np.asarray(prediction,float).reshape(468,3)
    eye=max(float(np.linalg.norm(base[133]-base[362])),1e-8)
    anchors=base[NOSE]
    distance=np.linalg.norm(base[:,None,:]-anchors[None,:,:],axis=2).min(axis=1)
    weight=np.exp(-.5*(distance/max(sigma_iod*eye,1e-8))**2)
    return base+float(beta)*weight[:,None]*(prediction-base)

def main():
    data=json.load(open(TARGETS));tr=data['datasets']['train']['rows'];va=data['datasets']['validation']['rows']
    y=np.asarray([corrected_target(r).reshape(-1) for r in tr]);vy=np.asarray([corrected_target(r).reshape(-1) for r in va])
    uv,uvfaces=read_ply(DATA/"UVFaceFusion/assets/canonical_mesh_flame.ply");fs,fsfaces=canonical_fs();faceids,bary,mapdist=project_template(fs,uv,uvfaces)
    trroot=DATA/"dense-benchmark/uvfacefusion/realdenseface-two-view-train-all/subjects";varoot=DATA/"dense-benchmark/uvfacefusion/realdenseface-two-view-validation-all/subjects"
    x=np.asarray([dense_shape(int(r['subject']),trroot,faceids,bary,np.asarray(r['positionsCm']).reshape(468,3),uvfaces) for r in tr])
    vx=np.asarray([dense_shape(int(r['subject']),varoot,faceids,bary,np.asarray(r['positionsCm']).reshape(468,3),uvfaces) for r in va])
    ids=np.asarray([int(r['subject']) for r in tr]);model_grid=[]
    for rank in RANKS:
      for ridge in RIDGES:
        scores=[]
        for fold in range(5):
          fit,hold=np.flatnonzero(ids%5!=fold),np.flatnonzero(ids%5==fold)
          m=fit_model(x[fit].reshape(len(fit),-1),y[fit],x[fit],"coordinates",ridge,rank=rank)
          q=predict(m,x[hold].reshape(len(hold),-1),x[hold]).reshape(-1,468,3)
          for j,k in enumerate(hold):scores.append(np.linalg.norm(q[j]-y[k].reshape(468,3),axis=1).mean()*10)
        model_grid.append({"rank":rank,"ridge":ridge,"oofWholeVertexErrorMm":float(np.mean(scores))})
    selected_model=min(model_grid,key=lambda r:r['oofWholeVertexErrorMm']);rank,ridge=selected_model['rank'],selected_model['ridge']
    oof=np.zeros((len(tr),1404))
    for fold in range(5):
      fit,hold=np.flatnonzero(ids%5!=fold),np.flatnonzero(ids%5==fold)
      m=fit_model(x[fit].reshape(len(fit),-1),y[fit],x[fit],"coordinates",ridge,rank=rank)
      oof[hold]=predict(m,x[hold].reshape(len(hold),-1),x[hold])
    oof=oof.reshape(-1,468,3);base=x;base_error=float(np.linalg.norm(base-y.reshape(-1,468,3),axis=2).mean()*10)
    base_nose=float(np.linalg.norm((base-y.reshape(-1,468,3))[:,NOSE],axis=2).mean()*10)
    baseline_ratio_errors=[ratio_errors(a,b.reshape(468,3)) for a,b in zip(base,y,strict=True)]
    gates=[]
    for sigma in SIGMAS:
      for beta in BETAS:
        q=np.asarray([local_patch(a,b,sigma,beta) for a,b in zip(base,oof,strict=True)])
        whole=float(np.linalg.norm(q-y.reshape(-1,468,3),axis=2).mean()*10)
        nasal=float(np.linalg.norm(q[:,NOSE]-y.reshape(-1,468,3)[:,NOSE],axis=2).mean()*10)
        metric_rows=[ratio_errors(p,t.reshape(468,3)) for p,t in zip(q,y,strict=True)]
        metric_mean={key:float(np.mean([row[key] for row in metric_rows])) for key in NASAL_RATIO_KEYS}
        base_mean={key:float(np.mean([row[key] for row in baseline_ratio_errors])) for key in NASAL_RATIO_KEYS}
        gates.append({"sigmaIOD":sigma,"beta":beta,"wholeVertexErrorMm":whole,"nose12ErrorMm":nasal,
                      "measurementRatioApePercent":metric_mean,
                      "jointMeasurementObjective":joint_objective(metric_mean,base_mean)})
    eligible=[g for g in gates if g['wholeVertexErrorMm']<=base_error+.10 and g['nose12ErrorMm']<=base_nose+.10] or gates
    selected_gate=min(eligible,key=lambda r:(r['jointMeasurementObjective'],r['wholeVertexErrorMm'],r['nose12ErrorMm']))
    model=fit_model(x.reshape(len(x),-1),y,x,"coordinates",ridge,rank=rank)
    val_full=predict(model,vx.reshape(len(vx),-1),vx).reshape(-1,468,3)
    valpred=np.asarray([local_patch(vx[i],val_full[i],selected_gate['sigmaIOD'],selected_gate['beta']) for i in range(len(va))])
    valrows=[]
    for i,r in enumerate(va):
        path=MESH_DIR/f"realdenseface-validation-{int(r['subject']):03d}.ply";path.parent.mkdir(exist_ok=True);write_ply(path,valpred[i],fsfaces)
        vals={}
        for name,p in (("candidate",valpred[i]),("uvfacefusionMapped",vx[i])):
            e=np.linalg.norm(p-np.asarray(corrected_target(r)).reshape(468,3),axis=1)
            vals[name]={"wholeVertexMeanMm":float(e.mean()*10),"nose12VertexMeanMm":float(e[NOSE].mean()*10),
                        "ratioApePercent":float(abs(ratio(p.reshape(-1))/r['referenceRatio']-1)*100),
                        "measurementRatioApePercent":ratio_errors(p,corrected_target(r).reshape(468,3))}
        valrows.append({"subject":int(r['subject']),"metrics":vals,"measurementsCm":measurements(valpred[i]),"meshPly":str(path.relative_to(DATA))})
    # Frozen external evaluation on the same two photos used by UVFaceFusion and Face Studio.
    cohort=DATA/"3dmdlab-real";manifest=json.load(open(cohort/"input-manifest.json"));fsdata=json.load(open(DATA/"3dmdlab-face-studio-meshes.json"));fsby={int(r['subject']):r for r in fsdata['rows']}
    with (ROOT/"research/external/itwmm/evaluation/lsfm_lms_indexes.pkl").open('rb') as f:lsfm=np.asarray(pickle.load(f),dtype=int)
    ext=[];MESH_DIR.mkdir(exist_ok=True)
    for sr in manifest['rows']:
      sid=int(sr['subject']);frow=fsby[sid];raw=np.asarray(frow['geometry']['positionsCm']).reshape(468,3)
      uvpath=DATA/"dense-benchmark/uvfacefusion/3dmdlab-real-all/subjects"/str(sid)/"result.ply";uvv,faces=read_ply(uvpath)
      mapped=np.einsum("ij,ijk->ik",bary,uvv[faces[faceids]])
      mapped=transform_mesh(mapped,mapped[np.asarray(STABLE_FS)],raw[np.asarray(STABLE_FS)])
      full=predict(model,mapped.reshape(1,-1),mapped.reshape(1,468,3))[0].reshape(468,3)
      candidate=local_patch(mapped,full,selected_gate['sigmaIOD'],selected_gate['beta'])
      path=MESH_DIR/f"3dmdlab-subject-{sid}.ply";write_ply(path,candidate,fsfaces)
      pred_ratio=ratio(candidate.reshape(-1));uv_ratio=ratio(mapped.reshape(-1));raw_ratio=float(frow['measurements']['alarWidthOverInnerCanthal'])
      scan_metrics=[];nasal_metric_rows=[]
      for scanref in sr['reference_scans']:
        scan_path=cohort/scanref['scan'];scan=trimesh.load(scan_path,force='mesh',process=False);scanv=np.asarray(scan.vertices);landmarks=scanv[lsfm]
        ratio_pts=landmarks[np.asarray(ANCHORS)];iwd=float(np.linalg.norm(ratio_pts[2]-ratio_pts[3]));nose=ratio_pts[:2].mean(0)
        scan_sample=uniform_surface(scanv,np.asarray(scan.faces),seed=7230+sid)
        stable_scan=landmarks[np.asarray(STABLE_SCAN)]
        aligned_c=transform_mesh(candidate,candidate[np.asarray(STABLE_FS)],stable_scan)
        aligned_u=transform_mesh(mapped,mapped[np.asarray(STABLE_FS)],stable_scan)
        aligned_r=transform_mesh(raw,raw[np.asarray(STABLE_FS)],stable_scan)
        vals={}
        for name,p in (("candidate",aligned_c),("uvfacefusionMapped",aligned_u),("rawFaceStudio",aligned_r)):
          samples=uniform_surface(p,fsfaces,seed=8200+sid)
          vals[name]=face_region_surface_error(samples,scan_sample,landmarks,iwd)
        nasal={name:nose_metric_errors(p[np.asarray(NASAL_FS)],landmarks,iwd) for name,p in (("candidate",aligned_c),("uvfacefusionMapped",aligned_u),("rawFaceStudio",aligned_r))}
        nasal_metric_rows.append({"captureKey":scanref['capture_key'],"percentIwdAbsoluteErrors":nasal})
        nose_surface={name:surface_error(samples,scan_sample,nose,iwd) for name,p in (("candidate",aligned_c),("uvfacefusionMapped",aligned_u),("rawFaceStudio",aligned_r))
                      for samples in [uniform_surface(p,fsfaces,seed=8200+sid)]}
        scan_metrics.append({"captureKey":scanref['capture_key'],"referenceRatio":float(scanref['ratio']),
          "candidateApePercent":abs(pred_ratio/float(scanref['ratio'])-1)*100,
          "uvfacefusionApePercent":abs(uv_ratio/float(scanref['ratio'])-1)*100,
          "rawApePercent":abs(raw_ratio/float(scanref['ratio'])-1)*100,"centralFaceSurface":vals,"noseSurface":nose_surface})
      ext.append({"subject":sid,"ratio":{"candidate":pred_ratio,"uvfacefusionMapped":uv_ratio,"rawFaceStudio":raw_ratio},"scans":scan_metrics,"nasalDimensionErrors":nasal_metric_rows,
        "measurementsCm":measurements(candidate.reshape(-1)),"meshPly":str(path.relative_to(DATA))})
    def per_subject_mape(name):return np.asarray([np.mean([scan[name+"ApePercent"] for scan in r['scans']]) for r in ext])
    ext_summary={}
    for name in ("candidate","uvfacefusion","raw"):
      vals=per_subject_mape(name);ext_summary[name+"RatioMapePercent"]=float(vals.mean())
    ext_compare={}
    for name in ("uvfacefusion","raw"):ext_compare[name]=bootstrap(per_subject_mape('candidate'),per_subject_mape(name),20261800+len(ext_compare))
    surface_summary={}
    for method in ("candidate","uvfacefusionMapped","rawFaceStudio"):
      subject_values=[]
      for row in ext:
        subject_values.append(float(np.mean([s['centralFaceSurface'][method]['symmetricChamferMeanPercentIwd'] for s in row['scans']])))
      surface_summary[method]=float(np.mean(subject_values))
    central_face_delta=np.asarray([np.mean([s['centralFaceSurface']['candidate']['symmetricChamferMeanPercentIwd']-s['centralFaceSurface']['uvfacefusionMapped']['symmetricChamferMeanPercentIwd'] for s in row['scans']]) for row in ext])
    nose_surface_summary={}
    for method in ("candidate","uvfacefusionMapped","rawFaceStudio"):
      subject_values=[float(np.mean([s['noseSurface'][method]['symmetricChamferMeanPercentIwd'] for s in row['scans']])) for row in ext]
      nose_surface_summary[method]=float(np.mean(subject_values))
    nose_surface_delta=np.asarray([np.mean([s['noseSurface']['candidate']['symmetricChamferMeanPercentIwd']-s['noseSurface']['uvfacefusionMapped']['symmetricChamferMeanPercentIwd'] for s in row['scans']]) for row in ext])
    nasal_summary={}
    for dimension in ("noseLength","nasalHeight","tipProtrusion"):
      nasal_summary[dimension]={}
      for method in ("candidate","uvfacefusionMapped","rawFaceStudio"):
        subj=np.asarray([np.mean([s['percentIwdAbsoluteErrors'][method][dimension] for s in r['nasalDimensionErrors']]) for r in ext])
        nasal_summary[dimension][method]={"meanPercentIwd":float(subj.mean()),"subjectValues":subj.tolist()}
    result={"dataset":"Two-view RealDenseFace training and held-out iBUG 3dMDLab real scans", "trainingSubjects":len(tr),"validationSubjects":len(va),"externalSubjects":len(ext),
      "selectedModel":selected_model,"modelCv":model_grid,"selectedLocalNasalPatch":selected_gate,"localGateCv":gates,
      "validationRows":valrows,"externalRatioMapePercent":ext_summary,"externalRatioPairedComparisons":ext_compare,
        "externalCentralFaceSurfaceMeanPercentIwd":surface_summary,
        "candidateMinusUvfacefusionCentralFaceSurfacePercentIwd":bootstrap(central_face_delta,np.zeros_like(central_face_delta),20261820),
        "externalNoseSurfaceMeanPercentIwd":nose_surface_summary,
        "candidateMinusUvfacefusionNoseSurfacePercentIwd":bootstrap(nose_surface_delta,np.zeros_like(nose_surface_delta),20261821),
        "externalNasalDimensionAbsoluteErrorPercentIwd":nasal_summary,
        "selectionObjective":"Five-fold subject-held-out RealDenseFace training OOF selects a Gaussian-weighted local blend of the supervised 468-point residual around 12 bridge/tip/base/alar mesh anchors. Objective is the equal-weight geometric mean of APE ratios for width/IWD, nose length/IWD, nasal height/IWD, and tip protrusion/IWD (tip-to-four-eye-corner plane). Whole and 12-nose-point vertex errors must stay within +0.10 mm of mapped UVFaceFusion. No 3dMDLab labels used for selection.",
      "externalRows":ext,"protocol":"Two-view RealDenseFace-only training; all hyperparameters selected on training folds. Frozen 3dMDLab evaluation uses exactly the two photos per person supplied to Face Studio and UVFaceFusion; scan ratio and nasal surface references come from the official registered 3dMD/LSFM meshes. Four people are the independent units."}
    OUT.write_text(json.dumps(result,indent=2)+"\n",encoding='utf-8');print(json.dumps({k:result[k] for k in ('selectedModel','selectedLocalNasalPatch','externalRatioMapePercent','externalNoseSurfaceMeanPercentIwd','candidateMinusUvfacefusionNoseSurfacePercentIwd','externalCentralFaceSurfaceMeanPercentIwd','candidateMinusUvfacefusionCentralFaceSurfacePercentIwd')},indent=2))

if __name__=="__main__":main()
