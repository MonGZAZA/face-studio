"""Evaluate a frozen UV-surface blend plus train-selected nasal ratio warp."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from dense_ply_io import read_ply
from benchmark_uv_surface_projection import project_template
from score_realdenseface_anchor_corrected_shape import corrected_target, ratio as face_ratio
from score_realdenseface_dense_surface_shape_cues import canonical_fs, dense_shape
from score_realdenseface_dense_uv_correction import measurements, write_ply
from score_3dmdlab_face_studio_surface import apply_ratio_to_mesh

ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'research-data'
TARGETS=DATA/'realdenseface-two-view-shape-targets.json'
FS_3DMD=DATA/'3dmdlab-face-studio-meshes.json'
OUT=DATA/'two-view-uvbase-component-ratio-hybrid.json'
ALPHA=0.5
RIDGES=(0.001,0.01,0.1,1.,10.,100.)
SIGMAS=(0.04,0.08,0.12,0.16,0.24)

def feat(mesh):
    m=measurements(mesh)
    return np.log(np.maximum([m['noseLengthOverInnerCanthal'],m['nasalHeightOverInnerCanthal'],m['noseDepthOverInnerCanthal']],1e-8))

def fit(x,y,ridge):
    mean=x.mean(axis=0); sd=np.maximum(x.std(axis=0),1e-8)
    z=(x-mean)/sd; design=np.column_stack([np.ones(len(z)),z])
    penalty=np.eye(design.shape[1])*ridge; penalty[0,0]=0
    beta=np.linalg.solve(design.T@design+penalty,design.T@y)
    return {'mean':mean,'sd':sd,'beta':beta}

def pred(model,x):
    return np.exp(np.column_stack([np.ones(len(x)),(x-model['mean'])/model['sd']])@model['beta'])

def warp(vertices,target_ratio,sigma_factor):
    vertices=np.asarray(vertices,dtype=np.float64).reshape(468,3)
    right,left=vertices[129].copy(),vertices[358].copy()
    eye=float(np.linalg.norm(vertices[133]-vertices[362])); width=float(np.linalg.norm(right-left))
    scale=float(target_ratio)*eye/max(width,1e-12); center=(right+left)*.5
    nr=center+(right-center)*scale; nl=center+(left-center)*scale
    sigma=max(float(sigma_factor)*eye,1e-8)
    wr=np.exp(-np.sum((vertices-right)**2,axis=1)/(2*sigma*sigma))[:,None]
    wl=np.exp(-np.sum((vertices-left)**2,axis=1)/(2*sigma*sigma))[:,None]
    out=vertices+wr*(nr-right)+wl*(nl-left)
    return out

def main():
    targets=json.loads(TARGETS.read_text()); tr=targets['datasets']['train']['rows']; va=targets['datasets']['validation']['rows']
    uv_template,uv_faces=read_ply(DATA/'UVFaceFusion/assets/canonical_mesh_flame.ply'); fs_template,fs_faces=canonical_fs()
    face_ids,bary,mapping=project_template(fs_template,uv_template,uv_faces)
    train_root=DATA/'dense-benchmark/uvfacefusion/realdenseface-two-view-train-all/subjects'
    val_root=DATA/'dense-benchmark/uvfacefusion/realdenseface-two-view-validation-all/subjects'
    def base(row,uv_root):
        raw=np.asarray(row['positionsCm'],float).reshape(468,3)
        dense=dense_shape(int(row['subject']),uv_root,face_ids,bary,raw,uv_faces)
        return raw+ALPHA*(dense-raw)
    train_meshes=[base(r,train_root) for r in tr]
    X=np.asarray([feat(m) for m in train_meshes]); y=np.log(np.asarray([r['referenceRatio'] for r in tr])); ids=np.asarray([int(r['subject']) for r in tr])
    candidates=[]; fold_splits=[]
    for fold in range(5):
        fit_ids=np.flatnonzero(ids%5!=fold); held=np.flatnonzero(ids%5==fold)
        fold_splits.append((fit_ids,held))
    for ridge in RIDGES:
        oof=np.zeros(len(tr))
        for fit_ids,held in fold_splits:
            oof[held]=pred(fit(X[fit_ids],y[fit_ids],ridge),X[held])
        ratio_mape=float(np.mean(np.abs(oof/np.exp(y)-1)*100))
        for sigma in SIGMAS:
            errors=[]
            for i,r in enumerate(tr):
                w=warp(train_meshes[i],oof[i],sigma)
                target=corrected_target(r).reshape(468,3)
                errors.append(float(np.linalg.norm(w-target,axis=1).mean()*10.))
            candidates.append({'ridge':ridge,'sigmaEyeWidth':sigma,'oofRatioMapePercent':ratio_mape,
                               'oofWholeVertexErrorMm':float(np.mean(errors))})
    selected_ridge=min(RIDGES,key=lambda a:min(c['oofRatioMapePercent'] for c in candidates if c['ridge']==a))
    selected_sigma=min((c for c in candidates if c['ridge']==selected_ridge),key=lambda c:c['oofWholeVertexErrorMm'])['sigmaEyeWidth']
    selected={'ridge':selected_ridge,'sigmaEyeWidth':selected_sigma,
              'oofRatioMapePercent':min(c['oofRatioMapePercent'] for c in candidates if c['ridge']==selected_ridge),
              'oofWholeVertexErrorMm':min(c['oofWholeVertexErrorMm'] for c in candidates if c['ridge']==selected_ridge)}
    model=fit(X,y,selected_ridge)
    def create_rows(rows,root,tag):
        output=[]; folder=DATA/f'two-view-uvbase-component-ratio-hybrid-{tag}-meshes'; folder.mkdir(exist_ok=True)
        for r in rows:
            if 'positionsCm' not in r and 'geometry' in r:
                r={**r,'positionsCm':r['geometry']['positionsCm']}
            raw=np.asarray(r['positionsCm'],float).reshape(468,3); b=base(r,root); ratio_hat=float(pred(model,feat(b)[None])[0]); warped=warp(b,ratio_hat,selected_sigma)
            mesh_path=folder/f"subject-{int(r['subject']):03d}.ply"; write_ply(mesh_path,warped,fs_faces)
            output.append({'subject':int(r['subject']),'positionsCm':warped.reshape(-1).tolist(),'ratio':face_ratio(warped),
                'predictedRatio':ratio_hat,'referenceRatio':r.get('referenceRatio'),'baseMeasurements':measurements(b),
                'measurements':measurements(warped),'meshPly':str(mesh_path.relative_to(DATA))})
        return output
    val=create_rows(va,val_root,'realdenseface-validation')
    fs=json.loads(FS_3DMD.read_text()); ext=create_rows(fs['rows'],DATA/'dense-benchmark/uvfacefusion/3dmdlab-real-all/subjects','3dmdlab')
    result={'method':'Fixed alpha=0.5 blend of Face Studio and canonical-projected two-view UVFaceFusion surface, followed by a locally smooth alar warp to a ridge-predicted ratio from nose length, nasal height and nose depth over inner-canthal distance.',
      'blendAlpha':ALPHA,'blendAlphaSource':'Previously selected on AST-Face subject-held-out geometry folds; not selected on RealDenseFace validation or 3dMDLab.',
      'ratioModelTraining':'232 RealDenseFace two-view official training identities; five-fold subject CV selects ridge using scan-derived alar-width/inner-canthal ratio MAPE. Within the selected ridge, the Gaussian alar-warp radius is chosen by OOF whole-vertex scan-target error.',
      'selected':selected,'candidateScores':candidates,'trainSubjects':len(tr),'validationSubjects':len(va),'externalSubjects':len(ext),
      'canonicalMappingDistance':{'mean':float(mapping.mean()),'p95':float(np.quantile(mapping,.95))},'validationRows':val,'externalRows':ext,
      'limitations':['External cohort has four independent subjects.','Base blend alpha was selected on AST-Face, not RealDenseFace.','The ratio warp changes local alar geometry; the independent shape metrics must be checked after warping.']}
    OUT.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'output':str(OUT),'selected':selected,'validationSubjects':len(val),'externalSubjects':len(ext)},indent=2))
if __name__=='__main__': main()
