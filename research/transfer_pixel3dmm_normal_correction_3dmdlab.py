"""Evaluate frozen Pixel3DMM normal correction on four external 3dMDLab subjects."""
from __future__ import annotations
import json, pickle
from pathlib import Path
import numpy as np
from dense_ply_io import read_ply
from score_pixel3dmm_normal_shape_correction import (TARGETS, PRIORS, SIGMAS, NOSE,
    vertex_normal_cues, ratio, fit_model, predict, corrected_target, canonical_fs)
from score_3dmdlab_face_studio_surface import (uniform_surface, surface_error,
    face_region_surface_error, ANCHOR_IDS, MP_ANCHORS)
from score_3dmdlab_surface import transform_mesh, read_obj

ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'research-data'
OUT=DATA/'3dmdlab-pixel3dmm-normal-correction-transfer.json'
FS_PATH=DATA/'3dmdlab-face-studio-meshes.json'; COHORT=DATA/'3dmdlab-real'
STABLE_FS=np.asarray((33,133,362,263,61,291,152)); STABLE_SCAN=np.asarray((36,39,42,45,48,54,8))

def main():
    target=json.loads(TARGETS.read_text(encoding='utf-8')); train=target['datasets']['train']['rows']
    prior=json.loads((DATA/'realdenseface-two-view-pixel3dmm-normal-correction.json').read_text(encoding='utf-8'))
    selected=prior['selected']; sigma=selected['uvSigma']; penalty=selected['ridge']
    uv_template,uv_faces=read_ply(DATA/'UVFaceFusion/assets/canonical_mesh_flame.ply')
    uvs=np.load(DATA/'UVFaceFusion/assets/canonical_mesh_flame_uvs.npy',allow_pickle=False)
    fs_template,fs_faces=canonical_fs()
    from benchmark_uv_surface_projection import project_template
    face,bary,_=project_template(fs_template,uv_template,uv_faces)
    target_uv=np.einsum('ij,ijk->ik',bary,uvs[uv_faces[face]])
    x=np.asarray([r['positionsCm'] for r in train],float)
    y=np.asarray([corrected_target(r).reshape(-1) for r in train],float)
    cues=np.asarray([vertex_normal_cues('train',int(r['subject']),target_uv,sigma) for r in train])
    model=fit_model(x,y,cues,'coordinates_plus_dense_shape',penalty,rank=50)
    fs=json.loads(FS_PATH.read_text(encoding='utf-8'))
    dense=json.loads((DATA/'3dmdlab-two-view-dense-shape-correction-transfer.json').read_text(encoding='utf-8'))
    dense_by={int(r['subject']):np.asarray(r['positionsCm'],float).reshape(468,3) for r in dense['rows']}
    manifest=json.loads((COHORT/'input-manifest.json').read_text(encoding='utf-8'))
    with (ROOT/'research/external/itwmm/evaluation/lsfm_lms_indexes.pkl').open('rb') as f: lsfm=np.asarray(pickle.load(f),int)
    out_dir=DATA/'3dmdlab-pixel3dmm-normal-correction-meshes'; out_dir.mkdir(exist_ok=True)
    rows=[]
    for fr in fs['rows']:
        sid=int(fr['subject']); base=np.asarray(fr['geometry']['positionsCm'],float).reshape(468,3)
        cue=vertex_normal_cues('3dmdlab',sid,target_uv,sigma)
        pred=predict(model,base.reshape(1,-1),cue[None])[0].reshape(468,3)
        np.savez_compressed(out_dir/f'subject-{sid:02d}.npz',positionsCm=pred)
        scans=[]
        mr=next(r for r in manifest['rows'] if int(r['subject'])==sid)
        for sr in mr['reference_scans']:
            scan=read_obj(COHORT/sr['scan']); marks=scan[lsfm]
            aligned_base=transform_mesh(base,base[STABLE_FS],marks[STABLE_SCAN])
            aligned_pred=transform_mesh(pred,pred[STABLE_FS],marks[STABLE_SCAN])
            nose=marks[np.asarray((31,35))].mean(axis=0)
            iwd=float(np.linalg.norm(marks[39]-marks[42]))
            scanmesh=__import__('trimesh').load(COHORT/sr['scan'],force='mesh',process=False)
            scan_sample=uniform_surface(np.asarray(scanmesh.vertices),np.asarray(scanmesh.faces),70000+sid)
            methods={}
            aligned_dense=transform_mesh(dense_by[sid],dense_by[sid][STABLE_FS],marks[STABLE_SCAN])
            for name,mesh in [('Face Studio',aligned_base),('Pixel3DMM normal correction',aligned_pred),('Existing two-view dense-shape correction',aligned_dense)]:
                sample=uniform_surface(mesh,fs_faces,71000+sid)
                methods[name]={'ratio':ratio(mesh),
                    'ratioApePercent':abs(ratio(mesh)/float(sr['ratio'])-1)*100,
                    'noseSurface':surface_error(sample,scan_sample,nose,iwd),
                    'faceSurface':face_region_surface_error(sample,scan_sample,marks,iwd)}
            scans.append({'captureKey':sr['capture_key'],'referenceRatio':sr['ratio'],'methods':methods})
        rows.append({'subject':sid,'scans':scans,'positionsCm':pred.reshape(-1).tolist(),
                     'meshFile':str((out_dir/f'subject-{sid:02d}.npz').relative_to(DATA))})
    names=('Face Studio','Pixel3DMM normal correction','Existing two-view dense-shape correction')
    subject_summary={}
    for name in names:
        metrics={k:[] for k in ('ratioApePercent','noseSurfaceMeanPercentIwd','faceSurfaceMeanPercentIwd')}
        for r in rows:
            rs=[s['methods'][name] for s in r['scans']]
            metrics['ratioApePercent'].append(float(np.mean([v['ratioApePercent'] for v in rs])))
            metrics['noseSurfaceMeanPercentIwd'].append(float(np.mean([v['noseSurface']['symmetricChamferMeanPercentIwd'] for v in rs])))
            metrics['faceSurfaceMeanPercentIwd'].append(float(np.mean([v['faceSurface']['symmetricChamferMeanPercentIwd'] for v in rs])))
        subject_summary[name]={k:{'mean':float(np.mean(v)),'perSubject':v} for k,v in metrics.items()}
    delta={}
    for metric in subject_summary[names[0]]:
        a=np.asarray(subject_summary[names[1]][metric]['perSubject']); b=np.asarray(subject_summary[names[0]][metric]['perSubject'])
        d=a-b; rng=np.random.default_rng(7621+len(delta)); idx=rng.integers(0,len(d),(20000,len(d)))
        delta[metric]={'candidateMinusFaceStudioMean':float(d.mean()),'subjectBootstrap95':[float(z) for z in np.quantile(d[idx].mean(1),[.025,.975])],'subjectDeltas':d.tolist()}
    result={'dataset':'iBUG 3dMDLab real, four subjects and two registered scans each',
      'training':'RealDenseFace train only; hyperparameters frozen from RealDenseFace subject-held-out CV',
      'selected':selected,'adaptedOn3dMDLab':False,
      'alignment':'Each mesh aligned to each registered scan by seven non-nasal Face Studio/LSFM landmarks; ratios and nose-centered surface scores then computed.',
      'limits':['Four independent subjects only.','Development scan scores are custom sampled surface diagnostics, not official ITWMM ARMSE.','No 3dMDLab scans used for training or tuning.'],
      'subjectMeanSummary':subject_summary,'pairedCandidateMinusFaceStudio':delta,'rows':rows}
    OUT.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'output':str(OUT),'summary':subject_summary,'paired':delta},indent=2))
if __name__=='__main__': main()

