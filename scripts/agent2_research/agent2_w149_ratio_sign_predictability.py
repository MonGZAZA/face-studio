"""W149: subject-disjoint input-only prediction of signed ratio-error direction."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, brier_score_loss, log_loss, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, permutation_test_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path('/content/workspace')
OUT=ROOT/'artifacts/agent2_colab_explorer'
FUSED=OUT/'agent2_w124_soft_ratio_anchor_fuse_output.json'
RESULT=OUT/'agent2_w149_ratio_sign_predictability_result.json'
PROGRESS=OUT/'agent2_w149_ratio_sign_predictability_progress.json'
SEED=20261490
FEATURES=('logRawFusedRatio','meanPerViewLog2DRatio','stdPerViewLog2DRatio',
          'medianNormalizedCrossViewResidual','stdNormalizedCrossViewResidual')
ANCHORS=np.asarray([33,133,362,263,168,6,70,300],np.int64)


def align(points,reference):
    source=points[ANCHORS,:2].astype(np.float64); target=reference[ANCHORS,:2].astype(np.float64)
    sm,tm=source.mean(axis=0),target.mean(axis=0); xs,ys=source-sm,target-tm
    u,s,vt=np.linalg.svd(xs.T@ys); correction=np.eye(2); correction[-1,-1]=np.sign(np.linalg.det(u@vt))
    rot=u@correction@vt; scale=float(np.sum(s*np.diag(correction))/max(float(np.sum(xs*xs)),1e-12))
    return ((points[:,:2].astype(np.float64)-sm)@(scale*rot)+tm).astype(np.float32)


def mesh_ratio(mesh):
    return float(np.linalg.norm(mesh[129]-mesh[358])/max(float(np.linalg.norm(mesh[133]-mesh[362])),1e-9))


def boot_metrics(y,prob,seed):
    rng=np.random.default_rng(seed); pos=np.flatnonzero(y==1); neg=np.flatnonzero(y==0)
    vals={k:np.empty(10_000,np.float64) for k in ('rocAuc','balancedAccuracy','brier','logLoss')}
    for b in range(10_000):
        ix=np.concatenate([rng.choice(neg,len(neg),replace=True),rng.choice(pos,len(pos),replace=True)])
        yy,pp=y[ix],prob[ix]; pred=(pp>=.5).astype(np.int8)
        vals['rocAuc'][b]=roc_auc_score(yy,pp)
        vals['balancedAccuracy'][b]=balanced_accuracy_score(yy,pred)
        vals['brier'][b]=brier_score_loss(yy,pp)
        vals['logLoss'][b]=log_loss(yy,pp,labels=[0,1])
    out={}
    point={'rocAuc':roc_auc_score(y,prob),'balancedAccuracy':balanced_accuracy_score(y,(prob>=.5).astype(np.int8)),
           'brier':brier_score_loss(y,prob),'logLoss':log_loss(y,prob,labels=[0,1])}
    for k,v in vals.items():
        ci=np.quantile(v,(.025,.975)); out[k]={'estimate':float(point[k]),'ci95':[float(ci[0]),float(ci[1])]}
    return out


def main():
    started=time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W149 must run on Colab Pro NVIDIA L4')
    rows=json.loads(FUSED.read_text())
    if len(rows)!=232: raise RuntimeError(f'expected 232 RDF-232 subjects, got {len(rows)}')
    geo=np.load(Path('/content/nvme_cache/cgf-geometric-cache.npz'),allow_pickle=False)
    subject=np.asarray([int(r['subject']) for r in rows],np.int64)
    if geo['tr_b_subject'].astype(int).tolist()!=subject.tolist(): raise RuntimeError('subject order mismatch')
    target=geo['tr_b_target'].astype(np.float32)
    base_mesh=geo['tr_b_m_full'].astype(np.float32)
    raw_meshes=np.asarray([np.asarray(r['rawMesh'],np.float32).reshape(468,3) for r in rows])
    if not np.isfinite(raw_meshes).all(): raise RuntimeError('non-finite raw fused mesh')
    import sys
    sys.path.insert(0,str(ROOT/'research'))
    from cgf_net import local_jacobian_topology_guard
    faces=torch.as_tensor(geo['triangles'].astype(np.int64),device='cuda',dtype=torch.long)
    adj=torch.as_tensor(geo['adj_1ring'].astype(np.float32),device='cuda')
    safe_raw,_,guard_flips=local_jacobian_topology_guard(
        torch.as_tensor(base_mesh,device='cuda'),torch.as_tensor(raw_meshes-base_mesh,device='cuda'),
        faces,adj,min_ratio=.10,steps=12)
    raw_meshes=safe_raw.cpu().numpy().astype(np.float32)
    if int(guard_flips.sum().item())!=0: raise RuntimeError('raw label mesh retained triangle flips')
    x=np.empty((232,len(FEATURES)),np.float64); y=np.empty(232,np.int8)
    for i,row in enumerate(rows):
        views=row['raw']
        if len(views)!=5: raise RuntimeError(f'subject {subject[i]} does not have five views')
        points=[np.asarray(v['landmarks'],np.float32).reshape(468,3) for v in views]
        if not all(np.isfinite(p).all() for p in points): raise RuntimeError(f'subject {subject[i]} has non-finite input')
        view_logs=[]; residuals=[]
        for j,ref in enumerate(points):
            n=float(np.linalg.norm(ref[129,:2]-ref[358,:2])); d=float(np.linalg.norm(ref[133,:2]-ref[362,:2]))
            if min(n,d)<=1e-8: raise RuntimeError(f'subject {subject[i]} has degenerate 2D ratio landmarks')
            view_logs.append(float(np.log(n/d)))
            others=[align(other,ref) for k,other in enumerate(points) if k!=j]
            consensus=np.median(np.stack(others),axis=0)
            eye=float(np.linalg.norm(ref[33,:2]-ref[263,:2]))
            if eye<=1e-8: raise RuntimeError(f'subject {subject[i]} has degenerate interocular scale')
            residuals.append(float(np.median(np.linalg.norm(ref[:,:2]-consensus[:,:2],axis=1))/eye))
        raw_ratio=mesh_ratio(raw_meshes[i])
        target_ratio=mesh_ratio(target[i])
        if min(raw_ratio,target_ratio)<=1e-10: raise RuntimeError(f'subject {subject[i]} has invalid ratio label')
        y[i]=int(np.log(raw_ratio/target_ratio)>0)
        x[i]=[np.log(raw_ratio),np.mean(view_logs),np.std(view_logs,ddof=1),
              np.median(residuals),np.std(residuals,ddof=1)]
        if (i+1)%40==0 or i==231:
            PROGRESS.write_text(json.dumps({'status':'IN_PROGRESS','subjectsProcessed':i+1,
                                            'subjectsExpected':232})+'\n')
            print(f'W149 image-only feature extraction {i+1}/232',flush=True)
    if not np.isfinite(x).all(): raise RuntimeError('non-finite frozen input features')
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    model=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,class_weight='balanced',solver='lbfgs',
                                                             max_iter=2000,random_state=SEED))
    prob=cross_val_predict(model,x,y,cv=cv,method='predict_proba',n_jobs=1)[:,1]
    estimates=boot_metrics(y,prob,SEED+1)
    observed=float(roc_auc_score(y,prob))
    perm_model=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,class_weight='balanced',solver='lbfgs',
                                                                  max_iter=2000,random_state=SEED))
    _,perm_scores,pvalue=permutation_test_score(perm_model,x,y,scoring='roc_auc',cv=cv,
                                                 n_permutations=999,random_state=SEED+2,n_jobs=1)
    out={'campaign':'agent2_face_studio_3d_accuracy','experiment':'agent2_w149_ratio_sign_predictability',
         'status':'diagnostic_complete','gpu':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-started,3),
         'subjects':232,'viewsPerSubject':5,'label':'guarded raw log(rawRatio / targetBaryRatio) > 0',
         'classCounts':{'rawOverestimate':int(y.sum()),'rawUnderestimate':int((1-y).sum())},
         'features':list(FEATURES),'model':'StandardScaler + LogisticRegression(C=1,class_weight=balanced,solver=lbfgs)',
         'evaluation':'five-fold shuffled stratified subject-disjoint OOF; fixed seed 20261490; threshold 0.5',
         'oofMetrics':estimates,'permutationAucNull':{'observedAuc':observed,'nullMean':float(np.mean(perm_scores)),
             'null95':[float(np.quantile(perm_scores,.025)),float(np.quantile(perm_scores,.975))],
             'permutationPValue':float(pvalue),'permutations':999},
         'rawTopologyGuard':{'retainedTriangleFlips':int(guard_flips.sum().item()),'minRatio':.10,'steps':12},
         'claimBoundary':'RDF-232 diagnostic classification only; target used only for development labels; no correction, locked/external, or production claim.'}
    RESULT.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    PROGRESS.write_text(json.dumps({'status':'COMPLETE','subjectsProcessed':232,'resultStatus':out['status']})+'\n')
    print(json.dumps(out,indent=2,allow_nan=False),flush=True)


if __name__=='__main__': main()
