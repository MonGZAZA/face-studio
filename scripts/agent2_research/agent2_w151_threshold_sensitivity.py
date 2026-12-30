"""W151: frozen OOF classifier routing between raw and W143 fusion arms."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,roc_auc_score
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path('/content/workspace'); OUT=ROOT/'artifacts/agent2_colab_explorer'
FUSED=OUT/'agent2_w124_soft_ratio_anchor_fuse_output.json'
W146=OUT/'agent2_w146_multi_null_weight_sensitivity_fused.json'
RESULT=OUT/'agent2_w151_threshold_sensitivity_result.json'
PROGRESS=OUT/'agent2_w151_threshold_sensitivity_progress.json'
SEED=20261490; BOOT_SEED=20261500
ANCHORS=np.asarray([33,133,362,263,168,6,70,300],np.int64)
KEYS=('wholeMm','noseMm','scanRmsMm','refRatioApePct','baryRefApePct','tgtRatio')
THRESHOLDS=(.50,.65,.80)
ROUTE_METHODS=tuple(f'routed{int(t*100):02d}' for t in THRESHOLDS)
METHODS=('raw','distinctWeighted',*ROUTE_METHODS)


def align(points,reference):
    source=points[ANCHORS,:2].astype(np.float64); target=reference[ANCHORS,:2].astype(np.float64)
    sm,tm=source.mean(axis=0),target.mean(axis=0); xs,ys=source-sm,target-tm
    u,s,vt=np.linalg.svd(xs.T@ys); c=np.eye(2); c[-1,-1]=np.sign(np.linalg.det(u@vt))
    rot=u@c@vt; scale=float(np.sum(s*np.diag(c))/max(float(np.sum(xs*xs)),1e-12))
    return ((points[:,:2].astype(np.float64)-sm)@(scale*rot)+tm).astype(np.float32)


def ratio(mesh):
    return float(np.linalg.norm(mesh[129]-mesh[358])/max(float(np.linalg.norm(mesh[133]-mesh[362])),1e-9))


def boot(candidate,baseline,seed):
    d=np.asarray(candidate,np.float64)-np.asarray(baseline,np.float64); rng=np.random.default_rng(seed)
    ix=rng.integers(0,len(d),size=(10_000,len(d))); ci=np.quantile(d[ix].mean(axis=1),(.025,.975))
    return {'meanCandidateMinusBaseline':float(d.mean()),'ci95':[float(ci[0]),float(ci[1])],
            'subjects':int(len(d)),'bootstrapResamples':10_000}


def main():
    started=time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W151 requires Colab Pro NVIDIA L4')
    rows=json.loads(FUSED.read_text()); fused=json.loads(W146.read_text())
    subjects=np.asarray([int(r['subject']) for r in rows],np.int64)
    if len(rows)!=232 or len(fused)!=232 or subjects.tolist()!=[int(r['subject']) for r in fused]:
        raise RuntimeError('W151 requires matching 232-row W124 and W146 artifacts')
    geo=np.load(Path('/content/nvme_cache/cgf-geometric-cache.npz'),allow_pickle=False)
    scan=np.load(Path('/content/nvme_cache/rdf_5023_scan_cache.npz'),allow_pickle=False)
    if geo['tr_b_subject'].astype(int).tolist()!=subjects.tolist(): raise RuntimeError('geometry subject order mismatch')
    target=geo['tr_b_target'].astype(np.float32); base_mesh=geo['tr_b_m_full'].astype(np.float32)
    raw=np.asarray([np.asarray(r['rawMesh'],np.float32).reshape(468,3) for r in rows])
    weighted=np.asarray([np.asarray(r['distinctWeightedMesh'],np.float32).reshape(468,3) for r in fused])
    if not np.isfinite(raw).all() or not np.isfinite(weighted).all(): raise RuntimeError('non-finite frozen arm')
    device=torch.device('cuda'); import sys; sys.path.insert(0,str(ROOT/'research'))
    from cgf_net import closest_point_on_scan_gpu,local_jacobian_topology_guard
    faces=torch.as_tensor(geo['triangles'].astype(np.int64),device=device,dtype=torch.long)
    adj=torch.as_tensor(geo['adj_1ring'].astype(np.float32),device=device)
    raw_base=base_mesh
    safe_raw_t,_,raw_flips=local_jacobian_topology_guard(torch.as_tensor(raw_base,device=device),
        torch.as_tensor(raw-raw_base,device=device),faces,adj,min_ratio=.10,steps=12)
    if int(raw_flips.sum().item())!=0: raise RuntimeError('raw guarded label mesh retained triangle flips')
    safe_raw=safe_raw_t.cpu().numpy().reshape(232,468,3)

    # W149 exact input-only features; target enters only the label.
    x=np.empty((232,5),np.float64); y=np.empty(232,np.int8)
    for i,row in enumerate(rows):
        views=row['raw']; points=[np.asarray(v['landmarks'],np.float32).reshape(468,3) for v in views]
        if len(points)!=5 or not all(np.isfinite(p).all() for p in points): raise RuntimeError('invalid five-view input')
        view_logs=[]; residuals=[]
        for j,refp in enumerate(points):
            n=float(np.linalg.norm(refp[129,:2]-refp[358,:2])); d=float(np.linalg.norm(refp[133,:2]-refp[362,:2]))
            if min(n,d)<=1e-8: raise RuntimeError('degenerate per-view ratio landmarks')
            view_logs.append(float(np.log(n/d)))
            others=[align(other,refp) for k,other in enumerate(points) if k!=j]
            cons=np.median(np.stack(others),axis=0); eye=float(np.linalg.norm(refp[33,:2]-refp[263,:2]))
            if eye<=1e-8: raise RuntimeError('invalid interocular distance')
            residuals.append(float(np.median(np.linalg.norm(refp[:,:2]-cons[:,:2],axis=1))/eye))
        x[i]=[np.log(max(ratio(safe_raw[i]),1e-12)),np.mean(view_logs),np.std(view_logs,ddof=1),
              np.median(residuals),np.std(residuals,ddof=1)]

    ref=geo['tr_b_ref_ratio'].astype(np.float64)
    for i in range(232):
        tr=ratio(target[i]); rr=ratio(safe_raw[i])
        if min(tr,rr)<=1e-10: raise RuntimeError('invalid guarded raw/target ratio')
        y[i]=int(np.log(rr/tr)>0)

    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    model=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,class_weight='balanced',solver='lbfgs',
                                                             max_iter=2000,random_state=SEED))
    prob=cross_val_predict(model,x,y,cv=cv,method='predict_proba',n_jobs=1)[:,1]
    route_masks={name:prob>=threshold for name,threshold in zip(ROUTE_METHODS,THRESHOLDS)}
    routed=[np.where(route_masks[name][:,None,None],weighted,raw) for name in ROUTE_METHODS]
    pred=np.stack([raw,weighted,*routed],axis=1)
    base=np.repeat(base_mesh[:,None],len(METHODS),axis=1).reshape(-1,468,3)
    safe_t,ret_t,flip_t=local_jacobian_topology_guard(torch.as_tensor(base,device=device),
        torch.as_tensor(pred.reshape(-1,468,3)-base,device=device),faces,adj,min_ratio=.10,steps=12)
    flips=int(flip_t.sum().item()); safe=safe_t.cpu().numpy().reshape(232,len(METHODS),468,3)
    labels=geo['region_labels']; names=[a.decode() if isinstance(a,bytes) else str(a) for a in geo['region_names']]
    nose=labels==next(i for i,n in enumerate(names) if 'nose' in n.lower())
    bary=np.asarray([ratio(m) for m in target],np.float64)
    scan_faces=torch.as_tensor(scan['faces'].astype(np.int64),device=device,dtype=torch.long)
    scan_map={int(s):i for i,s in enumerate(scan['tr_sids'])}
    metrics={m:{k:np.zeros(232,np.float64) for k in KEYS} for m in METHODS}
    for i,sid in enumerate(subjects):
        scan_v=torch.as_tensor(scan['tr_verts'][scan_map[int(sid)]].astype(np.float32),device=device)
        for j,m in enumerate(METHODS):
            mesh=safe[i,j]; value=ratio(mesh)
            metrics[m]['wholeMm'][i]=float(np.sqrt(np.mean((mesh-target[i])**2))*10)
            metrics[m]['noseMm'][i]=float(np.sqrt(np.mean((mesh[nose]-target[i,nose])**2))*10)
            _,_,dist=closest_point_on_scan_gpu(torch.as_tensor(mesh,device=device),scan_v,scan_faces,chunk=768)
            metrics[m]['scanRmsMm'][i]=float(torch.sqrt(torch.mean(dist*dist)).item()*10)
            metrics[m]['refRatioApePct'][i]=100*abs(value/ref[i]-1)
            metrics[m]['baryRefApePct'][i]=100*abs(value/bary[i]-1)
            metrics[m]['tgtRatio'][i]=value
        if (i+1)%40==0 or i==231:
            PROGRESS.write_text(json.dumps({'status':'IN_PROGRESS','subjectsProcessed':i+1,
                'subjectsExpected':232,'routeCounts':{name:int(mask.sum()) for name,mask in route_masks.items()},
                'retainedTriangleFlips':flips})+'\n')
            print(f'W151 routed exact scan scoring {i+1}/232',flush=True)
    comparisons={}
    pairs=[(route,'raw') for route in ROUTE_METHODS]+[(route,'distinctWeighted') for route in ROUTE_METHODS]+[('distinctWeighted','raw')]
    for ci,(a,b) in enumerate(pairs):
        comparisons[f'{a}Minus{b}']={k:boot(metrics[a][k],metrics[b][k],BOOT_SEED+ci*20+j) for j,k in enumerate(KEYS)}
    threshold_gates={}
    for route in ROUTE_METHODS:
        contrast=comparisons[f'{route}Minusraw']
        g={'scanGainOverRaw':contrast['scanRmsMm']['ci95'][1]<0,
           'wholeNoninferiorWithin0p05mm':contrast['wholeMm']['ci95'][1]<=.05,
           'noseNoninferiorWithin0p05mm':contrast['noseMm']['ci95'][1]<=.05,
           'refRatioNoRegression':contrast['refRatioApePct']['ci95'][1]<=0,
           'baryRefNoRegression':contrast['baryRefApePct']['ci95'][1]<=0,
           'allFiveViewsFiniteForEverySubject':bool(np.isfinite(x).all()),
           'zeroRetainedTriangleFlips':flips==0}
        g['allPass']=all(g.values()); threshold_gates[route]=g
    out={'campaign':'agent2_face_studio_3d_accuracy','experiment':'agent2_w151_threshold_sensitivity',
         'status':'sensitivity_complete',
         'gpu':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-started,3),
         'subjects':232,'viewsPerSubject':5,'oofClassifier':{'auc':float(roc_auc_score(y,prob)),
            'balancedAccuracy':float(balanced_accuracy_score(y,(prob>=.5).astype(np.int8))),
            'thresholds':{name:{'threshold':t,'weightedRouteCount':int(route_masks[name].sum()),
                               'rawRouteCount':int((~route_masks[name]).sum())}
                          for name,t in zip(ROUTE_METHODS,THRESHOLDS)},'seed':SEED},
         'pairedComparisons':comparisons,'perThresholdGates':threshold_gates,
         'absoluteMetrics':{m:{k:float(v.mean()) for k,v in metrics[m].items()} for m in METHODS},
         'topology':{'meshesChecked':232*len(METHODS),'retainedTriangleFlips':flips},
         'claimBoundary':'RDF-232 internal subject-disjoint OOF threshold sensitivity only; thresholds are all reported, none selected; no locked/external or production claim.'}
    RESULT.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    PROGRESS.write_text(json.dumps({'status':'COMPLETE','subjectsProcessed':232,'resultStatus':out['status'],
        'routeCounts':{name:int(mask.sum()) for name,mask in route_masks.items()},
        'retainedTriangleFlips':flips})+'\n')
    print(json.dumps(out,indent=2,allow_nan=False),flush=True)


if __name__=='__main__': main()
