"""W148: signed raw-ratio error direction diagnostic for fixed W143 meshes."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT=Path('/content/workspace')
OUT=ROOT/'artifacts/agent2_colab_explorer'
FUSED=OUT/'agent2_w124_soft_ratio_anchor_fuse_output.json'
W146=OUT/'agent2_w146_multi_null_weight_sensitivity_fused.json'
RESULT=OUT/'agent2_w148_signed_ratio_direction_result.json'
PROGRESS=OUT/'agent2_w148_signed_ratio_direction_progress.json'
SEED=20261480
KEYS=('signedLogRatioResidual','baryRefApePct','scanRmsMm','wholeMm','noseMm')


def ratio(mesh):
    return float(np.linalg.norm(mesh[129]-mesh[358])/max(float(np.linalg.norm(mesh[133]-mesh[362])),1e-9))


def boot_delta(delta,seed,n=10_000):
    delta=np.asarray(delta,np.float64); rng=np.random.default_rng(seed)
    ix=rng.integers(0,len(delta),size=(n,len(delta)))
    ci=np.quantile(delta[ix].mean(axis=1),(.025,.975))
    return {'meanCandidateMinusBaseline':float(delta.mean()),'ci95':[float(ci[0]),float(ci[1])],
            'subjects':int(len(delta)),'bootstrapResamples':n}


def main():
    started=time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W148 requires the Colab Pro NVIDIA L4 worker')
    rows=json.loads(FUSED.read_text()); fused=json.loads(W146.read_text())
    if len(rows)!=232 or len(fused)!=232 or [int(x['subject']) for x in rows]!=[int(x['subject']) for x in fused]:
        raise RuntimeError('W148 requires the matching 232-row W124/W146 RDF-232 artifacts')
    geo=np.load(Path('/content/nvme_cache/cgf-geometric-cache.npz'),allow_pickle=False)
    scan=np.load(Path('/content/nvme_cache/rdf_5023_scan_cache.npz'),allow_pickle=False)
    subjects=np.asarray([int(x['subject']) for x in rows],np.int64)
    if geo['tr_b_subject'].astype(int).tolist()!=subjects.tolist(): raise RuntimeError('geometry cache subject mismatch')
    target=geo['tr_b_target'].astype(np.float32); base_mesh=geo['tr_b_m_full'].astype(np.float32)
    pred=np.empty((232,2,468,3),np.float32)
    for i,(r,f) in enumerate(zip(rows,fused)):
        pred[i,0]=np.asarray(r['rawMesh'],np.float32).reshape(468,3)
        pred[i,1]=np.asarray(f['distinctWeightedMesh'],np.float32).reshape(468,3)
        if len(r['raw'])!=5 or any(not np.isfinite(np.asarray(v['landmarks'],np.float32)).all() for v in r['raw']):
            raise RuntimeError(f'subject {subjects[i]} has invalid five-view input')
    if not np.isfinite(pred).all(): raise RuntimeError('non-finite frozen candidate mesh')
    device=torch.device('cuda'); import sys; sys.path.insert(0,str(ROOT/'research'))
    from cgf_net import closest_point_on_scan_gpu,local_jacobian_topology_guard
    faces=torch.as_tensor(geo['triangles'].astype(np.int64),device=device,dtype=torch.long)
    adj=torch.as_tensor(geo['adj_1ring'].astype(np.float32),device=device)
    base=np.repeat(base_mesh[:,None],2,axis=1).reshape(-1,468,3)
    safe_t,ret_t,flip_t=local_jacobian_topology_guard(torch.as_tensor(base,device=device),
        torch.as_tensor(pred.reshape(-1,468,3)-base,device=device),faces,adj,min_ratio=.10,steps=12)
    safe=safe_t.cpu().numpy().reshape(232,2,468,3); flips=int(flip_t.sum().item())
    labels,names=geo['region_labels'],[x.decode() if isinstance(x,bytes) else str(x) for x in geo['region_names']]
    nose=labels==next(i for i,n in enumerate(names) if 'nose' in n.lower())
    ref=geo['tr_b_ref_ratio'].astype(np.float64)
    scan_faces=torch.as_tensor(scan['faces'].astype(np.int64),device=device,dtype=torch.long)
    scan_map={int(s):i for i,s in enumerate(scan['tr_sids'])}
    raw_signed=np.zeros(232,np.float64)
    metrics={m:{k:np.zeros(232,np.float64) for k in KEYS} for m in ('raw','distinctWeighted')}
    target_ratio=np.zeros(232,np.float64)
    for i,sid in enumerate(subjects):
        tgt=target[i]; target_ratio[i]=ratio(tgt)
        scan_v=torch.as_tensor(scan['tr_verts'][scan_map[int(sid)]].astype(np.float32),device=device)
        for j,m in enumerate(('raw','distinctWeighted')):
            mesh=safe[i,j]; value=ratio(mesh)
            signed=float(np.log(max(value,1e-12)/max(target_ratio[i],1e-12)))
            metrics[m]['signedLogRatioResidual'][i]=signed
            metrics[m]['baryRefApePct'][i]=100*abs(value/target_ratio[i]-1)
            metrics[m]['wholeMm'][i]=float(np.sqrt(np.mean((mesh-tgt)**2))*10)
            metrics[m]['noseMm'][i]=float(np.sqrt(np.mean((mesh[nose]-tgt[nose])**2))*10)
            _,_,dist=closest_point_on_scan_gpu(torch.as_tensor(mesh,device=device),scan_v,scan_faces,chunk=768)
            metrics[m]['scanRmsMm'][i]=float(torch.sqrt(torch.mean(dist*dist)).item()*10)
        raw_signed[i]=metrics['raw']['signedLogRatioResidual'][i]
        if (i+1)%40==0 or i==231:
            PROGRESS.write_text(json.dumps({'status':'IN_PROGRESS','subjectsProcessed':i+1,
                                            'subjectsExpected':232,'retainedTriangleFlips':flips})+'\n')
            print(f'W148 signed-ratio group scoring {i+1}/232',flush=True)
    over=np.flatnonzero(raw_signed>0); under=np.flatnonzero(raw_signed<0); zero=np.flatnonzero(raw_signed==0)
    if min(len(over),len(under))<10: raise RuntimeError('signed-ratio groups unexpectedly sparse')
    deltas={k:metrics['distinctWeighted'][k]-metrics['raw'][k] for k in KEYS}
    group_stats={}
    for name,ix in [('rawOverestimate',over),('rawUnderestimate',under)]:
        group_stats[name]={'subjects':int(len(ix)), 'contrasts':{k:boot_delta(deltas[k][ix],SEED+j+(0 if name=='rawOverestimate' else 50))
                                                                  for j,k in enumerate(KEYS)}}
    rng=np.random.default_rng(SEED+500)
    interaction=np.empty(10_000,np.float64)
    for b in range(10_000):
        a=rng.choice(over,size=len(over),replace=True); u=rng.choice(under,size=len(under),replace=True)
        interaction[b]=float(deltas['baryRefApePct'][a].mean()-deltas['baryRefApePct'][u].mean())
    interaction_ci=np.quantile(interaction,(.025,.975))
    aggregate={k:boot_delta(deltas[k],SEED+700+j) for j,k in enumerate(KEYS)}
    out={'campaign':'agent2_face_studio_3d_accuracy','experiment':'agent2_w148_signed_ratio_direction',
         'status':'diagnostic_complete','gpu':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-started,3),
         'subjects':232,'viewsPerSubject':5,'groupDefinition':'sign of raw log(rawRatio / targetBaryRatio); no threshold fitted',
         'groupCounts':{'rawOverestimate':int(len(over)),'rawUnderestimate':int(len(under)),'exactZero':int(len(zero))},
         'aggregateWeightedMinusRaw':aggregate,'byRawSignedResidualGroup':group_stats,
         'baryRefApeGroupInteraction':{'overestimateMinusUnderestimate':float(deltas['baryRefApePct'][over].mean()-deltas['baryRefApePct'][under].mean()),
                                      'bootstrapCi95':[float(interaction_ci[0]),float(interaction_ci[1])],
                                      'bootstrapResamples':10_000},
         'topology':{'meshesChecked':464,'retainedTriangleFlips':flips,
                     'meanDisplacementRetention':{m:float(ret_t.cpu().numpy().reshape(232,2)[:,j].mean())
                                                  for j,m in enumerate(('raw','distinctWeighted'))}},
         'claimBoundary':'RDF-232 direction diagnostic only; no subgroup model, candidate selection, RDF-11, external, or production claim.'}
    RESULT.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    PROGRESS.write_text(json.dumps({'status':'COMPLETE','subjectsProcessed':232,'resultStatus':out['status'],
                                    'retainedTriangleFlips':flips})+'\n')
    print(json.dumps(out,indent=2,allow_nan=False),flush=True)


if __name__=='__main__': main()
