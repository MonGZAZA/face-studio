"""Topology-gate and rescore the cached Wave 5 RDF-232 fuseShape replay."""
from __future__ import annotations

import json, sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path('/content/workspace'); OUT=ROOT/'artifacts/agent2_colab_explorer'
sys.path.insert(0,str(ROOT/'research'))
from cgf_net import local_jacobian_topology_guard  # existing read-only production research guard

def main():
    geom=np.load(ROOT/'research-data/cgf-geometric-cache.npz',allow_pickle=False)
    raw=json.loads((OUT/'agent2_wave5_rdf232_fuseshape_output.json').read_text())
    subj_index={int(s):i for i,s in enumerate(geom['tr_b_subject'])}
    rows=[]
    for r in raw:
        sid=int(r['subject']); ix=subj_index[sid]
        rows.append((sid,ix,np.asarray(r['uniformMesh'],np.float32).reshape(468,3),np.asarray(r['detMesh'],np.float32).reshape(468,3)))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base=torch.as_tensor(np.stack([geom['tr_b_m_full'][ix] for _,ix,_,_ in rows for _ in (0,1)]),device=device,dtype=torch.float32)
    proposal=torch.as_tensor(np.stack([mesh for _,_,u,d in rows for mesh in (u,d)]),device=device,dtype=torch.float32)
    faces=torch.as_tensor(geom['triangles'],device=device,dtype=torch.long)
    adj=torch.as_tensor(geom['adj_1ring'],device=device,dtype=torch.float32)
    safe,retention,flips=local_jacobian_topology_guard(base,proposal-base,faces,adj,min_ratio=.10,steps=12)
    if int(flips.sum().item())!=0: raise AssertionError(f'guard retained {int(flips.sum().item())} flips')
    safe=safe.cpu().numpy().reshape(len(rows),2,468,3); retention=retention.cpu().numpy().reshape(len(rows),2)
    target=geom['tr_b_target']; labels=geom['region_labels']; names=[x.decode() if isinstance(x,bytes) else str(x) for x in geom['region_names']]
    nose=labels==next(i for i,x in enumerate(names) if 'nose' in x.lower())
    subject_results=[]
    for i,(sid,ix,_,_) in enumerate(rows):
        u,d=safe[i]; tgt=target[ix]
        subject_results.append({'subject':sid,'uniformWholeMm':float(np.sqrt(np.mean((u-tgt)**2))*10),
          'detWholeMm':float(np.sqrt(np.mean((d-tgt)**2))*10),
          'uniformNoseMm':float(np.sqrt(np.mean((u[nose]-tgt[nose])**2))*10),
          'detNoseMm':float(np.sqrt(np.mean((d[nose]-tgt[nose])**2))*10),
          'uniformDisplacementRetention':float(retention[i,0]),'detDisplacementRetention':float(retention[i,1])})
    rng=np.random.default_rng(20261228); dw=np.asarray([r['detWholeMm']-r['uniformWholeMm'] for r in subject_results]); dn=np.asarray([r['detNoseMm']-r['uniformNoseMm'] for r in subject_results])
    idx=rng.integers(0,len(rows),(10000,len(rows)))
    result={'protocol':'same frozen 232-subject detections and exact fuseShape outputs as preceding Wave 5 run; both policies pass through existing local Jacobian guard against subject B0 baseline; guard uses no target labels; all 464 retained predictions assert zero triangle flips',
      'gpuName':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU fallback',
      'nSubjects':len(rows),'guardedFlipTotal':int(flips.sum().item()),
      'meanDisplacementRetention':{'uniform':float(retention[:,0].mean()),'determinant':float(retention[:,1].mean())},
      'detMinusUniformWholeMm':{'mean':float(dw.mean()),'ci95':[float(x) for x in np.quantile(dw[idx].mean(axis=1),[.025,.975])]},
      'detMinusUniformNoseMm':{'mean':float(dn.mean()),'ci95':[float(x) for x in np.quantile(dn[idx].mean(axis=1),[.025,.975])]},
      'subjects':subject_results}
    (OUT/'agent2_wave5_rdf232_topology_guard_result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__': main()
