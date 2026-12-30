"""W134 fixed magnitude-matched random-direction controls for W125 under the same topology guard."""
from __future__ import annotations
import json,time
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/content/workspace'); OUT=ROOT/'artifacts/agent2_colab_explorer'; FUSED=OUT/'agent2_w124_soft_ratio_anchor_fuse_output.json'
RESULT=OUT/'agent2_w134_magnitude_matched_anchor_null_result.json'; PROGRESS=OUT/'agent2_w134_magnitude_matched_anchor_null_progress.json'
N=232; ANCHORS=(129,358,133,362); NULL_SEEDS=tuple(range(20261340,20261350)); METHODS=('local','fullAnchor')+tuple(f'null{i:02d}' for i in range(10)); SEED=20261334
def boot(x,seed):
 x=np.asarray(x,dtype=np.float64); rng=np.random.default_rng(seed); z=x[rng.integers(0,len(x),size=(10000,len(x)))].mean(axis=1); q=np.quantile(z,(.025,.975)); return {'mean':float(x.mean()),'ci95':[float(q[0]),float(q[1])],'subjects':len(x),'bootstrapResamples':10000}
def main():
 started=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0): raise RuntimeError('W134 requires Colab Pro NVIDIA L4')
 if not FUSED.is_file(): raise FileNotFoundError('W134 W124 fusion cache missing')
 rows=json.loads(FUSED.read_text()); ids=np.asarray([int(r['subject']) for r in rows]); geo=np.load('/content/nvme_cache/cgf-geometric-cache.npz',allow_pickle=False); scan=np.load('/content/nvme_cache/rdf_5023_scan_cache.npz',allow_pickle=False)
 if len(rows)!=N or geo['tr_b_subject'].astype(int).tolist()!=ids.tolist(): raise RuntimeError('W134 RDF subject inventory mismatch')
 from cgf_net import closest_point_on_scan_gpu,local_jacobian_topology_guard
 dev=torch.device('cuda'); tris=geo['triangles'].astype(np.int64); faces=torch.as_tensor(tris,device=dev,dtype=torch.long); adj=torch.as_tensor(geo['adj_1ring'].astype(np.float32),device=dev); sf=torch.as_tensor(scan['faces'].astype(np.int64),device=dev,dtype=torch.long); smap={int(s):i for i,s in enumerate(scan['tr_sids'])}
 rms=np.zeros((N,len(METHODS)),dtype=np.float64); shifts=np.zeros((N,len(METHODS)),dtype=np.float64); flips=0
 for i,(sid,row) in enumerate(zip(ids,rows)):
  raw=np.asarray(row['rawMesh'],dtype=np.float32).reshape(468,3); local=np.asarray(row['localMesh'],dtype=np.float32).reshape(468,3); full=local.copy(); full[list(ANCHORS)]=raw[list(ANCHORS)]; meshes=[local,full]
  mag=np.linalg.norm(raw[list(ANCHORS)]-local[list(ANCHORS)],axis=1)
  for seed in NULL_SEEDS:
   rng=np.random.default_rng(seed+int(sid)*1009); vec=rng.normal(size=(4,3)); vec/=np.maximum(np.linalg.norm(vec,axis=1,keepdims=True),1e-12); null=local.copy(); null[list(ANCHORS)]=local[list(ANCHORS)]+vec*mag[:,None]; meshes.append(null)
  pred=np.asarray(meshes,dtype=np.float32); base=geo['tr_b_m_full'][i].astype(np.float32); baset=np.repeat(base[None],len(METHODS),axis=0); guarded,_,flip=local_jacobian_topology_guard(torch.as_tensor(baset,device=dev),torch.as_tensor(pred-baset,device=dev),faces,adj,min_ratio=.10,steps=12); nf=int(flip.sum().item()); flips+=nf
  if nf: raise RuntimeError(f'W134 retained {nf} flips')
  safe=guarded.cpu().numpy(); shifts[i]=np.linalg.norm(safe-pred,axis=2).mean(axis=1)*10; sv=torch.as_tensor(scan['tr_verts'][smap[int(sid)]].astype(np.float32),device=dev)
  for j,mesh in enumerate(safe):
   _,_,d=closest_point_on_scan_gpu(torch.as_tensor(mesh,device=dev),sv,sf,chunk=768); rms[i,j]=float(torch.sqrt(torch.mean(d*d)).item()*10)
  if (i+1)%32==0 or i==N-1: PROGRESS.write_text(json.dumps({'status':'IN_PROGRESS','subjectsProcessed':i+1})+'\n'); print(f'W134 {i+1}/{N}',flush=True)
 mean_null=rms[:,2:].mean(axis=1); cmp={'fullAnchorMinusLocal':boot(rms[:,1]-rms[:,0],SEED),'fullAnchorMinusMeanRandomNull':boot(rms[:,1]-mean_null,SEED+1)}
 per_seed={}
 for j,seed in enumerate(NULL_SEEDS): per_seed[str(seed)]={'meanScanRmsMm':float(rms[:,j+2].mean()),'nullMinusLocal':boot(rms[:,j+2]-rms[:,0],SEED+10+j),'fullAnchorMinusNull':boot(rms[:,1]-rms[:,j+2],SEED+30+j)}
 out={'campaign':'agent2_face_studio_3d_accuracy','experiment':'agent2_w134_magnitude_matched_anchor_null','status':'diagnostic_complete','gpu':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-started,3),'subjects':N,'nullSeeds':list(NULL_SEEDS),'nullConstruction':'At each of four anchors, draw a fixed seeded isotropic random unit vector and multiply by that subject-anchor raw-minus-local displacement norm; keep all other preguard vertices equal to local. Guard every arm identically.','meanScanRmsMm':{m:float(rms[:,j].mean()) for j,m in enumerate(METHODS)},'pairedComparisons':cmp,'perNullSeed':per_seed,'fractionSubjectsFullCloserThanMeanNull':float(np.mean(rms[:,1]<mean_null)),'meanGuardShiftMm':{m:float(shifts[:,j].mean()) for j,m in enumerate(METHODS)},'meshesGuarded':int(N*len(METHODS)),'retainedTriangleFlips':flips,'claimBoundary':'RDF-232 diagnostic null comparison only; no seed or arm selection, no locked/external validation, no production claim.'}
 RESULT.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n'); PROGRESS.write_text(json.dumps({'status':'COMPLETE','subjectsProcessed':N,'retainedTriangleFlips':flips})+'\n'); print(json.dumps(out,indent=2,allow_nan=False),flush=True)
if __name__=='__main__': main()
