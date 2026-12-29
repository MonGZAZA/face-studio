"""W133 read-only decomposition of exact scan error before and after the topology guard."""
from __future__ import annotations
import json,time
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/content/workspace'); OUT=ROOT/'artifacts/agent2_colab_explorer'; FUSED=OUT/'agent2_w124_soft_ratio_anchor_fuse_output.json'
RESULT=OUT/'agent2_w133_prepost_guard_surface_error_audit_result.json'; PROGRESS=OUT/'agent2_w133_prepost_guard_surface_error_audit_progress.json'
N=232; SEED=20261333; ANCHORS=np.asarray([129,358,133,362],dtype=np.int64)
def boot(x,seed):
 x=np.asarray(x,dtype=np.float64); rng=np.random.default_rng(seed); means=x[rng.integers(0,len(x),size=(10000,len(x)))].mean(axis=1); q=np.quantile(means,(.025,.975)); return {'mean':float(x.mean()),'ci95':[float(q[0]),float(q[1])],'subjects':len(x),'bootstrapResamples':10000}
def main():
 started=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0): raise RuntimeError('W133 requires Colab Pro NVIDIA L4')
 if not FUSED.is_file(): raise FileNotFoundError('W133 W124 fusion cache missing')
 rows=json.loads(FUSED.read_text()); ids=np.asarray([int(r['subject']) for r in rows]); geo=np.load('/content/nvme_cache/cgf-geometric-cache.npz',allow_pickle=False); scan=np.load('/content/nvme_cache/rdf_5023_scan_cache.npz',allow_pickle=False)
 if len(rows)!=N or geo['tr_b_subject'].astype(int).tolist()!=ids.tolist(): raise RuntimeError('W133 RDF subject inventory mismatch')
 tris=geo['triangles'].astype(np.int64); ring=set()
 for tri in tris:
  t=set(int(v) for v in tri)
  if t.intersection(ANCHORS.tolist()): ring.update(t)
 cats={'anchors':np.zeros(468,dtype=bool),'oneRing':np.zeros(468,dtype=bool),'remaining':np.zeros(468,dtype=bool)}; cats['anchors'][ANCHORS]=True; cats['oneRing'][list(ring-set(ANCHORS.tolist()))]=True; cats['remaining']=~(cats['anchors']|cats['oneRing'])
 names=('localPre','fullPre','localGuarded','fullGuarded'); storage={m:{'scanRmsMm':np.zeros(N)} for m in names}
 for c in cats:
  for m in names: storage[m][c+'MseMm2']=np.zeros(N)
 guard_shift={m:np.zeros(N) for m in ('local','full')}; guard_changed={m:np.zeros(N,dtype=np.int64) for m in ('local','full')}; pre_flips={'local':0,'full':0}
 from cgf_net import closest_point_on_scan_gpu,local_jacobian_topology_guard
 dev=torch.device('cuda'); face=torch.as_tensor(tris,device=dev,dtype=torch.long); adj=torch.as_tensor(geo['adj_1ring'].astype(np.float32),device=dev); scan_faces=torch.as_tensor(scan['faces'].astype(np.int64),device=dev,dtype=torch.long); smap={int(s):i for i,s in enumerate(scan['tr_sids'])}
 for i,(sid,row) in enumerate(zip(ids,rows)):
  raw=np.asarray(row['rawMesh'],dtype=np.float32).reshape(468,3); local=np.asarray(row['localMesh'],dtype=np.float32).reshape(468,3); full=local.copy(); full[ANCHORS]=raw[ANCHORS]; pre=np.stack([local,full]); base=geo['tr_b_m_full'][i].astype(np.float32); baset=np.repeat(base[None],2,axis=0)
  # Count orientation reversals before guard relative to the fixed B0 triangle winding.
  btri=base[tris]; bn=np.cross(btri[:,1]-btri[:,0],btri[:,2]-btri[:,0])
  for name,mesh in zip(('local','full'),pre):
   tri=mesh[tris]; n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]); pre_flips[name]+=int(np.sum(np.einsum('ij,ij->i',bn,n)<=0))
  guarded,_,flip=local_jacobian_topology_guard(torch.as_tensor(baset,device=dev),torch.as_tensor(pre-baset,device=dev),face,adj,min_ratio=.10,steps=12)
  if int(flip.sum().item()): raise RuntimeError('W133 guarded pair retained triangle flips')
  post=guarded.cpu().numpy(); guard_shift['local'][i]=float(np.linalg.norm(post[0]-local,axis=1).mean()*10); guard_shift['full'][i]=float(np.linalg.norm(post[1]-full,axis=1).mean()*10); guard_changed['local'][i]=int(np.sum(np.linalg.norm(post[0]-local,axis=1)>1e-6)); guard_changed['full'][i]=int(np.sum(np.linalg.norm(post[1]-full,axis=1)>1e-6))
  sv=torch.as_tensor(scan['tr_verts'][smap[int(sid)]].astype(np.float32),device=dev)
  for m,mesh in zip(names,(*pre,*post)):
   _,_,d=closest_point_on_scan_gpu(torch.as_tensor(mesh,device=dev),sv,scan_faces,chunk=768); mm=d.cpu().numpy()*10; storage[m]['scanRmsMm'][i]=float(np.sqrt(np.mean(mm**2)))
   for c,mask in cats.items(): storage[m][c+'MseMm2'][i]=float(np.mean(mm[mask]**2))
  if (i+1)%40==0 or i==N-1: PROGRESS.write_text(json.dumps({'status':'IN_PROGRESS','subjectsProcessed':i+1})+'\n'); print(f'W133 {i+1}/{N}',flush=True)
 comparisons={}; keys=('scanRmsMm',)+tuple(c+'MseMm2' for c in cats)
 for j,(a,b) in enumerate((('fullPre','localPre'),('fullGuarded','localGuarded'),('fullGuarded','fullPre'),('localGuarded','localPre'))): comparisons[f'{a}Minus{b}']={k:boot(storage[a][k]-storage[b][k],SEED+j*20+ki) for ki,k in enumerate(keys)}
 out={'campaign':'agent2_face_studio_3d_accuracy','experiment':'agent2_w133_prepost_guard_surface_error_audit','status':'diagnostic_complete','gpu':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-started,3),'subjects':N,'meshesEvaluated':N*4,'guardedTriangleFlips':0,'preGuardOrientationReversals':pre_flips,'metrics':{m:{k:boot(v,SEED+mi*30+ki) for ki,(k,v) in enumerate(d.items())} for mi,(m,d) in enumerate(storage.items())},'pairedComparisons':comparisons,'guardShiftMm':{m:{'mean':float(v.mean()),'ci95':[float(np.quantile(v,.025)),float(np.quantile(v,.975))]} for m,v in guard_shift.items()},'guardChangedVertices':{m:{'mean':float(v.mean()),'min':int(v.min()),'max':int(v.max())} for m,v in guard_changed.items()},'categoryVertexCounts':{k:int(v.sum()) for k,v in cats.items()},'claimBoundary':'RDF-232 diagnostic decomposition only; no candidate promotion, locked/external cohort, or production claim.'}
 RESULT.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n'); PROGRESS.write_text(json.dumps({'status':'COMPLETE','subjectsProcessed':N,'guardedTriangleFlips':0})+'\n'); print(json.dumps(out,indent=2,allow_nan=False),flush=True)
if __name__=='__main__': main()
