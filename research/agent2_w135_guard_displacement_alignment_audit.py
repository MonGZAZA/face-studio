"""W135 read-only audit of topology-guard movement relative to exact scan residuals."""
from __future__ import annotations
import json,time
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/content/workspace'); OUT=ROOT/'artifacts/agent2_colab_explorer'; FUSED=OUT/'agent2_w124_soft_ratio_anchor_fuse_output.json'
RESULT=OUT/'agent2_w135_guard_displacement_alignment_audit_result.json'; PROGRESS=OUT/'agent2_w135_guard_displacement_alignment_audit_progress.json'
N=232; ANCHORS=(129,358,133,362); NULL_SEEDS=tuple(range(20261340,20261350)); ARMS=('local','fullAnchor')+tuple(f'null{i:02d}' for i in range(10)); SEED=20261335
def boot(x,seed):
 x=np.asarray(x,dtype=np.float64); rng=np.random.default_rng(seed); a=x[rng.integers(0,len(x),size=(10000,len(x)))].mean(axis=1); q=np.quantile(a,(.025,.975)); return {'mean':float(x.mean()),'ci95':[float(q[0]),float(q[1])],'subjects':len(x),'bootstrapResamples':10000}
def main():
 started=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0): raise RuntimeError('W135 requires Colab Pro NVIDIA L4')
 if not FUSED.is_file(): raise FileNotFoundError('W135 W124 fusion cache missing')
 rows=json.loads(FUSED.read_text()); ids=np.asarray([int(r['subject']) for r in rows]); geo=np.load('/content/nvme_cache/cgf-geometric-cache.npz',allow_pickle=False); scan=np.load('/content/nvme_cache/rdf_5023_scan_cache.npz',allow_pickle=False)
 if len(rows)!=N or geo['tr_b_subject'].astype(int).tolist()!=ids.tolist(): raise RuntimeError('W135 subject inventory mismatch')
 tris=geo['triangles'].astype(np.int64); ring=set()
 for tri in tris:
  t=set(int(v) for v in tri)
  if t.intersection(list(ANCHORS)): ring.update(t)
 cats={'anchors':np.zeros(468,dtype=bool),'oneRing':np.zeros(468,dtype=bool),'remaining':np.zeros(468,dtype=bool)}; cats['anchors'][list(ANCHORS)]=True; cats['oneRing'][list(ring-set(ANCHORS))]=True; cats['remaining']=~(cats['anchors']|cats['oneRing'])
 from cgf_net import closest_point_on_scan_gpu,local_jacobian_topology_guard
 dev=torch.device('cuda'); faces=torch.as_tensor(tris,device=dev,dtype=torch.long); adj=torch.as_tensor(geo['adj_1ring'].astype(np.float32),device=dev); sf=torch.as_tensor(scan['faces'].astype(np.int64),device=dev,dtype=torch.long); smap={int(s):i for i,s in enumerate(scan['tr_sids'])}
 vals={arm:{cat:{k:np.zeros(N,dtype=np.float64) for k in ('cosineMean','towardProjectionMm','guardShiftMm')} for cat in cats} for arm in ARMS}; nearzero={arm:{cat:0 for cat in cats} for arm in ARMS}; flips=0
 for i,(sid,row) in enumerate(zip(ids,rows)):
  raw=np.asarray(row['rawMesh'],dtype=np.float32).reshape(468,3); local=np.asarray(row['localMesh'],dtype=np.float32).reshape(468,3); full=local.copy(); full[list(ANCHORS)]=raw[list(ANCHORS)]; pre=[local,full]
  mag=np.linalg.norm(raw[list(ANCHORS)]-local[list(ANCHORS)],axis=1)
  for seed in NULL_SEEDS:
   rng=np.random.default_rng(seed+int(sid)*1009); vec=rng.normal(size=(4,3)); vec/=np.maximum(np.linalg.norm(vec,axis=1,keepdims=True),1e-12); null=local.copy(); null[list(ANCHORS)]=local[list(ANCHORS)]+vec*mag[:,None]; pre.append(null)
  pre=np.asarray(pre,dtype=np.float32); base=geo['tr_b_m_full'][i].astype(np.float32); baset=np.repeat(base[None],len(ARMS),axis=0); post_t,_,flip=local_jacobian_topology_guard(torch.as_tensor(baset,device=dev),torch.as_tensor(pre-baset,device=dev),faces,adj,min_ratio=.10,steps=12); nf=int(flip.sum().item()); flips+=nf
  if nf: raise RuntimeError(f'W135 guarded arms retained {nf} flips')
  post=post_t.cpu().numpy(); sv=torch.as_tensor(scan['tr_verts'][smap[int(sid)]].astype(np.float32),device=dev)
  for ai,arm in enumerate(ARMS):
   q,_,_=closest_point_on_scan_gpu(torch.as_tensor(pre[ai],device=dev),sv,sf,chunk=768); resid=q.cpu().numpy()-pre[ai]; shift=(post[ai]-pre[ai])*10; rn=np.linalg.norm(resid,axis=1); unit=resid/np.maximum(rn[:,None],1e-12); cos=np.einsum('ij,ij->i',shift,unit)/np.maximum(np.linalg.norm(shift,axis=1),1e-12); cos=np.clip(cos,-1,1); proj=np.einsum('ij,ij->i',shift,unit)
   for cat,mask in cats.items():
    vals[arm][cat]['cosineMean'][i]=float(cos[mask].mean()); vals[arm][cat]['towardProjectionMm'][i]=float(proj[mask].mean()); vals[arm][cat]['guardShiftMm'][i]=float(np.linalg.norm(shift[mask],axis=1).mean()); nearzero[arm][cat]+=int(np.sum(rn[mask]<1e-8))
  if (i+1)%24==0 or i==N-1: PROGRESS.write_text(json.dumps({'status':'IN_PROGRESS','subjectsProcessed':i+1})+'\n'); print(f'W135 {i+1}/{N}',flush=True)
 summary={}
 for ai,arm in enumerate(ARMS):
  summary[arm]={}
  for ci,(cat,metrics) in enumerate(vals[arm].items()): summary[arm][cat]={'subjectMean':{k:boot(v,SEED+ai*100+ci*10+ki) for ki,(k,v) in enumerate(metrics.items())},'nearZeroResidualVertices':nearzero[arm][cat]}
 comparisons={}
 for ci,cat in enumerate(cats):
  mean_cos=np.mean(np.stack([vals[f'null{j:02d}'][cat]['cosineMean'] for j in range(10)]),axis=0); mean_proj=np.mean(np.stack([vals[f'null{j:02d}'][cat]['towardProjectionMm'] for j in range(10)]),axis=0)
  comparisons[cat]={'fullAnchorMinusMeanNullCosine':boot(vals['fullAnchor'][cat]['cosineMean']-mean_cos,SEED+500+ci),'fullAnchorMinusMeanNullProjectionMm':boot(vals['fullAnchor'][cat]['towardProjectionMm']-mean_proj,SEED+510+ci)}
 out={'campaign':'agent2_face_studio_3d_accuracy','experiment':'agent2_w135_guard_displacement_alignment_audit','status':'diagnostic_complete','gpu':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-started,3),'subjects':N,'arms':list(ARMS),'nullSeeds':list(NULL_SEEDS),'categories':{k:int(v.sum()) for k,v in cats.items()},'perArmCategory':summary,'fullAnchorMinusMeanNull':comparisons,'guardedTriangleFlips':flips,'definition':'guard shift is postguard minus preguard in mm; towardProjectionMm is its signed projection onto the preguard vector toward the exact nearest scan point; cosine is between these vectors, with zero for near-zero shift/residual.','claimBoundary':'RDF-232 diagnostic only; no candidate selection, locked/external cohort, or production claim.'}
 RESULT.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n'); PROGRESS.write_text(json.dumps({'status':'COMPLETE','subjectsProcessed':N,'guardedTriangleFlips':flips})+'\n'); print(json.dumps({k:v for k,v in out.items() if k!='perArmCategory'},indent=2,allow_nan=False),flush=True)
if __name__=='__main__': main()
