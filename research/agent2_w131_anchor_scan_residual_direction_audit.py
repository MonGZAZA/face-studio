"""W131 read-only audit of raw/local anchor corrections against exact scan residuals."""
from __future__ import annotations
import json,time
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/content/workspace'); OUT=ROOT/'artifacts/agent2_colab_explorer'
FUSED=OUT/'agent2_w124_soft_ratio_anchor_fuse_output.json'; RESULT=OUT/'agent2_w131_anchor_scan_residual_direction_audit_result.json'; PROGRESS=OUT/'agent2_w131_anchor_scan_residual_direction_audit_progress.json'
ANCHORS=(129,358,133,362); N=232; SEED=20261331
def bootstrap(x,seed):
 x=np.asarray(x,dtype=np.float64); rng=np.random.default_rng(seed); means=x[rng.integers(0,len(x),size=(10000,len(x)))].mean(axis=1); q=np.quantile(means,(.025,.975)); return {'mean':float(x.mean()),'ci95':[float(q[0]),float(q[1])],'subjects':len(x),'bootstrapResamples':10000}
def main():
 started=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0): raise RuntimeError('W131 requires Colab Pro NVIDIA L4')
 if not FUSED.is_file(): raise FileNotFoundError('W131 W124 fusion cache missing')
 rows=json.loads(FUSED.read_text()); ids=np.asarray([int(r['subject']) for r in rows])
 if len(rows)!=N or len(set(ids.tolist()))!=N: raise RuntimeError('W131 RDF subject count/uniqueness mismatch')
 geo=np.load('/content/nvme_cache/cgf-geometric-cache.npz',allow_pickle=False); scan=np.load('/content/nvme_cache/rdf_5023_scan_cache.npz',allow_pickle=False)
 if geo['tr_b_subject'].astype(int).tolist()!=ids.tolist(): raise RuntimeError('W131 geometry subject order mismatch')
 from cgf_net import closest_point_on_scan_gpu
 dev=torch.device('cuda'); faces=torch.as_tensor(scan['faces'].astype(np.int64),device=dev,dtype=torch.long); smap={int(s):i for i,s in enumerate(scan['tr_sids'])}
 arrays={a:{k:np.zeros(N,dtype=np.float64) for k in ('cosine','distanceChangeMm','localDistanceMm','rawDistanceMm')} for a in ANCHORS}
 for i,(sid,row) in enumerate(zip(ids,rows)):
  raw=np.asarray(row['rawMesh'],dtype=np.float32).reshape(468,3); local=np.asarray(row['localMesh'],dtype=np.float32).reshape(468,3); ix=np.asarray([[a for a in ANCHORS],[a for a in ANCHORS]],dtype=np.int64).reshape(-1)
  pts=np.concatenate([local[list(ANCHORS)],raw[list(ANCHORS)]],axis=0); sv=torch.as_tensor(scan['tr_verts'][smap[int(sid)]].astype(np.float32),device=dev); q,_,dist=closest_point_on_scan_gpu(torch.as_tensor(pts,device=dev),sv,faces,chunk=768); q=q.cpu().numpy(); dist=dist.cpu().numpy()
  for j,a in enumerate(ANCHORS):
   delta=raw[a]-local[a]; toward=q[j]-local[a]; denom=float(np.linalg.norm(delta)*np.linalg.norm(toward)); arrays[a]['cosine'][i]=float(np.dot(delta,toward)/denom) if denom>1e-12 else 0.0; arrays[a]['distanceChangeMm'][i]=float((dist[j+4]-dist[j])*10); arrays[a]['localDistanceMm'][i]=float(dist[j]*10); arrays[a]['rawDistanceMm'][i]=float(dist[j+4]*10)
  if (i+1)%40==0 or i==N-1: PROGRESS.write_text(json.dumps({'status':'IN_PROGRESS','subjectsProcessed':i+1})+'\n'); print(f'W131 {i+1}/{N}',flush=True)
 if any(not np.isfinite(v).all() for d in arrays.values() for v in d.values()): raise RuntimeError('W131 non-finite anchor diagnostic')
 result={}
 for ai,a in enumerate(ANCHORS):
  d=arrays[a]; result[str(a)]={'alignmentCosine':bootstrap(d['cosine'],SEED+ai*10),'rawMinusLocalScanDistanceMm':bootstrap(d['distanceChangeMm'],SEED+ai*10+1),'localScanDistanceMm':bootstrap(d['localDistanceMm'],SEED+ai*10+2),'rawScanDistanceMm':bootstrap(d['rawDistanceMm'],SEED+ai*10+3),'fractionCosinePositive':float(np.mean(d['cosine']>0)),'fractionRawCloserToScan':float(np.mean(d['distanceChangeMm']<0))}
 pooled_cos=np.concatenate([arrays[a]['cosine'][:,None] for a in ANCHORS],axis=1).mean(axis=1); pooled_delta=np.concatenate([arrays[a]['distanceChangeMm'][:,None] for a in ANCHORS],axis=1).mean(axis=1)
 out={'campaign':'agent2_face_studio_3d_accuracy','experiment':'agent2_w131_anchor_scan_residual_direction_audit','status':'diagnostic_complete','gpu':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-started,3),'subjects':N,'anchors':list(ANCHORS),'definition':'cosine between raw-minus-local anchor displacement and local-to-exact-nearest-scan vector; paired distance change is raw nearest-scan distance minus local nearest-scan distance, in mm; negative favors raw.','perAnchor':result,'pooledSubjectMeanAlignmentCosine':bootstrap(pooled_cos,SEED+100),'pooledSubjectMeanDistanceChangeMm':bootstrap(pooled_delta,SEED+101),'pooledFractionCosinePositive':float(np.mean(np.concatenate([arrays[a]['cosine'] for a in ANCHORS])>0)),'pooledFractionRawCloserToScan':float(np.mean(np.concatenate([arrays[a]['distanceChangeMm'] for a in ANCHORS])<0)),'perSubject':[{'subject':int(ids[i]),**{str(a):{k:float(v[i]) for k,v in arrays[a].items()} for a in ANCHORS}} for i in range(N)],'claimBoundary':'RDF-232 development-only diagnostic; no model edit, selection, locked/external cohort, or production claim.'}
 RESULT.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n'); PROGRESS.write_text(json.dumps({'status':'COMPLETE','subjectsProcessed':N,'finite':True})+'\n'); print(json.dumps({k:v for k,v in out.items() if k!='perSubject'},indent=2,allow_nan=False),flush=True)
if __name__=='__main__': main()
