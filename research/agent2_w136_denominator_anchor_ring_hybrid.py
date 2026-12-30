"""W136 fixed denominator-anchor plus half-strength one-ring correction hybrid."""
from __future__ import annotations
import json,time
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/content/workspace'); OUT=ROOT/'artifacts/agent2_colab_explorer'; FUSED=OUT/'agent2_w124_soft_ratio_anchor_fuse_output.json'; SUPPORT=OUT/'agent2_w78_ratio_anchor_holdout_result.json'
RESULT=OUT/'agent2_w136_denominator_anchor_ring_hybrid_result.json'; PROGRESS=OUT/'agent2_w136_denominator_anchor_ring_hybrid_progress.json'
ANCHORS=np.asarray([129,358,133,362],dtype=np.int64); DEN=np.asarray([133,362],dtype=np.int64); METHODS=('raw','local','hybrid','denominatorOnly','fullAnchor','shuffled'); N=232; SEED=20261336
def ratio(m): return np.linalg.norm(m[...,129,:]-m[...,358,:],axis=-1)/np.maximum(np.linalg.norm(m[...,133,:]-m[...,362,:],axis=-1),1e-9)
def boot(a,b,seed):
 d=np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64); rng=np.random.default_rng(seed); z=d[rng.integers(0,len(d),size=(10000,len(d)))].mean(axis=1); q=np.quantile(z,(.025,.975)); return {'meanCandidateMinusBaseline':float(d.mean()),'ci95':[float(q[0]),float(q[1])],'subjects':len(d),'bootstrapResamples':10000}
def main():
 started=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0): raise RuntimeError('W136 requires Colab Pro NVIDIA L4')
 if not FUSED.is_file() or not SUPPORT.is_file(): raise FileNotFoundError('W136 fused/support cache missing')
 rows=json.loads(FUSED.read_text()); srows=json.loads(SUPPORT.read_text())['perSubjectMetrics']; ids=np.asarray([int(r['subject']) for r in rows])
 if len(rows)!=N or len(srows)!=N or [int(x['subject']) for x in srows]!=ids.tolist(): raise RuntimeError('W136 RDF subject inventory mismatch')
 geo=np.load('/content/nvme_cache/cgf-geometric-cache.npz',allow_pickle=False); scan=np.load('/content/nvme_cache/rdf_5023_scan_cache.npz',allow_pickle=False)
 if geo['tr_b_subject'].astype(int).tolist()!=ids.tolist(): raise RuntimeError('W136 geometry subject order mismatch')
 neighbors={int(a):set() for a in ANCHORS}
 for tri in geo['triangles']:
  t=[int(v) for v in tri]
  for a in ANCHORS:
   if int(a) in t: neighbors[int(a)].update(v for v in t if v!=int(a))
 donors={}
 for a,ns in neighbors.items():
  for v in ns:
   if v not in set(ANCHORS.tolist()): donors.setdefault(v,[]).append(a)
 from cgf_net import closest_point_on_scan_gpu,local_jacobian_topology_guard
 dev=torch.device('cuda'); faces=torch.as_tensor(geo['triangles'].astype(np.int64),device=dev,dtype=torch.long); adj=torch.as_tensor(geo['adj_1ring'].astype(np.float32),device=dev); sf=torch.as_tensor(scan['faces'].astype(np.int64),device=dev,dtype=torch.long); smap={int(s):i for i,s in enumerate(scan['tr_sids'])}
 pred=[]
 for r in rows:
  raw=np.asarray(r['rawMesh'],dtype=np.float32).reshape(468,3); local=np.asarray(r['localMesh'],dtype=np.float32).reshape(468,3); den=local.copy(); den[DEN]=raw[DEN]; full=local.copy(); full[ANCHORS]=raw[ANCHORS]; hybrid=den.copy(); delta={int(a):raw[int(a)]-local[int(a)] for a in ANCHORS}
  for v,src in donors.items(): hybrid[v]=local[v]+.5*np.mean([delta[a] for a in src],axis=0)
  pred.append([raw,local,hybrid,den,full,np.asarray(r['shuffledMesh'],dtype=np.float32).reshape(468,3)])
 pred=np.asarray(pred,dtype=np.float32); base=geo['tr_b_m_full'].astype(np.float32); bt=np.repeat(base[:,None],len(METHODS),axis=1).reshape(-1,468,3); guarded,ret,flip=local_jacobian_topology_guard(torch.as_tensor(bt,device=dev),torch.as_tensor(pred.reshape(-1,468,3)-bt,device=dev),faces,adj,min_ratio=.10,steps=12); flips=int(flip.sum().item())
 if flips: raise RuntimeError(f'W136 topology guard retained {flips} flips')
 safe=guarded.cpu().numpy().reshape(N,len(METHODS),468,3); retention=ret.cpu().numpy().reshape(N,len(METHODS)); target=geo['tr_b_target'].astype(np.float32); labels=geo['region_labels']; names=[x.decode() if isinstance(x,bytes) else str(x) for x in geo['region_names']]; nose=labels==next(i for i,n in enumerate(names) if 'nose' in n.lower()); ref=geo['tr_b_ref_ratio'].astype(np.float64); bary=ratio(target).astype(np.float64)
 metrics={m:{k:np.zeros(N,dtype=np.float64) for k in ('wholeMm','noseMm','scanRmsMm','refRatioApePct','baryRefApePct','tgtRatio')} for m in METHODS}
 for i,sid in enumerate(ids):
  sv=torch.as_tensor(scan['tr_verts'][smap[int(sid)]].astype(np.float32),device=dev)
  for j,m in enumerate(METHODS):
   mesh=safe[i,j]; metrics[m]['wholeMm'][i]=float(np.sqrt(np.mean((mesh-target[i])**2))*10); metrics[m]['noseMm'][i]=float(np.sqrt(np.mean((mesh[nose]-target[i,nose])**2))*10); _,_,d=closest_point_on_scan_gpu(torch.as_tensor(mesh,device=dev),sv,sf,chunk=768); metrics[m]['scanRmsMm'][i]=float(torch.sqrt(torch.mean(d*d)).item()*10); mr=float(ratio(mesh)); metrics[m]['tgtRatio'][i]=mr; metrics[m]['refRatioApePct'][i]=100*abs(mr/ref[i]-1); metrics[m]['baryRefApePct'][i]=100*abs(mr/bary[i]-1)
  if (i+1)%40==0 or i==N-1: PROGRESS.write_text(json.dumps({'status':'IN_PROGRESS','subjectsProcessed':i+1})+'\n'); print(f'W136 {i+1}/{N}',flush=True)
 cmp={}
 for j,b in enumerate(('raw','local','denominatorOnly','fullAnchor','shuffled')): cmp[f'hybridMinus{b[0].upper()+b[1:]}']={k:boot(metrics['hybrid'][k],metrics[b][k],SEED+j*10+i) for i,k in enumerate(metrics['raw'])}
 support=[x['support'] for x in srows]; slots=sum(x['localSlotsWithNeighbors'] for x in support); raw=cmp['hybridMinusRaw']; local=cmp['hybridMinusLocal']; null=cmp['hybridMinusShuffled']; gates={'scanGainOverRaw':raw['scanRmsMm']['ci95'][1]<0,'scanNoninferiorToLocalWithin0p05mm':local['scanRmsMm']['ci95'][1]<=.05,'wholeNoninferiorToRawWithin0p05mm':raw['wholeMm']['ci95'][1]<=.05,'noseNoninferiorToRawWithin0p05mm':raw['noseMm']['ci95'][1]<=.05,'refRatioNoClearRegression':raw['refRatioApePct']['ci95'][1]<=0,'baryRefNoClearRegression':raw['baryRefApePct']['ci95'][1]<=0,'scanGainOverShuffledNull':null['scanRmsMm']['ci95'][1]<0,'localSupportAtLeast90Percent':slots/1160>=.9,'zeroRetainedTriangleFlips':flips==0}; gates['allPass']=all(gates.values())
 out={'campaign':'agent2_face_studio_3d_accuracy','experiment':'agent2_w136_denominator_anchor_ring_hybrid','status':'research_gate_passed' if gates['allPass'] else 'research_gate_failed','gpu':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-started,3),'subjects':N,'viewsPerFusion':5,'diffusedNeighborVertices':len(donors),'intervention':'copy raw positions only at denominator anchors [133,362], keep numerator anchors local, and apply half the mean adjacent raw-minus-local delta at each non-anchor one-ring neighbor before the same topology guard.','support':{'localNeighborSlots':slots,'totalSlots':1160,'fraction':slots/1160},'absoluteMetrics':{m:{k:{'mean':float(v.mean()),'subjects':N} for k,v in d.items()} for m,d in metrics.items()},'pairedComparisons':cmp,'decisionGates':gates,'topology':{'meshesChecked':N*len(METHODS),'retainedTriangleFlips':flips,'meanDisplacementRetention':{m:float(retention[:,j].mean()) for j,m in enumerate(METHODS)}},'claimBoundary':'RDF-232 synthetic fixed-photo development-only result. No locked/external scan cohort or production claim.'}
 RESULT.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n'); PROGRESS.write_text(json.dumps({'status':'COMPLETE','subjectsProcessed':N,'resultStatus':out['status'],'retainedTriangleFlips':flips})+'\n'); print(json.dumps({k:v for k,v in out.items() if k!='absoluteMetrics'},indent=2,allow_nan=False),flush=True)
if __name__=='__main__': main()
