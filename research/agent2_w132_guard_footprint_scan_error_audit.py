"""W132 exact scan-error decomposition of the W125 topology-guard footprint."""
from __future__ import annotations
import json,time
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/content/workspace'); OUT=ROOT/'artifacts/agent2_colab_explorer'; FUSED=OUT/'agent2_w124_soft_ratio_anchor_fuse_output.json'
RESULT=OUT/'agent2_w132_guard_footprint_scan_error_audit_result.json'; PROGRESS=OUT/'agent2_w132_guard_footprint_scan_error_audit_progress.json'
ANCHORS=np.asarray([129,358,133,362],dtype=np.int64); N=232; SEED=20261332
def boot(x,seed):
 x=np.asarray(x,dtype=np.float64); rng=np.random.default_rng(seed); v=x[rng.integers(0,len(x),size=(10000,len(x)))].mean(axis=1); q=np.quantile(v,(.025,.975)); return {'mean':float(x.mean()),'ci95':[float(q[0]),float(q[1])],'subjects':len(x),'bootstrapResamples':10000}
def main():
 started=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0): raise RuntimeError('W132 requires Colab Pro NVIDIA L4')
 if not FUSED.is_file(): raise FileNotFoundError('W132 W124 fusion cache missing')
 rows=json.loads(FUSED.read_text()); ids=np.asarray([int(r['subject']) for r in rows])
 if len(rows)!=N or len(set(ids.tolist()))!=N: raise RuntimeError('W132 RDF subject count/uniqueness mismatch')
 geo=np.load('/content/nvme_cache/cgf-geometric-cache.npz',allow_pickle=False); scan=np.load('/content/nvme_cache/rdf_5023_scan_cache.npz',allow_pickle=False)
 if geo['tr_b_subject'].astype(int).tolist()!=ids.tolist(): raise RuntimeError('W132 geometry subject order mismatch')
 tris=geo['triangles'].astype(np.int64); ring=set()
 for tri in tris:
  t=set(int(v) for v in tri)
  if t.intersection(ANCHORS.tolist()): ring.update(t)
 categories={'anchors':np.zeros(468,dtype=bool),'oneRing':np.zeros(468,dtype=bool),'remaining':np.zeros(468,dtype=bool)}
 categories['anchors'][ANCHORS]=True; categories['oneRing'][list(ring-set(ANCHORS.tolist()))]=True; categories['remaining']=~(categories['anchors']|categories['oneRing'])
 if sum(int(v.sum()) for v in categories.values())!=468: raise RuntimeError('W132 category partition is incomplete')
 from cgf_net import closest_point_on_scan_gpu,local_jacobian_topology_guard
 dev=torch.device('cuda'); faces=torch.as_tensor(tris,device=dev,dtype=torch.long); adj=torch.as_tensor(geo['adj_1ring'].astype(np.float32),device=dev); scan_faces=torch.as_tensor(scan['faces'].astype(np.int64),device=dev,dtype=torch.long); smap={int(s):i for i,s in enumerate(scan['tr_sids'])}
 data={c:{k:np.zeros(N,dtype=np.float64) for k in ('localScanMseMm2','candidateScanMseMm2','candidateMinusLocalMseMm2','candidateGuardShiftMm','localGuardShiftMm')} for c in categories}; flips_total=0; moved_counts={c:np.zeros(N,dtype=np.int64) for c in categories}; pre_candidate=[]
 for i,(sid,row) in enumerate(zip(ids,rows)):
  raw=np.asarray(row['rawMesh'],dtype=np.float32).reshape(468,3); local=np.asarray(row['localMesh'],dtype=np.float32).reshape(468,3); edited=local.copy(); edited[ANCHORS]=raw[ANCHORS]; pre_candidate.append(edited)
  base=geo['tr_b_m_full'][i].astype(np.float32); pred=np.stack([local,edited]); baset=np.repeat(base[None],2,axis=0); out,ret,flip=local_jacobian_topology_guard(torch.as_tensor(baset,device=dev),torch.as_tensor(pred-baset,device=dev),faces,adj,min_ratio=.10,steps=12); flips_total+=int(flip.sum().item()); guarded=out.cpu().numpy()
  if int(flip.sum().item()): raise RuntimeError('W132 topology guard retained flips')
  sv=torch.as_tensor(scan['tr_verts'][smap[int(sid)]].astype(np.float32),device=dev); _,_,d0=closest_point_on_scan_gpu(torch.as_tensor(guarded[0],device=dev),sv,scan_faces,chunk=768); _,_,d1=closest_point_on_scan_gpu(torch.as_tensor(guarded[1],device=dev),sv,scan_faces,chunk=768); d0=(d0.cpu().numpy()*10)**2; d1=(d1.cpu().numpy()*10)**2
  shift0=np.linalg.norm(guarded[0]-local,axis=1)*10; shift1=np.linalg.norm(guarded[1]-edited,axis=1)*10
  for c,mask in categories.items():
   data[c]['localScanMseMm2'][i]=float(d0[mask].mean()); data[c]['candidateScanMseMm2'][i]=float(d1[mask].mean()); data[c]['candidateMinusLocalMseMm2'][i]=float((d1[mask]-d0[mask]).mean()); data[c]['candidateGuardShiftMm'][i]=float(shift1[mask].mean()); data[c]['localGuardShiftMm'][i]=float(shift0[mask].mean()); moved_counts[c][i]=int(np.sum(shift1[mask]>1e-6))
  if (i+1)%40==0 or i==N-1: PROGRESS.write_text(json.dumps({'status':'IN_PROGRESS','subjectsProcessed':i+1,'subjectsExpected':N})+'\n'); print(f'W132 {i+1}/{N}',flush=True)
 summary={}
 for j,(c,metrics) in enumerate(data.items()): summary[c]={'vertices':int(categories[c].sum()),'meanPerSubject':{k:boot(v,SEED+j*100+ki) for ki,(k,v) in enumerate(metrics.items())},'guardChangedVertexCount':{'mean':float(moved_counts[c].mean()),'min':int(moved_counts[c].min()),'max':int(moved_counts[c].max())}}
 out={'campaign':'agent2_face_studio_3d_accuracy','experiment':'agent2_w132_guard_footprint_scan_error_audit','status':'diagnostic_complete','gpu':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-started,3),'subjects':N,'meshesGuarded':N*2,'retainedTriangleFlips':flips_total,'categories':summary,'interpretationSign':'candidateMinusLocalMseMm2 < 0 favors the guarded full-anchor candidate over guarded local geometry; guard shift is mean Euclidean displacement caused by the guard in mm.','claimBoundary':'RDF-232 development-only decomposition diagnostic; no model selection, locked/external cohort, or production claim.'}
 RESULT.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n'); PROGRESS.write_text(json.dumps({'status':'COMPLETE','subjectsProcessed':N,'retainedTriangleFlips':flips_total})+'\n'); print(json.dumps(out,indent=2,allow_nan=False),flush=True)
if __name__=='__main__': main()
