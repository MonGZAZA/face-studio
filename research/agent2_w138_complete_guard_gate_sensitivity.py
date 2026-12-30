"""W138 full W125 strict-gate sensitivity across three preregistered guard thresholds."""
from __future__ import annotations
import json,time
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/content/workspace'); OUT=ROOT/'artifacts/agent2_colab_explorer'; FUSED=OUT/'agent2_w124_soft_ratio_anchor_fuse_output.json'; SUPPORT=OUT/'agent2_w78_ratio_anchor_holdout_result.json'
RESULT=OUT/'agent2_w138_complete_guard_gate_sensitivity_result.json'; PROGRESS=OUT/'agent2_w138_complete_guard_gate_sensitivity_progress.json'
THRESHOLDS=(.05,.10,.20); METHODS=('raw','local','fullAnchor','shuffled'); ANCHORS=np.asarray([129,358,133,362]); N=232; SEED=20261338
def ratio(m): return np.linalg.norm(m[...,129,:]-m[...,358,:],axis=-1)/np.maximum(np.linalg.norm(m[...,133,:]-m[...,362,:],axis=-1),1e-9)
def boot(a,b,seed):
 d=np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64); rng=np.random.default_rng(seed); z=d[rng.integers(0,len(d),size=(10000,len(d)))].mean(axis=1); q=np.quantile(z,(.025,.975)); return {'meanCandidateMinusBaseline':float(d.mean()),'ci95':[float(q[0]),float(q[1])],'subjects':len(d),'bootstrapResamples':10000}
def main():
 started=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0): raise RuntimeError('W138 requires Colab Pro NVIDIA L4')
 if not FUSED.is_file() or not SUPPORT.is_file(): raise FileNotFoundError('W138 fusion/support cache missing')
 rows=json.loads(FUSED.read_text()); sr=json.loads(SUPPORT.read_text())['perSubjectMetrics']; ids=np.asarray([int(r['subject']) for r in rows])
 if len(rows)!=N or [int(x['subject']) for x in sr]!=ids.tolist(): raise RuntimeError('W138 RDF subject inventory mismatch')
 geo=np.load('/content/nvme_cache/cgf-geometric-cache.npz',allow_pickle=False); scan=np.load('/content/nvme_cache/rdf_5023_scan_cache.npz',allow_pickle=False)
 if geo['tr_b_subject'].astype(int).tolist()!=ids.tolist(): raise RuntimeError('W138 geometry subject order mismatch')
 raw=np.asarray([np.asarray(r['rawMesh'],dtype=np.float32).reshape(468,3) for r in rows]); local=np.asarray([np.asarray(r['localMesh'],dtype=np.float32).reshape(468,3) for r in rows]); full=local.copy(); full[:,ANCHORS]=raw[:,ANCHORS]; shuf=np.asarray([np.asarray(r['shuffledMesh'],dtype=np.float32).reshape(468,3) for r in rows]); pred=np.stack([raw,local,full,shuf],axis=1)
 base=geo['tr_b_m_full'].astype(np.float32); bt=np.repeat(base[:,None],len(METHODS),axis=1); faces=torch.as_tensor(geo['triangles'].astype(np.int64),device='cuda',dtype=torch.long); adj=torch.as_tensor(geo['adj_1ring'].astype(np.float32),device='cuda')
 from cgf_net import closest_point_on_scan_gpu,local_jacobian_topology_guard
 safe_by={}; ret_by={}; flips_by={}
 for th in THRESHOLDS:
  safe,ret,flip=local_jacobian_topology_guard(torch.as_tensor(bt.reshape(-1,468,3),device='cuda'),torch.as_tensor((pred-bt).reshape(-1,468,3),device='cuda'),faces,adj,min_ratio=th,steps=12); safe_by[th]=safe.cpu().numpy().reshape(N,len(METHODS),468,3); ret_by[th]=ret.cpu().numpy().reshape(N,len(METHODS)); flips_by[th]=int(flip.sum().item())
  if flips_by[th]: raise RuntimeError(f'W138 threshold {th} retained {flips_by[th]} flips')
 target=geo['tr_b_target'].astype(np.float32); labels=geo['region_labels']; names=[x.decode() if isinstance(x,bytes) else str(x) for x in geo['region_names']]; nose=labels==next(i for i,n in enumerate(names) if 'nose' in n.lower()); ref=geo['tr_b_ref_ratio'].astype(np.float64); bary=ratio(target).astype(np.float64); sf=torch.as_tensor(scan['faces'].astype(np.int64),device='cuda',dtype=torch.long); smap={int(s):i for i,s in enumerate(scan['tr_sids'])}
 metrics={th:{m:{k:np.zeros(N,dtype=np.float64) for k in ('wholeMm','noseMm','scanRmsMm','refRatioApePct','baryRefApePct')} for m in METHODS} for th in THRESHOLDS}
 for i,sid in enumerate(ids):
  sv=torch.as_tensor(scan['tr_verts'][smap[int(sid)]].astype(np.float32),device='cuda')
  for th in THRESHOLDS:
   for j,m in enumerate(METHODS):
    mesh=safe_by[th][i,j]; d=metrics[th][m]; d['wholeMm'][i]=float(np.sqrt(np.mean((mesh-target[i])**2))*10); d['noseMm'][i]=float(np.sqrt(np.mean((mesh[nose]-target[i,nose])**2))*10); _,_,sd=closest_point_on_scan_gpu(torch.as_tensor(mesh,device='cuda'),sv,sf,chunk=768); d['scanRmsMm'][i]=float(torch.sqrt(torch.mean(sd*sd)).item()*10); mr=float(ratio(mesh)); d['refRatioApePct'][i]=100*abs(mr/ref[i]-1); d['baryRefApePct'][i]=100*abs(mr/bary[i]-1)
  if (i+1)%32==0 or i==N-1: PROGRESS.write_text(json.dumps({'status':'IN_PROGRESS','subjectsProcessed':i+1})+'\n'); print(f'W138 {i+1}/{N}',flush=True)
 results={}; support_slots=sum(x['support']['localSlotsWithNeighbors'] for x in sr); support_fraction=support_slots/(N*5)
 for ti,th in enumerate(THRESHOLDS):
  comp={}
  for j,b in enumerate(('raw','local','shuffled')): comp[f'fullAnchorMinus{b[0].upper()+b[1:]}']={k:boot(metrics[th]['fullAnchor'][k],metrics[th][b][k],SEED+ti*100+j*10+ki) for ki,k in enumerate(metrics[th]['raw'])}
  rawc=comp['fullAnchorMinusRaw']; loc=comp['fullAnchorMinusLocal']; nul=comp['fullAnchorMinusShuffled']; gates={'scanGainOverRaw':rawc['scanRmsMm']['ci95'][1]<0,'scanNoninferiorToLocalWithin0p05mm':loc['scanRmsMm']['ci95'][1]<=.05,'wholeNoninferiorToRawWithin0p05mm':rawc['wholeMm']['ci95'][1]<=.05,'noseNoninferiorToRawWithin0p05mm':rawc['noseMm']['ci95'][1]<=.05,'refRatioNoClearRegression':rawc['refRatioApePct']['ci95'][1]<=0,'baryRefNoClearRegression':rawc['baryRefApePct']['ci95'][1]<=0,'scanGainOverShuffledNull':nul['scanRmsMm']['ci95'][1]<0,'localSupportAtLeast90Percent':support_fraction>=.9,'zeroRetainedTriangleFlips':flips_by[th]==0}; gates['allPass']=all(gates.values())
  results[str(th)]={'absoluteMetrics':{m:{k:{'mean':float(v.mean()),'subjects':N} for k,v in metrics[th][m].items()} for m in METHODS},'pairedComparisons':comp,'decisionGates':gates,'guardRetention':{m:float(ret_by[th][:,j].mean()) for j,m in enumerate(METHODS)},'retainedTriangleFlips':flips_by[th]}
 out={'campaign':'agent2_face_studio_3d_accuracy','experiment':'agent2_w138_complete_guard_gate_sensitivity','status':'diagnostic_complete','gpu':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-started,3),'subjects':N,'thresholds':list(THRESHOLDS),'steps':12,'support':{'localNeighborSlots':support_slots,'totalSlots':N*5,'fraction':support_fraction},'results':results,'claimBoundary':'RDF-232 strict-gate sensitivity diagnostic only; no threshold selected and no locked/external/production claim.'}
 RESULT.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n'); PROGRESS.write_text(json.dumps({'status':'COMPLETE','subjectsProcessed':N,'allThresholdsZeroFlips':True})+'\n'); print(json.dumps(out,indent=2,allow_nan=False),flush=True)
if __name__=='__main__': main()
