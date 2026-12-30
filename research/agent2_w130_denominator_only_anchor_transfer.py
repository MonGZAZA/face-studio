"""W130 fixed denominator-only post-fusion 3D anchor transfer."""
from __future__ import annotations
import json,time
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/content/workspace'); OUT=ROOT/'artifacts/agent2_colab_explorer'
FUSED=OUT/'agent2_w124_soft_ratio_anchor_fuse_output.json'; SUPPORT=OUT/'agent2_w78_ratio_anchor_holdout_result.json'
RESULT=OUT/'agent2_w130_denominator_only_anchor_transfer_result.json'; PROGRESS=OUT/'agent2_w130_denominator_only_anchor_transfer_progress.json'
METHODS=('raw','local','denominatorOnly','fullAnchor','shuffled'); ANCHORS=np.asarray([133,362],dtype=np.int64); SEED=20261330
def ratio(m): return np.linalg.norm(m[...,129,:]-m[...,358,:],axis=-1)/np.maximum(np.linalg.norm(m[...,133,:]-m[...,362,:],axis=-1),1e-9)
def boot(a,b,seed):
 d=np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64); rng=np.random.default_rng(seed); means=d[rng.integers(0,len(d),size=(10000,len(d)))].mean(axis=1); ci=np.quantile(means,(.025,.975)); return {'meanCandidateMinusBaseline':float(d.mean()),'ci95':[float(ci[0]),float(ci[1])],'subjects':len(d),'bootstrapResamples':10000}
def main():
 started=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0): raise RuntimeError('W130 requires Colab Pro NVIDIA L4')
 if not FUSED.is_file() or not SUPPORT.is_file(): raise FileNotFoundError('W130 fusion/support cache missing')
 rows=json.loads(FUSED.read_text()); srows=json.loads(SUPPORT.read_text())['perSubjectMetrics']; ids=np.asarray([int(r['subject']) for r in rows])
 if len(rows)!=232 or len(srows)!=232 or [int(x['subject']) for x in srows]!=ids.tolist(): raise RuntimeError('W130 RDF subject inventory mismatch')
 for r in rows:
  raw=np.asarray(r['rawMesh'],dtype=np.float32).reshape(468,3); local=np.asarray(r['localMesh'],dtype=np.float32).reshape(468,3); candidate=local.copy(); candidate[ANCHORS]=raw[ANCHORS]; r['denominatorOnlyMesh']=candidate.reshape(-1).tolist(); full=local.copy(); full[[129,358,133,362]]=raw[[129,358,133,362]]; r['postfusionRawAnchorMesh']=full.reshape(-1).tolist()
 if any(f'{m}Mesh' not in r or len(r[f'{m}Mesh'])!=1404 for r in rows for m in ('raw','local','shuffled')): raise RuntimeError('W130 cached control arm missing')
 geo=np.load('/content/nvme_cache/cgf-geometric-cache.npz',allow_pickle=False); scan=np.load('/content/nvme_cache/rdf_5023_scan_cache.npz',allow_pickle=False)
 if geo['tr_b_subject'].astype(int).tolist()!=ids.tolist(): raise RuntimeError('W130 geometry subject mismatch')
 from cgf_net import closest_point_on_scan_gpu,local_jacobian_topology_guard
 dev=torch.device('cuda'); pred=np.asarray([[np.asarray(r['denominatorOnlyMesh'] if m=='denominatorOnly' else r['postfusionRawAnchorMesh'] if m=='fullAnchor' else r[f'{m}Mesh'],dtype=np.float32).reshape(468,3) for m in METHODS] for r in rows],dtype=np.float32)
 base=np.repeat(geo['tr_b_m_full'].astype(np.float32)[:,None],len(METHODS),axis=1).reshape(-1,468,3); faces=torch.as_tensor(geo['triangles'].astype(np.int64),device=dev,dtype=torch.long); adj=torch.as_tensor(geo['adj_1ring'].astype(np.float32),device=dev)
 guarded,ret,flips_t=local_jacobian_topology_guard(torch.as_tensor(base,device=dev),torch.as_tensor(pred.reshape(-1,468,3)-base,device=dev),faces,adj,min_ratio=.10,steps=12); flips=int(flips_t.sum().item())
 if flips: raise RuntimeError(f'W130 retained {flips} triangle flips')
 safe=guarded.cpu().numpy().reshape(232,len(METHODS),468,3); retention=ret.cpu().numpy().reshape(232,len(METHODS)); target=geo['tr_b_target'].astype(np.float32); labels=geo['region_labels']; names=[x.decode() if isinstance(x,bytes) else str(x) for x in geo['region_names']]; nose=labels==next(i for i,n in enumerate(names) if 'nose' in n.lower()); ref=geo['tr_b_ref_ratio'].astype(np.float64); bary=ratio(target).astype(np.float64); sf=torch.as_tensor(scan['faces'].astype(np.int64),device=dev,dtype=torch.long); smap={int(s):i for i,s in enumerate(scan['tr_sids'])}
 metrics={m:{k:np.zeros(232,dtype=np.float64) for k in ('wholeMm','noseMm','scanRmsMm','refRatioApePct','baryRefApePct','tgtRatio')} for m in METHODS}
 for i,sid in enumerate(ids):
  sv=torch.as_tensor(scan['tr_verts'][smap[int(sid)]].astype(np.float32),device=dev)
  for j,m in enumerate(METHODS):
   mesh=safe[i,j]; metrics[m]['wholeMm'][i]=float(np.sqrt(np.mean((mesh-target[i])**2))*10); metrics[m]['noseMm'][i]=float(np.sqrt(np.mean((mesh[nose]-target[i,nose])**2))*10); _,_,d=closest_point_on_scan_gpu(torch.as_tensor(mesh,device=dev),sv,sf,chunk=768); metrics[m]['scanRmsMm'][i]=float(torch.sqrt(torch.mean(d*d)).item()*10); mr=float(ratio(mesh)); metrics[m]['tgtRatio'][i]=mr; metrics[m]['refRatioApePct'][i]=100*abs(mr/ref[i]-1); metrics[m]['baryRefApePct'][i]=100*abs(mr/bary[i]-1)
  if (i+1)%40==0 or i==231: PROGRESS.write_text(json.dumps({'status':'IN_PROGRESS','subjectsProcessed':i+1})+'\n'); print(f'W130 {i+1}/232',flush=True)
 cmp={}
 for j,b in enumerate(('raw','local','fullAnchor','shuffled')): cmp[f'denominatorOnlyMinus{b[0].upper()+b[1:]}']={k:boot(metrics['denominatorOnly'][k],metrics[b][k],SEED+j*10+i) for i,k in enumerate(metrics['raw'])}
 support=[x['support'] for x in srows]; slots=sum(x['localSlotsWithNeighbors'] for x in support); raw=cmp['denominatorOnlyMinusRaw']; local=cmp['denominatorOnlyMinusLocal']; null=cmp['denominatorOnlyMinusShuffled']; gates={'scanGainOverRaw':raw['scanRmsMm']['ci95'][1]<0,'scanNoninferiorToLocalWithin0p05mm':local['scanRmsMm']['ci95'][1]<=.05,'wholeNoninferiorToRawWithin0p05mm':raw['wholeMm']['ci95'][1]<=.05,'noseNoninferiorToRawWithin0p05mm':raw['noseMm']['ci95'][1]<=.05,'refRatioNoClearRegression':raw['refRatioApePct']['ci95'][1]<=0,'baryRefNoClearRegression':raw['baryRefApePct']['ci95'][1]<=0,'scanGainOverShuffledNull':null['scanRmsMm']['ci95'][1]<0,'localSupportAtLeast90Percent':slots/1160>=.9,'zeroRetainedTriangleFlips':flips==0}; gates['allPass']=all(gates.values())
 out={'campaign':'agent2_face_studio_3d_accuracy','experiment':'agent2_w130_denominator_only_anchor_transfer','status':'research_gate_passed' if gates['allPass'] else 'research_gate_failed','gpu':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-started,3),'subjects':232,'viewsPerFusion':5,'intervention':'copy only raw-fusion denominator anchor positions [133,362] into W77 local fused mesh before the same topology guard.','support':{'localNeighborSlots':slots,'totalSlots':1160,'fraction':slots/1160},'absoluteMetrics':{m:{k:{'mean':float(v.mean()),'subjects':232} for k,v in metrics[m].items()} for m in METHODS},'pairedComparisons':cmp,'decisionGates':gates,'topology':{'meshesChecked':232*len(METHODS),'retainedTriangleFlips':flips,'meanDisplacementRetention':{m:float(retention[:,j].mean()) for j,m in enumerate(METHODS)}},'perSubjectMetrics':[{'subject':int(ids[i]),**{m:{k:float(v[i]) for k,v in metrics[m].items()} for m in METHODS}} for i in range(232)],'claimBoundary':'RDF-232 synthetic fixed-photo development-only result; no locked/external scan cohort and no production claim.'}
 RESULT.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n'); PROGRESS.write_text(json.dumps({'status':'COMPLETE','subjectsProcessed':232,'resultStatus':out['status'],'retainedTriangleFlips':flips})+'\n'); print(json.dumps({k:v for k,v in out.items() if k!='perSubjectMetrics'},indent=2,allow_nan=False),flush=True)
if __name__=='__main__': main()
