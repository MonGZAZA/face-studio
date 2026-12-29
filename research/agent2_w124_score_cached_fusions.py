"""W124 exact scoring of the already fused 13-arm Colab cache."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/content/workspace')
OUT=ROOT/'artifacts/agent2_colab_explorer'
FUSED=OUT/'agent2_w124_soft_ratio_anchor_fuse_output.json'
W78=OUT/'agent2_w78_ratio_anchor_holdout_result.json'
RESULT=OUT/'agent2_w124_soft_ratio_anchor_sweep_result.json'
PROGRESS=OUT/'agent2_w124_soft_ratio_anchor_sweep_progress.json'
METHODS=('raw','w70','w71','w72','w73','w74','local','ratioBlend25','ratioBlend50','ratioBlend75','ratioAnchored','nonlocal','shuffled')
SEED=20261324

def boot_delta(candidate,baseline,seed):
 delta=np.asarray(candidate,dtype=np.float64)-np.asarray(baseline,dtype=np.float64)
 rng=np.random.default_rng(seed); idx=rng.integers(0,len(delta),size=(10000,len(delta)))
 ci=np.quantile(delta[idx].mean(axis=1),(.025,.975))
 return {'meanCandidateMinusBaseline':float(delta.mean()),'ci95':[float(ci[0]),float(ci[1])],'subjects':int(len(delta)),'bootstrapResamples':10000}
def ratio(mesh):
 return np.linalg.norm(mesh[...,129,:]-mesh[...,358,:],axis=-1)/np.maximum(np.linalg.norm(mesh[...,133,:]-mesh[...,362,:],axis=-1),1e-9)
def main():
 start=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0): raise RuntimeError('W124 scoring requires Colab Pro NVIDIA L4')
 if not FUSED.is_file() or not W78.is_file(): raise FileNotFoundError('W124 fused cache or W78 support evidence missing')
 fused=json.loads(FUSED.read_text()); support0=json.loads(W78.read_text())['perSubjectMetrics']
 subjects=np.asarray([int(r['subject']) for r in fused],dtype=np.int64)
 if len(fused)!=232 or len(set(subjects.tolist()))!=232: raise RuntimeError('W124 fused cache subject inventory mismatch')
 if [int(r['subject']) for r in support0]!=subjects.tolist(): raise RuntimeError('W78 support/cache subject order mismatch')
 if any(any(f'{m}Mesh' not in r or len(r[f'{m}Mesh'])!=1404 for m in METHODS) for r in fused): raise RuntimeError('W124 fused cache method/mesh payload incomplete')
 progress={'status':'IN_PROGRESS','stage':'exact_scan_score','subjectsProcessed':0,'subjectsExpected':232}; PROGRESS.write_text(json.dumps(progress)+'\n')
 geo_path=Path('/content/nvme_cache/cgf-geometric-cache.npz'); scan_path=Path('/content/nvme_cache/rdf_5023_scan_cache.npz')
 geo=np.load(geo_path,allow_pickle=False); scan=np.load(scan_path,allow_pickle=False)
 if geo['tr_b_subject'].astype(int).tolist()!=subjects.tolist(): raise RuntimeError('W124 geometric cache subject order mismatch')
 pred=np.asarray([[np.asarray(r[f'{m}Mesh'],dtype=np.float32).reshape(468,3) for m in METHODS] for r in fused],dtype=np.float32)
 if pred.shape!=(232,len(METHODS),468,3) or not np.isfinite(pred).all(): raise RuntimeError(f'bad prediction cache shape or values {pred.shape}')
 from cgf_net import closest_point_on_scan_gpu,local_jacobian_topology_guard
 dev=torch.device('cuda'); faces=torch.as_tensor(geo['triangles'].astype(np.int64),device=dev,dtype=torch.long); adj=torch.as_tensor(geo['adj_1ring'].astype(np.float32),device=dev)
 base=np.repeat(geo['tr_b_m_full'].astype(np.float32)[:,None],len(METHODS),axis=1).reshape(-1,468,3)
 safe_t,ret_t,flip_t=local_jacobian_topology_guard(torch.as_tensor(base,device=dev),torch.as_tensor(pred.reshape(-1,468,3)-base,device=dev),faces,adj,min_ratio=.10,steps=12)
 flips=int(flip_t.sum().item())
 if flips: raise RuntimeError(f'W124 topology guard retained {flips} flips')
 safe=safe_t.cpu().numpy().reshape(232,len(METHODS),468,3); retention=ret_t.cpu().numpy().reshape(232,len(METHODS))
 target=geo['tr_b_target'].astype(np.float32); labels=geo['region_labels']; names=[x.decode() if isinstance(x,bytes) else str(x) for x in geo['region_names']]; nose=labels==next(i for i,n in enumerate(names) if 'nose' in n.lower())
 ref=geo['tr_b_ref_ratio'].astype(np.float64); bary=ratio(target).astype(np.float64); sf=torch.as_tensor(scan['faces'].astype(np.int64),device=dev,dtype=torch.long); smap={int(s):i for i,s in enumerate(scan['tr_sids'])}
 metrics={m:{k:np.zeros(232,dtype=np.float64) for k in ('wholeMm','noseMm','scanRmsMm','refRatioApePct','baryRefApePct','tgtRatio')} for m in METHODS}
 for i,sid in enumerate(subjects):
  sv=torch.as_tensor(scan['tr_verts'][smap[int(sid)]].astype(np.float32),device=dev)
  for j,m in enumerate(METHODS):
   mesh=safe[i,j]; metrics[m]['wholeMm'][i]=float(np.sqrt(np.mean((mesh-target[i])**2))*10); metrics[m]['noseMm'][i]=float(np.sqrt(np.mean((mesh[nose]-target[i,nose])**2))*10)
   _,_,d=closest_point_on_scan_gpu(torch.as_tensor(mesh,device=dev),sv,sf,chunk=768); metrics[m]['scanRmsMm'][i]=float(torch.sqrt(torch.mean(d*d)).item()*10)
   mr=float(ratio(mesh)); metrics[m]['tgtRatio'][i]=mr; metrics[m]['refRatioApePct'][i]=100*abs(mr/ref[i]-1); metrics[m]['baryRefApePct'][i]=100*abs(mr/bary[i]-1)
  if (i+1)%40==0 or i==231:
   progress.update({'subjectsProcessed':i+1}); PROGRESS.write_text(json.dumps(progress)+'\n'); print(f'W124 cached exact scan score {i+1}/232',flush=True)
 comparisons={}
 for ci,m in enumerate(METHODS[1:]):
  comparisons[f'{m}MinusRaw']={k:boot_delta(metrics[m][k],metrics['raw'][k],SEED+ci*10+j) for j,k in enumerate(metrics['raw'])}
 for ci,m in enumerate(('ratioBlend25','ratioBlend50','ratioBlend75')):
  for bi,b in enumerate(('local','ratioAnchored','shuffled')):
   bkey={'local':'Local','ratioAnchored':'RatioAnchored','shuffled':'Shuffled'}[b]
   comparisons[f'{m}Minus{bkey}']={k:boot_delta(metrics[m][k],metrics[b][k],SEED+100+ci*30+bi*10+j) for j,k in enumerate(metrics['raw'])}
 support=[r['support'] for r in support0]; local_slots=sum(x['localSlotsWithNeighbors'] for x in support); denominator=232*5
 gates={}
 for m in ('ratioBlend25','ratioBlend50','ratioBlend75'):
  raw=comparisons[f'{m}MinusRaw']; local=comparisons[f'{m}MinusLocal']; null=comparisons[f'{m}MinusShuffled']
  g={'scanGainOverRaw':raw['scanRmsMm']['ci95'][1]<0,'scanNoninferiorToLocalWithin0p05mm':local['scanRmsMm']['ci95'][1]<=.05,'wholeNoninferiorToRawWithin0p05mm':raw['wholeMm']['ci95'][1]<=.05,'noseNoninferiorToRawWithin0p05mm':raw['noseMm']['ci95'][1]<=.05,'refRatioNoClearRegression':raw['refRatioApePct']['ci95'][1]<=0,'baryRefNoClearRegression':raw['baryRefApePct']['ci95'][1]<=0,'scanGainOverShuffledNull':null['scanRmsMm']['ci95'][1]<0,'localSupportAtLeast90Percent':local_slots/denominator>=.90,'zeroRetainedTriangleFlips':flips==0}; g['allPass']=all(g.values()); gates[m]=g
 result={'campaign':'agent2_face_studio_3d_accuracy','experiment':'agent2_w124_soft_ratio_anchor_sweep','status':'research_gate_passed' if any(g['allPass'] for g in gates.values()) else 'research_gate_failed','gpu':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-start,3),'subjects':232,'selectedRgbViewsPerFusion':5,'blendDefinition':'At four ratio-defining x/y landmarks, alpha of raw detector coordinates plus (1-alpha) of W77 local-consensus coordinates; z unchanged. alpha=0.25,0.50,0.75.','support':{'localNeighborSlots':local_slots,'slotsTotal':denominator,'fraction':local_slots/denominator},'absoluteMetrics':{m:{k:{'mean':float(v.mean()),'subjects':232} for k,v in metrics[m].items()} for m in METHODS},'pairedComparisons':comparisons,'decisionGates':gates,'perSubjectMetrics':[{'subject':int(subjects[i]),'support':support[i],**{m:{k:float(v[i]) for k,v in metrics[m].items()} for m in METHODS}} for i in range(232)],'topology':{'guard':'B0-relative local Jacobian, min_ratio 0.10, steps 12','meshesChecked':232*len(METHODS),'retainedTriangleFlips':flips,'meanDisplacementRetention':{m:float(retention[:,j].mean()) for j,m in enumerate(METHODS)}},'provenance':{'fusedCache':'artifacts/agent2_colab_explorer/agent2_w124_soft_ratio_anchor_fuse_output.json','supportCache':'artifacts/agent2_colab_explorer/agent2_w78_ratio_anchor_holdout_result.json'},'claimBoundary':'RDF-232 synthetic fixed-photo development sweep only. No RDF-11 or external scan cohort. No production claim.'}
 RESULT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n'); PROGRESS.write_text(json.dumps({'status':'COMPLETE','subjectsProcessed':232,'resultStatus':result['status'],'retainedTriangleFlips':flips})+'\n'); print(json.dumps({k:v for k,v in result.items() if k!='perSubjectMetrics'},indent=2,allow_nan=False),flush=True)
if __name__=='__main__': main()
