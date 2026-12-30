"""W125 post-fusion 3D ratio-anchor transfer from cached five-view outputs."""
from __future__ import annotations
import json,time
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/content/workspace'); OUT=ROOT/'artifacts/agent2_colab_explorer'
FUSED=OUT/'agent2_w124_soft_ratio_anchor_fuse_output.json'; SUPPORT=OUT/'agent2_w78_ratio_anchor_holdout_result.json'
RESULT=OUT/'agent2_w125_postfusion_ratio_anchor_transfer_result.json'; PROGRESS=OUT/'agent2_w125_postfusion_ratio_anchor_transfer_progress.json'
METHODS=('raw','local','postfusionRawAnchor','ratioBlend25','ratioBlend50','ratioBlend75','ratioAnchored','nonlocal','shuffled')
ANCHORS=np.asarray([129,358,133,362],dtype=np.int64); SEED=20261325
def ratio(mesh):
 return np.linalg.norm(mesh[...,129,:]-mesh[...,358,:],axis=-1)/np.maximum(np.linalg.norm(mesh[...,133,:]-mesh[...,362,:],axis=-1),1e-9)
def boot(a,b,seed):
 d=np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64); rng=np.random.default_rng(seed); ix=rng.integers(0,len(d),size=(10000,len(d))); ci=np.quantile(d[ix].mean(axis=1),(.025,.975))
 return {'meanCandidateMinusBaseline':float(d.mean()),'ci95':[float(ci[0]),float(ci[1])],'subjects':len(d),'bootstrapResamples':10000}
def main():
 started=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0): raise RuntimeError('W125 requires Colab Pro NVIDIA L4')
 if not FUSED.is_file() or not SUPPORT.is_file(): raise FileNotFoundError('W124 fused cache or W78 support cache missing')
 rows=json.loads(FUSED.read_text()); srows=json.loads(SUPPORT.read_text())['perSubjectMetrics']; subjects=np.asarray([int(r['subject']) for r in rows])
 if len(rows)!=232 or len(srows)!=232 or [int(x['subject']) for x in srows]!=subjects.tolist(): raise RuntimeError('W125 subject order/count mismatch')
 for r in rows:
  raw=np.asarray(r['rawMesh'],dtype=np.float32).reshape(468,3); local=np.asarray(r['localMesh'],dtype=np.float32).reshape(468,3); cand=local.copy(); cand[ANCHORS]=raw[ANCHORS]; r['postfusionRawAnchorMesh']=cand.reshape(-1).tolist()
 if any(any(f'{m}Mesh' not in r or len(r[f'{m}Mesh'])!=1404 for m in METHODS) for r in rows): raise RuntimeError('W125 cached mesh arm missing')
 gp=Path('/content/nvme_cache/cgf-geometric-cache.npz'); sp=Path('/content/nvme_cache/rdf_5023_scan_cache.npz'); geo=np.load(gp,allow_pickle=False); scan=np.load(sp,allow_pickle=False)
 if geo['tr_b_subject'].astype(int).tolist()!=subjects.tolist(): raise RuntimeError('W125 RDF subject inventory mismatch')
 from cgf_net import closest_point_on_scan_gpu,local_jacobian_topology_guard
 dev=torch.device('cuda'); pred=np.asarray([[np.asarray(r[f'{m}Mesh'],dtype=np.float32).reshape(468,3) for m in METHODS] for r in rows],dtype=np.float32)
 base=np.repeat(geo['tr_b_m_full'].astype(np.float32)[:,None],len(METHODS),axis=1).reshape(-1,468,3)
 faces=torch.as_tensor(geo['triangles'].astype(np.int64),device=dev,dtype=torch.long); adj=torch.as_tensor(geo['adj_1ring'].astype(np.float32),device=dev)
 safe_t,ret_t,flip_t=local_jacobian_topology_guard(torch.as_tensor(base,device=dev),torch.as_tensor(pred.reshape(-1,468,3)-base,device=dev),faces,adj,min_ratio=.10,steps=12)
 flips=int(flip_t.sum().item())
 if flips: raise RuntimeError(f'W125 topology guard retained {flips} triangle flips')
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
   PROGRESS.write_text(json.dumps({'status':'IN_PROGRESS','subjectsProcessed':i+1,'subjectsExpected':232})+'\n'); print(f'W125 score {i+1}/232',flush=True)
 comparisons={}
 for k,m in enumerate(METHODS[1:]): comparisons[f'{m}MinusRaw']={x:boot(metrics[m][x],metrics['raw'][x],SEED+k*10+j) for j,x in enumerate(metrics['raw'])}
 for k,b in enumerate(('local','shuffled','ratioBlend25','ratioBlend50','ratioBlend75','ratioAnchored')): comparisons[f'postfusionRawAnchorMinus{b[0].upper()+b[1:]}']={x:boot(metrics['postfusionRawAnchor'][x],metrics[b][x],SEED+100+k*10+j) for j,x in enumerate(metrics['raw'])}
 supp=[x['support'] for x in srows]; local_slots=sum(x['localSlotsWithNeighbors'] for x in supp); denom=232*5; raw=comparisons['postfusionRawAnchorMinusRaw']; local=comparisons['postfusionRawAnchorMinusLocal']; null=comparisons['postfusionRawAnchorMinusShuffled']
 gates={'scanGainOverRaw':raw['scanRmsMm']['ci95'][1]<0,'scanNoninferiorToLocalWithin0p05mm':local['scanRmsMm']['ci95'][1]<=.05,'wholeNoninferiorToRawWithin0p05mm':raw['wholeMm']['ci95'][1]<=.05,'noseNoninferiorToRawWithin0p05mm':raw['noseMm']['ci95'][1]<=.05,'refRatioNoClearRegression':raw['refRatioApePct']['ci95'][1]<=0,'baryRefNoClearRegression':raw['baryRefApePct']['ci95'][1]<=0,'scanGainOverShuffledNull':null['scanRmsMm']['ci95'][1]<0,'localSupportAtLeast90Percent':local_slots/denom>=.90,'zeroRetainedTriangleFlips':flips==0}; gates['allPass']=all(gates.values())
 out={'campaign':'agent2_face_studio_3d_accuracy','experiment':'agent2_w125_postfusion_ratio_anchor_transfer','status':'research_gate_passed' if gates['allPass'] else 'research_gate_failed','gpu':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-started,3),'subjects':232,'viewsPerFusion':5,'intervention':'Copy only the four raw fused 3D vertices [129,358,133,362] into the local-consensus fused mesh before topology guard. No scan/target input to intervention.','support':{'localNeighborSlots':local_slots,'totalSlots':denom,'fraction':local_slots/denom},'absoluteMetrics':{m:{k:{'mean':float(v.mean()),'subjects':232} for k,v in metrics[m].items()} for m in METHODS},'pairedComparisons':comparisons,'decisionGates':gates,'perSubjectMetrics':[{'subject':int(subjects[i]),'support':supp[i],**{m:{k:float(v[i]) for k,v in metrics[m].items()} for m in METHODS}} for i in range(232)],'topology':{'meshesChecked':232*len(METHODS),'retainedTriangleFlips':flips,'meanDisplacementRetention':{m:float(retention[:,j].mean()) for j,m in enumerate(METHODS)}},'provenance':{'fusedCache':'artifacts/agent2_colab_explorer/agent2_w124_soft_ratio_anchor_fuse_output.json','supportCache':'artifacts/agent2_colab_explorer/agent2_w78_ratio_anchor_holdout_result.json'},'claimBoundary':'RDF-232 synthetic fixed-photo development-only result; no locked/external scan cohort and no production claim.'}
 RESULT.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n'); PROGRESS.write_text(json.dumps({'status':'COMPLETE','subjectsProcessed':232,'resultStatus':out['status'],'retainedTriangleFlips':flips})+'\n'); print(json.dumps({k:v for k,v in out.items() if k!='perSubjectMetrics'},indent=2,allow_nan=False),flush=True)
if __name__=='__main__': main()
