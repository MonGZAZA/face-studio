"""Evaluate RDF-11 locked raw/TTA inputs against 468 targets and 5,023 scan triangles."""
from __future__ import annotations
import json,sys
from pathlib import Path
import cv2
import numpy as np
import torch

ROOT=Path('/content/workspace')
ART=ROOT/'artifacts/agent2_colab_explorer'
RESULT=ART/'agent2_wave1_flip_tta_rdf11_surface_result.json'
PRED=ART/'agent2_wave1_flip_tta_rdf11_surface_predictions.npz'
sys.path.insert(0,str(ROOT/'scripts/agent2_colab'));sys.path.insert(0,str(ROOT/'scripts'))

from agent2_wave1_tta_surface_l4 import add_view_features,guard_proposal
from build_cgf_geometric_cache import KEEP_IDX,compute_disagreement_features,compute_view_geometry,within_subject_normalize
from build_counterfactual_8region_dataset import REGION_NAMES,build_8region_partition
from benchmark_external_sota import vggtface_lap_ba_batch
from cgf_net import closest_point_on_scan_gpu,local_jacobian_topology_guard
from resolve_ratio_secant_gap import ANCHORS,ape,ratio
from score_rdf_locked_frozen_models import frozen_predictions

def require_l4():
 if not torch.cuda.is_available():raise RuntimeError('RDF-11 TTA scoring requires Colab L4')
 prop=torch.cuda.get_device_properties(0);info={'name':torch.cuda.get_device_name(0),'vramGiB':prop.total_memory/1024**3}
 if 'L4' not in info['name'] or info['vramGiB']<20:raise RuntimeError(f'Expected NVIDIA L4, got {info}')
 return info

def boot_delta(tta,raw,seed=261227):
 d=np.asarray(tta,float)-np.asarray(raw,float);rng=np.random.default_rng(seed);ix=rng.integers(len(d),size=(10000,len(d)))
 ci=np.quantile(d[ix].mean(1),[.025,.975])
 return {'pairedDeltaTtaMinusRaw':float(d.mean()),'ci95':[float(ci[0]),float(ci[1])],
         'subjects':len(d),'bootstrapResamples':10000}

def main():
 gpu=require_l4()
 data=np.load(ROOT/'research-data/cgf-geometric-cache.npz',allow_pickle=False)
 scan=np.load(ROOT/'artifacts/v9_campaign/rdf_5023_scan_cache.npz',allow_pickle=False)
 tta_result=json.loads((ART/'agent2_wave1_flip_tta_rdf11_result.json').read_text(encoding='utf-8'))
 manifest=json.loads((ROOT/'data/external_bench/agent2_rdf11/input_manifest.json').read_text(encoding='utf-8'))
 with np.load(ART/'agent2_wave1_flip_tta_rdf11_landmarks.npz',allow_pickle=False) as z:
  in_ids=z['identity'].astype(str).tolist();raw_in=z['raw_l4'].astype(np.float32);tta_in=z['tta'].astype(np.float32);sizes_in=z['view_sizes'].astype(np.int32)
 with np.load(ART/'agent2_wave1_flip_tta_rdf11_fuseshape.npz',allow_pickle=False) as z:
  fuse_ids=z['identity'].astype(str).tolist();raw_b0=z['raw_b0'].astype(np.float32);raw_loo=z['raw_loo'].astype(np.float32)
  tta_b0=z['tta_b0'].astype(np.float32);tta_loo=z['tta_loo'].astype(np.float32);faces=z['triangles'].astype(np.int64)
 rows_by_sid={int(row['subject']):row for row in manifest['rows']}
 pos={int(row['subject']):i for i,row in enumerate(manifest['rows'])}
 ids=data['va_b_subject'].astype(int).tolist();scan_pos={int(sid):i for i,sid in enumerate(scan['va_sids'])}
 if len(ids)!=11 or set(ids)!=set(pos) or set(ids)!=set(scan_pos):raise ValueError('RDF-11 manifests, CGF cache, and dense scan identities differ')
 order=np.asarray([pos[sid] for sid in ids],dtype=int)
 if in_ids!=fuse_ids:raise ValueError('RDF-11 input and fuseshape identity order mismatch')
 raw_in=raw_in[order];tta_in=tta_in[order];sizes=sizes_in[order]
 raw_b0=raw_b0[order];raw_loo=raw_loo[order];tta_b0=tta_b0[order];tta_loo=tta_loo[order]
 scan_verts=np.stack([scan['va_verts'][scan_pos[sid]] for sid in ids]).astype(np.float32)
 scan_faces=scan['faces'].astype(np.int64)
 target=data['va_b_target'].astype(np.float32);ref_ratio=data['va_b_ref_ratio'].astype(np.float64)
 labels=data['region_labels'].astype(np.int64);template=data['template'].astype(np.float64)
 _,_,_,region_normals=build_8region_partition(template)
 region_indices=[np.flatnonzero(labels==r) for r in range(len(REGION_NAMES))]
 safe_tta,tta_guard=guard_proposal(tta_b0,raw_b0,faces)

 conditions={};audits={'B0':{'retainedTriangleFlips':0},'B0_TTA':tta_guard}
 for name,lm,b0,loo in (('raw',raw_in,raw_b0,raw_loo),('tta',tta_in,safe_tta,tta_loo)):
  ordered_manifest={'rows':[rows_by_sid[sid] for sid in ids]}
  inputs=add_view_features(lm,b0,loo,sizes,ordered_manifest,template,faces,region_indices,region_normals,
                           ROOT/'data/external_bench/agent2_rdf11')
  models={'B0' if name=='raw' else 'B0_TTA':b0.copy()}
  for version in ('v6','v8','v9'):
   proposal,_,flips,_=frozen_predictions(version,data,inputs)
   if int(np.asarray(flips).sum()):raise RuntimeError(f'Frozen v{version} internal flips on {name} input')
   ref=b0
   pred,audit=guard_proposal(proposal,ref,faces)
   models[f'CGF-{version}-{name}']=pred;audits[f'CGF-{version}-{name}']=audit
  xt={k:torch.as_tensor(inputs[k],device='cuda') for k in ('X_views','d_rays','vis','m_full')}
  lap=vggtface_lap_ba_batch(xt['X_views'],xt['d_rays'],xt['vis'],xt['m_full'],
                             torch.as_tensor(data['L_cot'],device='cuda'),n_iters=4).cpu().numpy()
  lap_name=f'VGGTFace-LapBA-{name}';models[lap_name],audits[lap_name]=guard_proposal(lap,b0,faces)
  conditions[name]=models

 all_models={key:value for family in conditions.values() for key,value in family.items()}
 if sum(a.get('retainedTriangleFlips',0) for a in audits.values()):raise RuntimeError('RDF-11 retained topology flips')
 scan_faces_t=torch.as_tensor(scan_faces,device='cuda',dtype=torch.long)
 target_tgt_ratio=ratio(target[:,ANCHORS,:]).astype(np.float64)
 per_model={};dense_surfaces={}
 for name,meshes in all_models.items():
  err=(meshes-target)*10.0
  per_model[name]={
   'wholeRmseMm':np.sqrt(np.mean(np.sum(err*err,axis=-1),axis=1)),
   'noseRmseMm':np.sqrt(np.mean(np.sum(err[:,labels==3,:]**2,axis=-1),axis=1)),
   'predictedRatio':ratio(meshes[:,ANCHORS,:]).astype(np.float64),
  }
  dense_surfaces[name]=[]
  with torch.no_grad():
   for i in range(len(ids)):
    p=torch.as_tensor(meshes[i],device='cuda',dtype=torch.float32)
    sv=torch.as_tensor(scan_verts[i],device='cuda',dtype=torch.float32)
    _,_,d=closest_point_on_scan_gpu(p,sv,scan_faces_t,chunk=768)
    dense_surfaces[name].append(float(torch.sqrt(torch.mean(d*d)).item()*10.0))
  per_model[name]['predTo5023TriangleRmseMm']=np.asarray(dense_surfaces[name],dtype=np.float64)

 deltas={}
 for stem in ('B0','CGF-v6','CGF-v8','CGF-v9','VGGTFace-LapBA'):
  raw_name='B0' if stem=='B0' else f'{stem}-raw';tta_name='B0_TTA' if stem=='B0' else f'{stem}-tta'
  deltas[stem]={metric:boot_delta(per_model[tta_name][metric],per_model[raw_name][metric])
                for metric in ('wholeRmseMm','noseRmseMm','predTo5023TriangleRmseMm')}
  deltas[stem]['refRatioApe']=boot_delta(ape(per_model[tta_name]['predictedRatio'],ref_ratio),
                                         ape(per_model[raw_name]['predictedRatio'],ref_ratio))
  deltas[stem]['baryRefApe']=boot_delta(ape(per_model[tta_name]['predictedRatio'],target_tgt_ratio),
                                        ape(per_model[raw_name]['predictedRatio'],target_tgt_ratio))
 rows=[]
 for i,sid in enumerate(ids):
  row={'subject':int(sid),'refRatio':float(ref_ratio[i]),'baryRef':float(target_tgt_ratio[i]),
       'models':{name:{'tgtRatio':float(values['predictedRatio'][i]),'refRatioApePercent':float(ape(values['predictedRatio'][i],ref_ratio[i])),
                       'baryRefApePercent':float(ape(values['predictedRatio'][i],target_tgt_ratio[i])),
                       'wholeRmseMm':float(values['wholeRmseMm'][i]),'noseRmseMm':float(values['noseRmseMm'][i]),
                       'predTo5023TriangleRmseMm':float(values['predTo5023TriangleRmseMm'][i])} for name,values in per_model.items()}}
  rows.append(row)
 result={'status':'COMPLETE','experiment':'agent2_w1_flip_tta_rdf11','dataset':'RDF-11 locked','subjects':11,'viewsPerSubject':5,
  'training':'Frozen CGF-v6/v8/v9 only; RDF-11 and external cohorts remain evaluation-only; no target geometry used by inference.',
  'inferenceUsesCameraCalibrationOrCameraIds':False,'metricDefinitions':{
   'refRatio':'native locked scan reference ratio from the existing CGF cache',
   'baryRef':'ratio of the registered mapped 468 target at the declared four production ratio anchors',
   'tgtRatio':'ratio measured from each predicted mesh at those same four anchors',
   'predTo5023TriangleRmseMm':'RMS distance from each predicted 468 vertex to the exact registered 5,023-scan triangle surface; nearest points computed on Colab L4'},
  'pairedTtaMinusRaw':deltas,'topologyGuard':audits,'retainedTriangleFlips':sum(a.get('retainedTriangleFlips',0) for a in audits.values()),
  'peakCudaAllocatedMiB':float(torch.cuda.max_memory_allocated()/1024**2),'gpu':gpu,'rows':rows}
 RESULT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
 with PRED.with_suffix('.partial').open('wb') as f:np.savez_compressed(f,subject=np.asarray(ids),**{k.replace('-','_'):v for k,v in all_models.items()})
 PRED.with_suffix('.partial').replace(PRED)
 print(json.dumps({'status':result['status'],'subjects':11,'pairedTtaMinusRaw':deltas,'retainedTriangleFlips':result['retainedTriangleFlips'],
                   'peakCudaAllocatedMiB':result['peakCudaAllocatedMiB']},indent=2),flush=True)
 return 0

if __name__=='__main__':raise SystemExit(main())
