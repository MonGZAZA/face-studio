"""W103: one locked RDF-11 check of frozen W102 non-nasal mean correction."""
from __future__ import annotations
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/content/workspace'); sys.path.insert(0,str(ROOT/'research'))
ART=ROOT/'artifacts/agent2_colab_explorer'
CKPT=ROOT/'artifacts/cgf_v11_2_checkpoints/CGF-v11.2-Full.pt'
W3=Path('/content/drive/MyDrive/face-studio-colab/data/agent2_wave3_shading_residual_cgf_oof_predictions.npz')
GEO=ROOT/'research-data/cgf-geometric-cache.npz'; SCANS=ROOT/'artifacts/v9_campaign/rdf_5023_scan_cache.npz'
OUT=ART/'agent2_w103_locked_rdf11_nonnasal_mean_result.json'; SEED=20261303

def main():
 t0=time.monotonic()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0): raise RuntimeError('W103 requires Colab Pro NVIDIA L4')
 for p in (CKPT,W3,GEO,SCANS):
  if not p.is_file(): raise FileNotFoundError(p)
 from build_cgf_geometric_cache import RIGID_UPPER_FACE,compute_vertex_normals
 from cgf_net import (AsymmetricRayNullspaceGateV11,BarycentricAnthropometricReadout,CGFNetV8Refiner,
  CounterfactualUtilityEncoder,DiffAnisoCounterfactualFusionV5,LtsBest3of5GateV91,PnCurvedAnthropometricReadout,
  WildPhysicalExpertV11_1,build_fiber_bundle_masks,compute_harmonic_coupling_Hsr,local_jacobian_topology_guard)
 from run_cgf_phase1_stage1_ablation import DEVICE,whole_rmse_mm
 from run_cgf_v10_phase1_v91 import resolve_cache
 from run_cgf_v11_1_dev import predict_v11_1
 from agent2_wave3_shading_residual_oof_l4 import ape,bootstrap,ratio,scan_rms,screened_operator
 from agent2_w98_photometric_feature_derangement_null import count_flips,guard_proposal,load_faces
 ckpt_hash=hashlib.sha256(CKPT.read_bytes()).hexdigest(); w3_hash=hashlib.sha256(W3.read_bytes()).hexdigest()
 d=np.load(GEO,allow_pickle=False); sc=np.load(SCANS,allow_pickle=False); ck=torch.load(CKPT,map_location=DEVICE,weights_only=False)
 with np.load(W3,allow_pickle=False) as z: tr_ids=z['subject'].astype(int); raw=z['raw'].astype(np.float32)
 if not np.array_equal(tr_ids,d['tr_b_subject'].astype(int)): raise ValueError('W103 train-subject alignment failed')
 residual=(d['tr_b_target'].astype(np.float32)-raw).mean(axis=0)
 faces,topology=load_faces()
 if not np.array_equal(faces,d['triangles'].astype(np.int64)): raise ValueError('W103 canonical topology mismatch')
 template=d['template']; faces_np=faces; normals=compute_vertex_normals(template.astype(np.float64),faces_np).astype(np.float32)
 normals_t=torch.as_tensor(normals,device=DEVICE); faces_t=torch.as_tensor(faces_np,device=DEVICE)
 L=np.asarray(d['L_cot']); L_t=torch.as_tensor(L,device=DEVICE); adj=torch.as_tensor(d['adj_1ring'],device=DEVICE)
 alpha=torch.as_tensor(d['region_alpha'],device=DEVICE); rigid=torch.as_tensor(RIGID_UPPER_FACE,device=DEVICE)
 labels=d['region_labels'].astype(int); nose_mask=labels==3
 ridge,_,_=build_fiber_bundle_masks(labels,template,faces_np); H=compute_harmonic_coupling_Hsr(L,ridge)
 in_dim=int(d['tr_b_X'].shape[-1]); hp=ck['locked_hyperparams']
 enc=CounterfactualUtilityEncoder(in_dim,8,32).to(DEVICE); enc.load_state_dict(ck['enc']); enc.eval()
 fus=DiffAnisoCounterfactualFusionV5(468,8,L_cot=torch.as_tensor(L),vertex_normals=torch.as_tensor(normals),use_coalition=True,use_rim=True,use_neff_gate=True,use_persp_rays=True).to(DEVICE); fus.load_state_dict(ck['fus']); fus.eval()
 inv=torch.linalg.inv(torch.eye(468,device=DEVICE)+1.5*L_t.float())
 from run_cgf_v5_1_paper_lock import build_2ring_mask
 from cgf_net import LM_ALA_L,LM_ALA_R,LM_TIP
 ma=torch.as_tensor(build_2ring_mask([LM_ALA_R,LM_ALA_L],faces_np),device=DEVICE).view(468,1); mt=torch.as_tensor(build_2ring_mask([LM_TIP],faces_np),device=DEVICE).view(468,1)
 S_ala=(ma*inv)*ma.T; S_tip=(mt*inv)*mt.T
 ref=CGFNetV8Refiner(torch.zeros(1404,40,device=DEVICE),torch.ones(40,device=DEVICE),normals_t,ridge,H,torch.zeros(468,3,device=DEVICE),torch.zeros(23,device=DEVICE),torch.ones(23,device=DEVICE),S_ala,S_tip,k_modes=40,in_dim=8*33+468*3+23,n_heads=3,drop_p=hp['drop_p'],shrink_tau=hp['shrink_tau']).to(DEVICE); ref.load_state_dict(ck['ref']); ref.eval()
 expert=WildPhysicalExpertV11_1(in_dim=8*33+468*3+23,k_modes=40,rank=int(hp['wild_rank']),cam_dim=8).to(DEVICE); expert.load_state_dict(ck['expert']); expert.eval()
 gate=LtsBest3of5GateV91.from_dict(ck['lts_gate']); rg=AsymmetricRayNullspaceGateV11.from_dict(ck['ray_gate'])
 val={k:d['va_b_'+k] for k in ('X','X_views','d_rays','vis','m_full','m_loo','target','ref_ratio','subject')}
 base,_,base_flips,*_=predict_v11_1(enc,fus,gate,rg,ref,expert,val,alpha,L_t,rigid,faces_t,adj,'rdf')
 smooth=screened_operator(faces,.05); delta=torch.as_tensor(np.broadcast_to(residual[None],(len(base),468,3)).copy(),dtype=torch.float32,device=DEVICE)
 delta=torch.einsum('ij,njk->nik',smooth,delta); delta*=torch.clamp(.15/torch.linalg.vector_norm(delta,dim=-1,keepdim=True).clamp_min(1e-12),max=1.)
 delta[:,torch.as_tensor(nose_mask,device=DEVICE),:]=0.
 cand,guard=guard_proposal(base+delta.cpu().numpy(),base,faces)
 sids=val['subject'].astype(int); scan_ids=sc['va_sids'].astype(int); pos={int(s):i for i,s in enumerate(scan_ids)}
 if set(pos)!=set(sids.tolist()): raise ValueError('W103 locked scan subject alignment failed')
 scans=np.stack([sc['va_verts'][pos[int(s)]] for s in sids]).astype(np.float32); sf=torch.as_tensor(sc['faces'].astype(np.int64),device=DEVICE)
 ref_ratio=val['ref_ratio'].astype(np.float64); t_ratio=ratio(val['target'][:,np.asarray((129,358,133,362))]).astype(np.float64)
 def metrics(mesh):
  whole=np.asarray([whole_rmse_mm(mesh[i],val['target'][i]) for i in range(len(mesh))])
  nd=(mesh-val['target'])[:,nose_mask]; nose=np.sqrt(np.mean(np.sum((nd*10.)**2,axis=-1),axis=1))
  r=ratio(mesh[:,np.asarray((129,358,133,362))]); return {'wholeRmseMm':whole,'noseRmseMm':nose,'scan5023RmsMm':scan_rms(mesh,scans,sf),'refRatioApePercent':ape(r,ref_ratio),'baryRefApePercent':ape(r,t_ratio)}
 bm,cm=metrics(base),metrics(cand); comp={k:bootstrap(cm[k],bm[k],SEED+i) for i,k in enumerate(bm)}
 retained=sum(count_flips(cand[i],base[i],faces) for i in range(len(base)))
 if retained or base_flips: raise RuntimeError(f'W103 flips base={base_flips}, candidate={retained}')
 result={'status':'COMPLETE','experiment':'agent2_w103_locked_rdf11_nonnasal_mean','subjects':len(sids),'seed':SEED,
  'gpu':{'name':torch.cuda.get_device_name(0),'vramGiB':torch.cuda.get_device_properties(0).total_memory/1024**3},
  'checkpointSha256':ckpt_hash,'w3TrainCacheSha256':w3_hash,'topology':topology,'noseVerticesForcedZero':int(nose_mask.sum()),
  'baselineMetrics':{k:float(v.mean()) for k,v in bm.items()},'candidateMetrics':{k:float(v.mean()) for k,v in cm.items()},
  'comparisons':comp,'baseFlips':int(base_flips),'retainedFlips':int(retained),
  'perSubject':[{'subject':int(sids[i]),**{k:{'baseline':float(bm[k][i]),'candidate':float(cm[k][i]),'delta':float(cm[k][i]-bm[k][i])} for k in bm}} for i in range(len(sids))],
  'runtimeSec':round(time.monotonic()-t0,2),'claimBoundary':'Single frozen RDF-11 check only. No sealed external vault opened; no external or production claim.'}
 ART.mkdir(parents=True,exist_ok=True); tmp=OUT.with_suffix('.json.tmp'); tmp.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8'); tmp.replace(OUT)
 print(json.dumps({k:result[k] for k in ('status','baselineMetrics','candidateMetrics','comparisons','baseFlips','retainedFlips','runtimeSec')},indent=2),flush=True)

if __name__=='__main__': main()
