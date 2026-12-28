"""W104: external zero-shot evaluation of frozen W102 correction."""
from __future__ import annotations
import hashlib,json,sys,time
from pathlib import Path
import numpy as np,torch

ROOT=Path('/content/workspace');sys.path.insert(0,str(ROOT/'research'))
ART=ROOT/'artifacts/agent2_colab_explorer';OUT=ART/'agent2_w104_external_frozen_nonnasal_mean_result.json'
W3=Path('/content/drive/MyDrive/face-studio-colab/data/agent2_wave3_shading_residual_cgf_oof_predictions.npz')
SEED=20261304

def main():
 t0=time.monotonic()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('W104 requires Colab Pro NVIDIA L4')
 from build_cgf_geometric_cache import RIGID_UPPER_FACE,compute_vertex_normals
 from cgf_net import (AsymmetricRayNullspaceGateV11,BarycentricAnthropometricReadout,CGFNetV8Refiner,
  CounterfactualUtilityEncoder,DiffAnisoCounterfactualFusionV5,LtsBest3of5GateV91,PnCurvedAnthropometricReadout,
  WildPhysicalExpertV11_1,build_fiber_bundle_masks,compute_harmonic_coupling_Hsr,LM_ALA_L,LM_ALA_R,LM_TIP)
 from run_cgf_phase1_stage1_ablation import DEVICE,mesh_ratio,whole_rmse_mm
 from run_cgf_v10_phase1_v91 import resolve_cache
 from run_cgf_v10_phase4_blind_vault import chamfer_pct_roi
 from run_cgf_v11_1_dev import predict_v11_1
 from run_cgf_v5_1_paper_lock import build_2ring_mask
 from agent2_wave3_shading_residual_oof_l4 import ape,bootstrap,ratio,screened_operator
 from agent2_w98_photometric_feature_derangement_null import guard_proposal,load_faces
 geo_path=resolve_cache('research-data/cgf-geometric-cache.npz','cgf-geometric-cache.npz')
 vault_path=resolve_cache('artifacts/v10_campaign/sealed_blind_vault.npz','sealed_blind_vault.npz')
 ckpt_path=resolve_cache('artifacts/cgf_v11_2_checkpoints/CGF-v11.2-Full.pt','CGF-v11.2-Full.pt')
 for p in (W3,geo_path,vault_path,ckpt_path):
  if not p.is_file():raise FileNotFoundError(p)
 hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (W3,geo_path,vault_path,ckpt_path)}
 d=np.load(geo_path,allow_pickle=False);vz=np.load(vault_path,allow_pickle=True);ck=torch.load(ckpt_path,map_location=DEVICE,weights_only=False)
 with np.load(W3,allow_pickle=False) as z:ids=z['subject'].astype(int);raw=z['raw'].astype(np.float32)
 if not np.array_equal(ids,d['tr_b_subject'].astype(int)):raise ValueError('W104 W3 train identity alignment failed')
 residual=(d['tr_b_target'].astype(np.float32)-raw).mean(axis=0)
 faces,topology=load_faces();faces_np=faces
 if not np.array_equal(faces,d['triangles'].astype(np.int64)):raise ValueError('W104 canonical topology mismatch')
 template=d['template'];normals=compute_vertex_normals(template.astype(np.float64),faces_np).astype(np.float32)
 normals_t=torch.as_tensor(normals,device=DEVICE);faces_t=torch.as_tensor(faces_np,device=DEVICE)
 L=np.asarray(d['L_cot']);L_t=torch.as_tensor(L,device=DEVICE);adj=torch.as_tensor(d['adj_1ring'],device=DEVICE)
 alpha=torch.as_tensor(d['region_alpha'],device=DEVICE);rigid=torch.as_tensor(RIGID_UPPER_FACE,device=DEVICE);labels=d['region_labels'].astype(int);nose=labels==3
 ridge,_,_=build_fiber_bundle_masks(labels,template,faces_np);H=compute_harmonic_coupling_Hsr(L,ridge);hp=ck['locked_hyperparams'];in_dim=int(d['tr_b_X'].shape[-1])
 enc=CounterfactualUtilityEncoder(in_dim,8,32).to(DEVICE);enc.load_state_dict(ck['enc']);enc.eval()
 fus=DiffAnisoCounterfactualFusionV5(468,8,L_cot=torch.as_tensor(L),vertex_normals=torch.as_tensor(normals),use_coalition=True,use_rim=True,use_neff_gate=True,use_persp_rays=True).to(DEVICE);fus.load_state_dict(ck['fus']);fus.eval()
 inv=torch.linalg.inv(torch.eye(468,device=DEVICE)+1.5*L_t.float())
 ma=torch.as_tensor(build_2ring_mask([LM_ALA_R,LM_ALA_L],faces_np),device=DEVICE).view(468,1);mt=torch.as_tensor(build_2ring_mask([LM_TIP],faces_np),device=DEVICE).view(468,1)
 S_ala=(ma*inv)*ma.T;S_tip=(mt*inv)*mt.T
 ref=CGFNetV8Refiner(torch.zeros(1404,40,device=DEVICE),torch.ones(40,device=DEVICE),normals_t,ridge,H,torch.zeros(468,3,device=DEVICE),torch.zeros(23,device=DEVICE),torch.ones(23,device=DEVICE),S_ala,S_tip,k_modes=40,in_dim=8*33+468*3+23,n_heads=3,drop_p=hp['drop_p'],shrink_tau=hp['shrink_tau']).to(DEVICE);ref.load_state_dict(ck['ref']);ref.eval()
 expert=WildPhysicalExpertV11_1(in_dim=8*33+468*3+23,k_modes=40,rank=int(hp['wild_rank']),cam_dim=8).to(DEVICE);expert.load_state_dict(ck['expert']);expert.eval()
 gate=LtsBest3of5GateV91.from_dict(ck['lts_gate']);rg=AsymmetricRayNullspaceGateV11.from_dict(ck['ray_gate'])
 bary=BarycentricAnthropometricReadout();bary.tri_ids=np.asarray(ck['bary_readout']['tri_ids'],dtype=np.int64);bary.bary=np.asarray(ck['bary_readout']['bary'],dtype=np.float32)
 pn=PnCurvedAnthropometricReadout(steps=int(ck['pn_readout']['steps']));pn.tri_lists=[np.asarray(x,dtype=np.int64) for x in ck['pn_readout']['triLists']];pn.scale_bias=float(ck['pn_readout']['scaleBias'])
 smooth=screened_operator(faces,.05);delta=torch.as_tensor(np.broadcast_to(residual[None],(1,468,3)).copy(),dtype=torch.float32,device=DEVICE)
 delta=torch.einsum('ij,njk->nik',smooth,delta);delta*=torch.clamp(.15/torch.linalg.vector_norm(delta,dim=-1,keepdim=True).clamp_min(1e-12),max=1.);delta[:,torch.as_tensor(nose,device=DEVICE),:]=0.;delta=delta[0].cpu().numpy()
 def correct(mesh):
  return guard_proposal(mesh+delta[None],mesh,faces)[0]
 def pair(name,batch,calc):
  base,_,fl,*_=predict_v11_1(enc,fus,gate,rg,ref,expert,batch,alpha,L_t,rigid,faces_t,adj,'canonical')
  cand=correct(base);bm,cm=calc(base),calc(cand)
  if fl or any(np.any(np.einsum('ij,ij->i',np.cross(base[i,faces[:,1]]-base[i,faces[:,0]],base[i,faces[:,2]]-base[i,faces[:,0]]),np.cross(cand[i,faces[:,1]]-cand[i,faces[:,0]],cand[i,faces[:,2]]-cand[i,faces[:,0]]))<=0) for i in range(len(base))):
   raise RuntimeError(f'{name} topology gate failed')
  out={}
  for j,k in enumerate(bm):out[k]={'baseline':float(np.mean(bm[k])),'candidate':float(np.mean(cm[k])),'pairedDeltaCandidateMinusBaseline':bootstrap(cm[k],bm[k],SEED+j),'perSubjectDelta':(cm[k]-bm[k]).tolist()}
  return {'subjects':len(base),'metrics':out,'baselineFlips':int(fl),'candidateFlips':0}
 mp=vz['mp_anchors'];results={}
 mf={'X':vz['mf_f20'],'X_views':vz['mf_xv'],'d_rays':vz['mf_dr'],'vis':vz['mf_vs'],'m_full':vz['mf_bm'],'m_loo':vz['mf_ml']};mft=vz['mf_tr']
 def mf_calc(mesh):
  rr=np.asarray([abs(mesh_ratio(x)/float(t)-1)*100 for x,t in zip(mesh,mft)]);br=np.abs(bary.predict_ratios(mesh)/mft-1)*100;_,pr=pn.predict_ratios(mesh,faces_np,use_bias=True);pape=np.abs(pr/mft-1)*100
  return {'refRatioMape':rr,'baryRefMape':br,'pnCurvedMape':pape}
 results['multiface_n8']=pair('multiface_n8',mf,mf_calc)
 d3x=vz['d3_xv'];d3={'X':vz['d3_f20'],'X_views':d3x,'d_rays':vz['d3_dr'],'vis':vz['d3_vs'],'m_full':vz['d3_bm'],'m_loo':np.repeat(vz['d3_bm'][:,None],d3x.shape[1],axis=1)}
 def d3_calc(mesh):return {'ratioMape':np.asarray([abs(mesh_ratio(x)/float(t)-1)*100 for x,t in zip(mesh,vz['d3_ratio'])]),'nasalSurfaceIwd':np.asarray([chamfer_pct_roi(x,vz['d3_sroi'][i],vz['d3_anc'][i],mp,faces_np) for i,x in enumerate(mesh)])}
 results['ibug3dmdlab_8scans']=pair('ibug3dmdlab_8scans',d3,d3_calc)
 psx=vz['ps_xv'];ps={'X':vz['ps_f20'],'X_views':psx,'d_rays':vz['ps_dr'],'vis':vz['ps_vs'],'m_full':vz['ps_bm'],'m_loo':np.repeat(vz['ps_bm'][:,None],psx.shape[1],axis=1)}
 results['panshot_n15']=pair('panshot_n15',ps,lambda mesh:{'ratioMape':np.asarray([abs(mesh_ratio(x)/float(t)-1)*100 for x,t in zip(mesh,vz['ps_tr'])])})
 astx=vz['ast_xv'];ast={'X':vz['ast_f20'],'X_views':astx,'d_rays':vz['ast_dr'],'vis':vz['ast_vs'],'m_full':vz['ast_bm'],'m_loo':np.repeat(vz['ast_bm'][:,None],astx.shape[1],axis=1)};agt=vz['ast_gt'];nose_idx=np.flatnonzero(nose)
 def ast_calc(mesh):return {'wholeRmseMm':np.asarray([whole_rmse_mm(x,y) for x,y in zip(mesh,agt)]),'noseRmseMm':np.asarray([np.sqrt(np.mean(np.sum((x[nose_idx]-y[nose_idx])**2,axis=1)))*10 for x,y in zip(mesh,agt)])}
 results['astFace_n96']=pair('astFace_n96',ast,ast_calc)
 result={'status':'COMPLETE','experiment':'agent2_w104_external_frozen_nonnasal_mean','gpu':{'name':torch.cuda.get_device_name(0),'vramGiB':torch.cuda.get_device_properties(0).total_memory/1024**3},'seed':SEED,'topology':topology,'noseVerticesForcedZero':int(nose.sum()),'hashes':hashes,'cohorts':results,'runtimeSec':round(time.monotonic()-t0,2),'claimBoundary':'Frozen zero-shot transfer on the listed prior project evaluation cohorts only; no production claim.'}
 ART.mkdir(parents=True,exist_ok=True);tmp=OUT.with_suffix('.json.tmp');tmp.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');tmp.replace(OUT)
 print(json.dumps({k:{m:v['baseline'] if isinstance(v,dict) else v for m,v in x['metrics'].items()} for k,x in results.items()},indent=2),flush=True)
 print(json.dumps({k:{m:v['pairedDeltaCandidateMinusBaseline']['pairedDeltaCandidateMinusRaw'] for m,v in x['metrics'].items()} for k,x in results.items()},indent=2),flush=True)

if __name__=='__main__':main()
