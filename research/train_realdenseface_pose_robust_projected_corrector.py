from __future__ import annotations
import json, os, random
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
import experiment_normal_guided_local_alar_correction as alar
from dense_ply_io import write_ply
from train_realdenseface_projected_vertex_feature_corrector import (
 DATA,OUT_DIR,CORRESPONDENCES,TARGETS_PATH,FS_PATH,BASE_REPORT,SCALE_MM,SEED,
 VertexViewCorrector,load_records,mesh_metrics,balanced_score,bootstrap)
from train_realdenseface_topology_regularized_corrector import geometry_regularizers
from train_realdenseface_generic_dinov2_camera_normal_predictor import FEATURES

CHECKPOINT=OUT_DIR/'pose-robust-two-view-projected-corrector-best.pt'; OUTPUT=OUT_DIR/'pose-robust-two-view-projected-corrector.json'; MESH_DIR=OUT_DIR/'pose-robust-two-view-projected-corrector-meshes'
PAIRS=[(a,b) for a in range(5) for b in range(a+1,5)]

def perturb_camera_sampling(grid,directions):
 # Per-view weak-perspective crop/pose noise: roughly 4 px translation, 2.5%
 # scale, 1.5 degree in-plane rotation and subpixel local projection noise.
 b,v,n,_=grid.shape; dev=grid.device; dtype=grid.dtype
 angle=torch.randn(b,v,device=dev,dtype=dtype)*np.deg2rad(1.5)
 scale=1+torch.randn(b,v,device=dev,dtype=dtype)*.025
 ca,sa=torch.cos(angle),torch.sin(angle)
 rot=torch.stack((ca,-sa,sa,ca),dim=-1).reshape(b,v,2,2)
 g=torch.einsum('bvij,bvnj->bvni',rot,grid)*scale[:,:,None,None]
 g=g+torch.randn_like(g)*(2*4/256)
 g=g+torch.randn_like(g)*(2*.75/256)
 d=F.normalize(directions+torch.randn_like(directions)*.015,dim=-1,eps=1e-8)
 return g,d
class PairDataset(Dataset):
 def __init__(self,records,features,indices,all_pairs=False,random_pair=False):
  self.base=__import__('train_realdenseface_projected_vertex_feature_corrector').ProjectedSubjects(records,features,indices)
  self.indices=list(indices); self.all_pairs=all_pairs; self.random_pair=random_pair
  self.items=[(i,p) for i in range(len(indices)) for p in PAIRS] if all_pairs else list(range(len(indices)))
 def __len__(self):return len(self.items)
 def __getitem__(self,i):
  if self.all_pairs: row,pair=self.items[i]
  else: row=i; pair=random.choice(PAIRS) if self.random_pair else (0,4)
  features,grid,visible,directions,position,base,target,subject=self.base[row]
  pick=list(pair)
  return features[pick],grid[pick],visible[pick],directions[pick],position,base,target,subject,int(self.indices[row]),pair

def eval_pairs(model,loader,device,records):
 model.eval(); per={}
 with torch.inference_mode():
  for batch in loader:
   f,g,v,d,pos,base,target,sids,record_ids,pair_ids=batch
   out=model(f.to(device),g.to(device),v.to(device),d.to(device),pos.to(device)).cpu().numpy()*SCALE_MM
   base=base.numpy(); target=target.numpy()
   for j,sid in enumerate(sids):
    rec=records[int(record_ids[j])]; cand=base[j]+out[j]; sid=int(sid)
    per.setdefault(sid,[]).append({'pair':(int(pair_ids[0][j]),int(pair_ids[1][j])),'candidate':cand,
      'candidateMetrics':mesh_metrics(cand,target[j],rec['reference_ratio']),
      'baselineMetrics':mesh_metrics(base[j],target[j],rec['reference_ratio'])})
 return per

def aggregate(per):
 out={}
 for sid,rows in per.items():
  out[sid]={'candidate':np.mean([x['candidate'] for x in rows],axis=0),
    'candidateMetrics':{k:float(np.mean([x['candidateMetrics'][k] for x in rows])) for k in rows[0]['candidateMetrics']},
    'baselineMetrics':rows[0]['baselineMetrics'],
    'pairMetrics':{str(x['pair']):x['candidateMetrics'] for x in rows}}
 return out

def main():
 random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED); torch.set_num_threads(4)
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 if device.type!='cuda':raise RuntimeError('CUDA required')
 records,_,_,_=load_records(); fmap=np.load(FEATURES,mmap_mode='r'); faces=np.asarray(json.loads(FS_PATH.read_text())['triangles'],int).reshape(-1,3); face_t=torch.as_tensor(faces,device=device)
 train_idx=np.array([i for i,r in enumerate(records) if r['split']=='train']); val_idx=np.array([i for i,r in enumerate(records) if r['split']=='validation'])
 fit_idx=np.array([i for i in train_idx if records[i]['subject']%5!=0]); early_idx=np.array([i for i in train_idx if records[i]['subject']%5==0])
 tr=DataLoader(PairDataset(records,fmap,fit_idx,random_pair=True),batch_size=4,shuffle=True,num_workers=0,pin_memory=True)
 er=DataLoader(PairDataset(records,fmap,early_idx,all_pairs=True),batch_size=8,shuffle=False,num_workers=0)
 vr=DataLoader(PairDataset(records,fmap,val_idx,all_pairs=True),batch_size=8,shuffle=False,num_workers=0)
 model=VertexViewCorrector().to(device); init=OUT_DIR/'projected-vertex-topology-corrector-best.pt'; model.load_state_dict(torch.load(init,map_location=device,weights_only=True))
 opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4); sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=3)
 best=float('inf'); best_ep=0; stale=0; history=[]
 for epoch in range(1,41):
  model.train(); losses=[]
  for batch in tr:
   f,g,v,d,pos,base,target,_,_,_=batch; f,g=f.to(device,non_blocking=True),g.to(device,non_blocking=True); v,d,pos=v.to(device),d.to(device),pos.to(device); base,target=base.to(device),target.to(device)
   g_aug,d_aug=perturb_camera_sampling(g,d)
   pred=model(f,g_aug,v,d_aug,pos); smooth,valid=geometry_regularizers(pred,base,face_t)
   loss=F.smooth_l1_loss(pred,(target-base)/SCALE_MM,beta=.1)+1e-4*pred.square().mean()+.25*smooth+.5*valid
   opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); losses.append(float(loss.item()))
  ep=aggregate(eval_pairs(model,er,device,records)); cr=[{'subject':s,**x['candidateMetrics']} for s,x in ep.items()]; br=[{'subject':s,**x['baselineMetrics']} for s,x in ep.items()]
  score=balanced_score(cr,br); sched.step(score); history.append({'epoch':epoch,'trainLoss':float(np.mean(losses)),'earlyBalancedRelativeScoreAcrossTenViewPairs':score})
  print(f'epoch {epoch:02d}: loss {np.mean(losses):.5f}; early balanced pair score {score:.4f}',flush=True)
  if score<best-1e-4:
   best,best_ep,stale=score,epoch,0; temp=CHECKPOINT.with_suffix('.pt.tmp'); torch.save(model.state_dict(),temp); os.replace(temp,CHECKPOINT)
  else:stale+=1
  if stale>=8:break
 model.load_state_dict(torch.load(CHECKPOINT,map_location=device,weights_only=True))
 early=aggregate(eval_pairs(model,er,device,records)); val=aggregate(eval_pairs(model,vr,device,records))
 candidates=[{'subject':s,**v['candidateMetrics']} for s,v in val.items()]; baselines=[{'subject':s,**v['baselineMetrics']} for s,v in val.items()]
 metric={}
 for key in candidates[0]:
  if key=='subject':continue
  c=np.array([x[key] for x in candidates]); b=np.array([x[key] for x in baselines]); metric[key]={'candidateMeanAcrossTenPairs':float(c.mean()),'baselineMean':float(b.mean()),'paired':bootstrap(c,b,202612400+len(metric))}
 # Score one explicitly fixed outer-view pair (0,4) on scan surfaces; no alignment through nose points.
 report=json.loads(BASE_REPORT.read_text()); rmap={int(r['subject']):r for r in report['rows']}; ids=sorted(val); target_full={int(r['subject']):r for r in json.loads(TARGETS_PATH.read_text())['datasets']['validation']['rows']}; target_map={s:target_full[s] for s in ids}; rows=[rmap[s] for s in ids]
 fs=json.loads(FS_PATH.read_text()); faces=np.asarray(fs['triangles'],int).reshape(-1,3); rf=np.load(alar.ASSETS,allow_pickle=False)['key_region_faces'].astype(int); surfaces=alar.load_surfaces(rows,target_map,faces,rf)
 base_world={int(r['subject']):np.asarray(r['faceStudioPositionsMm']).reshape(468,3) for r in rows}
 chosen={}
 for sid in ids:
  x=next(z for z in eval_pairs(model,DataLoader(PairDataset(records,fmap,[next(i for i in val_idx if records[i]['subject']==sid)],all_pairs=True),batch_size=10),device,records)[sid] if z['pair']==(0,4))
  chosen[sid]=x['candidate']
 cand_world={}
 from experiment_normal_guided_local_alar_correction import similarity_transform,ANCHORS
 for sid in ids:
  r=target_map[sid]; rot,scale,trans=similarity_transform(chosen[sid][ANCHORS],np.asarray(r['referencePointsWorld'])); cand_world[sid]=scale*chosen[sid]@rot+trans
 cs=alar.score_surfaces(rows,cand_world,faces,surfaces); bs=alar.score_surfaces(rows,base_world,faces,surfaces)
 cw=np.array([r['wholeSurface']['mean_mm'] for r in cs]); bw=np.array([r['wholeSurface']['mean_mm'] for r in bs]); cf=np.array([r['faceRegionSurface']['mean_mm'] for r in cs]); bf=np.array([r['faceRegionSurface']['mean_mm'] for r in bs])
 MESH_DIR.mkdir(parents=True,exist_ok=True)
 for sid in ids:write_ply(MESH_DIR/f'validation-{sid:03d}-views-0-4.ply',SimpleNamespace(vertices=chosen[sid]/10,triangles=faces))
 out={'method':'RealDenseFace-trained projected-vertex corrector fine-tuned with random two-view subsets, topology regularization, and camera/crop perturbation augmentation','trainSubjects':len(fit_idx),'earlyStopSubjects':len(early_idx),'validationSubjects':len(val_idx),'viewsPerInput':2,'trainingPairSampling':'uniform random one of ten view pairs per subject each epoch','cameraPerturbationAugmentation':{'perViewTranslationSigmaPixels':4,'scaleSigmaPercent':2.5,'inPlaneRotationSigmaDegrees':1.5,'localSamplingNoiseSigmaPixels':.75,'viewDirectionNoiseSigma':.015},'earlyStopAndValidation':'all ten view pairs; metrics averaged per identity before paired subject bootstrap','initialization':'topology-regularized five-view projected-vertex checkpoint','bestEpoch':best_ep,'bestEarlyBalancedPairScore':best,'selectionOnRealDenseFaceTrainingFoldOnly':True,'validationPairMetricMeans':metric,'fixedPair04SurfaceMetrics':{'wholeCandidateMeanMm':float(cw.mean()),'wholeBaselineMeanMm':float(bw.mean()),'wholePaired':bootstrap(cw,bw,202612401),'faceCandidateMeanMm':float(cf.mean()),'faceBaselineMeanMm':float(bf.mean()),'facePaired':bootstrap(cf,bf,202612402)},'validationPairPredictions':{str(s):val[s]['pairMetrics'] for s in ids},'limitations':['The 11 RealDenseFace identities have already been repeatedly evaluated; exploratory, not a fresh final test.','Two-view and camera-perturbation training do not establish cross-domain transfer.','FaceStudio camera projection is still derived from landmarks and calibration, not directly observed depth.']}
 OUTPUT.write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps({k:v for k,v in out.items() if k!='validationPairPredictions'},indent=2))
if __name__=='__main__':main()

