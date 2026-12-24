"""Nested robust ridge for the RealDenseFace log-ratio correction."""
from __future__ import annotations
import hashlib,json,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"research"));DATA=ROOT/"research-data"
from train_realdenseface_topology_regularized_corrector import SCALE_MM,load_records
from train_global_image_shape_corrector import GlobalFeatureCorrector
from train_realdenseface_generic_dinov2_camera_normal_predictor import FEATURES
from train_realdenseface_alar_ridge import features,fold
MODEL_OUT=DATA/"realdenseface-huber-ratio-ridge.json";REPORT=DATA/"realdenseface-huber-ratio-ridge-cv.json"
ALPHAS=(10.,100.,1000.,10000.);DELTAS=(.0025,.005,.01,.02,.04)
def huber_fit(x,y,alpha,delta,iterations=6):
 base=np.ones(len(y))/len(y);mx=np.average(x,axis=0,weights=base);sx=np.sqrt(np.average((x-mx)**2,axis=0,weights=base));sx[sx<1e-5]=1.;z=(x-mx)/sx;my=float(np.average(y,weights=base));robust=np.ones(len(y));coef=np.zeros(z.shape[1])
 for _ in range(iterations):
  w=base*robust;root=np.sqrt(w);yw=(y-my)*root;zw=z*root[:,None];coef=zw.T@np.linalg.solve(zw@zw.T+alpha*np.eye(len(y)),yw)
  residual=y-(my+z@coef);robust=np.minimum(1.,delta/np.maximum(np.abs(residual),1e-8))
 return mx,sx,my,coef
def predict(m,x):return m[2]+((x-m[0])/m[1])@m[3]
def main():
 torch.set_num_threads(4);device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
 if device.type!="cuda":raise RuntimeError("CUDA required")
 records,_,_,_=load_records();maps=np.load(FEATURES,mmap_mode="r");surface=GlobalFeatureCorrector().to(device).eval()
 surface.load_state_dict(torch.load(DATA/"skullptor-normal-estimator"/"global-image-surface-shape-weight0p05-best.pt",map_location=device,weights_only=True))
 xs=[];targets=[];subjects=[];baselines=[];truths=[]
 with torch.inference_mode():
  for r in records:
   if r["split"]!="train":continue
   fi=r["feature_indices"];pair=np.stack((maps[int(fi[0])],maps[int(fi[4])])).astype(np.float32,copy=False);x=features(pair)
   base=np.asarray(r["base_mm"],dtype=np.float64);center=(base[129]+base[358]+base[133]+base[362])/4;pos=((base-center)/SCALE_MM).astype(np.float32)
   base=base+surface(torch.from_numpy(pair)[None].to(device),torch.from_numpy(pos)[None].to(device))[0].cpu().numpy()*SCALE_MM
   target=np.asarray(r["target_mm"],dtype=np.float64);iod=lambda z:np.linalg.norm((z[33]+z[133])/2-(z[362]+z[263])/2)
   rb=np.linalg.norm(base[129]-base[358])/iod(base);rt=np.linalg.norm(target[129]-target[358])/iod(target)
   xs.append(x);targets.append(np.log(rt/rb));subjects.append(int(r["subject"]));baselines.append(rb);truths.append(rt)
 x=np.asarray(xs);y=np.asarray(targets);subjects=np.asarray(subjects);base=np.asarray(baselines);truth=np.asarray(truths)
 outer=np.asarray([fold(int(s),5,"huber-ratio-outer") for s in subjects]);oof=np.zeros(len(y));selected=[]
 for k in range(5):
  tr=np.flatnonzero(outer!=k);te=np.flatnonzero(outer==k);inner=np.asarray([fold(int(subjects[i]),4,f"huber-ratio-inner-{k}") for i in tr]);scores=[]
  for alpha in ALPHAS:
   for delta in DELTAS:
    pred=np.zeros(len(tr))
    for j in range(4):
     fit=tr[inner!=j];valid=tr[inner==j];m=huber_fit(x[fit],y[fit],alpha,delta);pred[inner==j]=predict(m,x[valid])
    score=np.mean(np.abs(base[tr]*np.exp(pred)/truth[tr]-1)*100);scores.append((float(score),alpha,delta))
  score,alpha,delta=min(scores);oof[te]=predict(huber_fit(x[tr],y[tr],alpha,delta),x[te]);selected.append((alpha,delta));print(f"fold {k+1}/5 alpha={alpha:g} huberDelta={delta:g} inner MAPE={score:.3f}%",flush=True)
 b=np.abs(base/truth-1)*100;c=np.abs(base*np.exp(oof)/truth-1)*100;diff=c-b;rng=np.random.default_rng(20311223);draw=diff[rng.integers(0,len(diff),(50000,len(diff)))].mean(1)
 final_alpha=float(np.median([z[0] for z in selected]));final_delta=float(np.median([z[1] for z in selected]));m=huber_fit(x,y,final_alpha,final_delta)
 MODEL_OUT.write_text(json.dumps({"method":"RealDenseFace Huber ridge direct log-ratio correction","trainingSubjects":len(y),"alpha":final_alpha,"huberDelta":final_delta,"featureMean":m[0].tolist(),"featureStd":m[1].tolist(),"targetMean":m[2],"coefficients":m[3].tolist(),"fieldSigmaIod":.08,"researchOnly":True},indent=2)+"\n")
 report={"subjects":len(y),"outerFoldSelections":[{"alpha":a,"huberDelta":d} for a,d in selected],"baselineRatioMapePercent":float(b.mean()),"candidateRatioMapePercent":float(c.mean()),"candidateMinusBaselineMapePercent":float(diff.mean()),"pairedSubjectBootstrap95":[float(v) for v in np.quantile(draw,[.025,.975])],"subjectsImproved":int((diff<0).sum()),"subjectsWorsened":int((diff>0).sum()),"outOfFoldRows":[{"subject":int(s),"baselineApePercent":float(a),"candidateApePercent":float(z)} for s,a,z in zip(subjects,b,c,strict=True)]}
 REPORT.write_text(json.dumps(report,indent=2)+"\n");print(json.dumps({k:v for k,v in report.items() if k!="outOfFoldRows"},indent=2))
if __name__=="__main__":main()
