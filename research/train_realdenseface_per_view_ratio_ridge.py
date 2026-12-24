"""Identity-held-out ratio ridge trained on individual views, pooled per subject."""
from __future__ import annotations
import hashlib,json,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"research"));DATA=ROOT/"research-data"
from train_realdenseface_topology_regularized_corrector import SCALE_MM,load_records
from train_global_image_shape_corrector import GlobalFeatureCorrector
from train_realdenseface_generic_dinov2_camera_normal_predictor import FEATURES
MODEL_OUT=DATA/"realdenseface-per-view-ratio-ridge.json";REPORT=DATA/"realdenseface-per-view-ratio-ridge-cv.json"
ALPHAS=(.1,1.,10.,100.,1000.,10000.)
def fold(s,n,ns):return int(hashlib.sha256(f"{ns}:{s}".encode()).hexdigest()[:12],16)%n
def weighted_fit(x,y,groups,alpha):
 weights=np.zeros(len(x)); ug,inv=np.unique(groups,return_inverse=True); counts=np.bincount(inv)
 weights=1./(len(ug)*counts[inv]); mx=np.average(x,axis=0,weights=weights);var=np.average((x-mx)**2,axis=0,weights=weights);sx=np.sqrt(var);sx[sx<1e-5]=1.
 my=np.average(y,axis=0,weights=weights);z=(x-mx)/sx;zw=z*np.sqrt(weights[:,None]);yw=(y-my)*np.sqrt(weights[:,None])
 coef=zw.T@np.linalg.solve(zw@zw.T+alpha*np.eye(len(x)),yw)
 return mx,sx,my,coef
def predict(m,x):return m[2]+((x-m[0])/m[1])@m[3]
def subject_predictions(m,x,ids,subjects):
 raw=predict(m,x);return np.asarray([raw[ids==s].mean() for s in subjects])
def mape(pred,base,truth):return np.abs(base*np.exp(pred)/truth-1)*100
def main():
 torch.set_num_threads(4);device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
 if device.type!="cuda":raise RuntimeError("CUDA required")
 records,_,_,_=load_records();maps=np.load(FEATURES,mmap_mode="r")
 corrector=GlobalFeatureCorrector().to(device).eval();corrector.load_state_dict(torch.load(DATA/"skullptor-normal-estimator"/"global-image-surface-shape-weight0p05-best.pt",map_location=device,weights_only=True))
 xs=[];ys=[];ids=[];subjects=[];base_ratios=[];truth_ratios=[]
 with torch.inference_mode():
  for r in records:
   if r["split"]!="train":continue
   fi=r["feature_indices"]
   base=np.asarray(r["base_mm"],dtype=np.float64); center=(base[129]+base[358]+base[133]+base[362])/4;pos=((base-center)/SCALE_MM).astype(np.float32)
   # The base is generated with the same frontal/profile view pair as the endpoint study.
   pair=np.stack((maps[int(fi[0])],maps[int(fi[4])])).astype(np.float32,copy=False)
   corrected=base+corrector(torch.from_numpy(pair)[None].to(device),torch.from_numpy(pos)[None].to(device))[0].cpu().numpy()*SCALE_MM
   iod=np.linalg.norm((corrected[33]+corrected[133])/2-(corrected[362]+corrected[263])/2)
   rb=np.linalg.norm(corrected[129]-corrected[358])/iod;target=np.asarray(r["target_mm"]); tiod=np.linalg.norm((target[33]+target[133])/2-(target[362]+target[263])/2)
   rt=np.linalg.norm(target[129]-target[358])/tiod; y=np.log(rt/rb); sid=int(r["subject"])
   per=np.stack([maps[int(i)].mean(axis=(-1,-2)) for i in fi]).astype(np.float64)
   xs.extend(per);ys.extend([y]*len(per));ids.extend([sid]*len(per));subjects.append(sid);base_ratios.append(rb);truth_ratios.append(rt)
   if len(subjects)%60==0:print(f"prepared {len(subjects)} identities",flush=True)
 x=np.asarray(xs);y=np.asarray(ys)[:,None];ids=np.asarray(ids);subjects=np.asarray(subjects);base_ratios=np.asarray(base_ratios);truth_ratios=np.asarray(truth_ratios)
 outer=np.asarray([fold(int(s),5,"per-view-ratio-outer") for s in subjects]);oof=np.zeros(len(subjects));oof_view=np.zeros(len(x));selected=[]
 for k in range(5):
  tr=subjects[outer!=k];te=subjects[outer==k];inner=np.asarray([fold(int(s),4,f"per-view-ratio-inner-{k}") for s in tr]);scores=[]
  for alpha in ALPHAS:
   p=np.zeros(len(tr))
   for j in range(4):
    fitids=tr[inner!=j];validids=tr[inner==j];ri=np.isin(ids,fitids);vi=np.isin(ids,validids)
    model=weighted_fit(x[ri],y[ri],ids[ri],alpha);p[inner==j]=subject_predictions(model,x[vi],ids[vi],validids)
   score=float(mape(p,base_ratios[np.isin(subjects,tr)],truth_ratios[np.isin(subjects,tr)]).mean());scores.append((score,alpha))
  score,alpha=min(scores);ri=np.isin(ids,tr);vi=np.isin(ids,te);model=weighted_fit(x[ri],y[ri],ids[ri],alpha)
  oof_view[vi]=predict(model,x[vi]).ravel();oof[outer==k]=subject_predictions(model,x[vi],ids[vi],te);selected.append(float(alpha));print(f"fold {k+1}/5 alpha={alpha:g} inner MAPE={score:.3f}%",flush=True)
 baseline=mape(np.zeros(len(subjects)),base_ratios,truth_ratios);candidate=mape(oof,base_ratios,truth_ratios);delta=candidate-baseline
 rng=np.random.default_rng(20311222);draws=delta[rng.integers(0,len(delta),size=(50000,len(delta)))].mean(1)
 view_std=np.asarray([oof_view[ids==s].std() for s in subjects]);gate_sweep=[]
 for kappa in (0.,10.,25.,50.,100.,200.,400.):
  gated=oof/(1+kappa*view_std);err=mape(gated,base_ratios,truth_ratios);gate_sweep.append({"kappa":kappa,"ratioMapePercent":float(err.mean()),"subjectsImprovedVsBase":int((err<baseline).sum())})
 best_gate=min(gate_sweep,key=lambda q:q["ratioMapePercent"])["kappa"]
 threshold_sweep=[]
 for threshold in np.r_[np.inf,np.quantile(view_std,[.5,.6,.7,.75,.8,.85,.9,.95])]:
  gated=np.where(view_std<=threshold,oof,0.);err=mape(gated,base_ratios,truth_ratios)
  threshold_sweep.append({"maxViewPredictionStd":float(threshold),"ratioMapePercent":float(err.mean()),"subjectsImprovedVsBase":int((err<baseline).sum())})
 best_threshold=min(threshold_sweep,key=lambda q:q["ratioMapePercent"])["maxViewPredictionStd"]
 final=weighted_fit(x,y,ids,float(np.median(selected)))
 MODEL_OUT.write_text(json.dumps({"method":"RealDenseFace individual-view log-ratio ridge with subject-balanced training and mean log-gain pooling","trainingSubjects":len(subjects),"viewsPerSubject":5,"alpha":float(np.median(selected)),"featureMean":final[0].tolist(),"featureStd":final[1].tolist(),"targetMean":final[2].tolist(),"coefficients":final[3].tolist(),"fieldSigmaIod":.08,"disagreementGateKappa":best_gate,"maxViewPredictionStd":best_threshold,"researchOnly":True},indent=2)+"\n")
 report={"subjects":len(subjects),"outerFoldAlphas":selected,"baselineRatioMapePercent":float(baseline.mean()),"candidateRatioMapePercent":float(candidate.mean()),"candidateMinusBaselineMapePercent":float(delta.mean()),"pairedSubjectBootstrap95":[float(z) for z in np.quantile(draws,[.025,.975])],"subjectsImproved":int((delta<0).sum()),"subjectsWorsened":int((delta>0).sum()),"disagreementGateSweep":gate_sweep,"selectedDisagreementGateKappa":best_gate,"hardDisagreementThresholdSweep":threshold_sweep,"selectedMaxViewPredictionStd":best_threshold,"outOfFoldRows":[{"subject":int(s),"baselineApePercent":float(b),"candidateApePercent":float(c),"viewPredictionStd":float(v),"predictedLogGain":float(g)} for s,b,c,v,g in zip(subjects,baseline,candidate,view_std,oof,strict=True)]}
 REPORT.write_text(json.dumps(report,indent=2)+"\n");print(json.dumps({k:v for k,v in report.items() if k!="outOfFoldRows"},indent=2))
if __name__=="__main__":main()
