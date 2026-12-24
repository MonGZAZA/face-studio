"""Nested subject-held-out ridge correction of alar endpoints from scan residuals."""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"research"))
from train_realdenseface_topology_regularized_corrector import SCALE_MM, load_records
from train_global_image_shape_corrector import GlobalFeatureCorrector
from train_realdenseface_generic_dinov2_camera_normal_predictor import FEATURES

DATA=ROOT/"research-data"; CHECKPOINT=DATA/"skullptor-normal-estimator"/"global-image-surface-shape-weight0p05-best.pt"
OUT=DATA/"realdenseface-alar-ridge.json"; REPORT=DATA/"realdenseface-alar-ridge-cv.json"
RATIO_OUT=DATA/"realdenseface-direct-ratio-ridge.json"
IDS=np.asarray((33,133,362,263,129,358),dtype=np.int64); END=np.asarray((129,358),dtype=np.int64)
ALPHAS=(.1,1.,10.,100.,1000.)
def fold(subject, count, namespace):
 return int(hashlib.sha256(f"{namespace}:{subject}".encode()).hexdigest()[:12],16)%count
def features(maps):
 p=np.asarray(maps,dtype=np.float64).mean(axis=(-1,-2)); return np.r_[p.mean(axis=0),p.max(axis=0)]
def fit(x,y,alpha):
 mx=x.mean(0); sx=x.std(0); sx[sx<1e-5]=1.; my=y.mean(0); z=(x-mx)/sx
 kernel=z@z.T; coef=z.T@np.linalg.solve(kernel+alpha*np.eye(len(z)),y-my)
 return mx,sx,my,coef
def pred(m,x): return m[2]+((x-m[0])/m[1])@m[3]
def metric(base,target,delta):
 candidate=base.copy(); candidate[END]+=delta
 eye=np.linalg.norm((candidate[33]+candidate[133])/2-(candidate[362]+candidate[263])/2)
 truth_eye=np.linalg.norm((target[33]+target[133])/2-(target[362]+target[263])/2)
 ratio=np.linalg.norm(candidate[129]-candidate[358])/eye
 truth=np.linalg.norm(target[129]-target[358])/truth_eye
 endpoint=np.linalg.norm(candidate[END]-target[END],axis=1).mean()/truth_eye*100
 return ratio,truth,endpoint
def main():
 torch.set_num_threads(4); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
 if device.type!="cuda": raise RuntimeError("CUDA required for frozen DINO surface correction")
 records,_,_,_=load_records(); feature_maps=np.load(FEATURES,mmap_mode="r")
 model=GlobalFeatureCorrector().to(device).eval(); model.load_state_dict(torch.load(CHECKPOINT,map_location=device,weights_only=True))
 data=[]; torch.set_grad_enabled(False)
 for r in records:
  if r["split"]!="train": continue
  fi=r["feature_indices"]
  maps=np.stack((feature_maps[int(fi[0])],feature_maps[int(fi[4])])).astype(np.float32,copy=False)
  base=np.asarray(r["base_mm"],dtype=np.float64); center=(base[129]+base[358]+base[133]+base[362])/4
  position=((base-center)/SCALE_MM).astype(np.float32)
  corrected=base+model(torch.from_numpy(maps)[None].to(device),torch.from_numpy(position)[None].to(device))[0].cpu().numpy()*SCALE_MM
  target=np.asarray(r["target_mm"],dtype=np.float64)
  iod=np.linalg.norm((corrected[33]+corrected[133])/2-(corrected[362]+corrected[263])/2)
  data.append((int(r["subject"]),features(maps),corrected,target,(target[END]-corrected[END])/iod,float(r["reference_ratio"])))
 x=np.asarray([a[1] for a in data]); y=np.asarray([a[4].reshape(6) for a in data]); subjects=np.asarray([a[0] for a in data])
 outer=np.asarray([fold(int(s),5,"alar-ridge-outer-v1") for s in subjects]); oof=np.zeros_like(y); selected=[]; alpha_grid=[]
 for k in range(5):
  tr=np.flatnonzero(outer!=k); te=np.flatnonzero(outer==k); inner=np.asarray([fold(int(subjects[i]),4,f"alar-ridge-inner-{k}") for i in tr]); scores=[]
  for alpha in ALPHAS:
   p=np.zeros((len(tr),6))
   for j in range(4):
    a=fit(x[tr[inner!=j]],y[tr[inner!=j]],alpha); p[inner==j]=pred(a,x[tr[inner==j]])
   scores.append((np.mean(np.linalg.norm(p.reshape(-1,2,3)-y[tr].reshape(-1,2,3),axis=2)),alpha))
  score,alpha=min(scores); oof[te]=pred(fit(x[tr],y[tr],alpha),x[te]); selected.append(float(alpha)); alpha_grid.append(float(score))
  print(f"fold {k+1}/5 alpha={alpha:g}; endpoint residual score={score:.5f}",flush=True)
 results=[]
 for i,a in enumerate(data):
  iod=np.linalg.norm((a[2][33]+a[2][133])/2-(a[2][362]+a[2][263])/2); delta=oof[i].reshape(2,3)*iod
  rb,rt,eb=metric(a[2],a[3],np.zeros((2,3))); rc,_,ec=metric(a[2],a[3],delta)
  results.append({"subject":a[0],"baselineRatio":rb,"referenceRatio":rt,"candidateRatio":rc,
    "baselineApePercent":abs(rb/rt-1)*100,"candidateApePercent":abs(rc/rt-1)*100,
    "baselineAlarEndpointErrorPercentIod":eb,"candidateAlarEndpointErrorPercentIod":ec})
 final=fit(x,y,float(np.median(selected)))
 OUT.write_text(json.dumps({"method":"RealDenseFace dense-scan-supervised alar endpoint residual ridge","trainingSubjects":len(data),
  "target":"normalized local residuals at MediaPipe alar vertices 129 and 358; eye-center IOD normalization","alpha":float(np.median(selected)),
  "featureMean":final[0].tolist(),"featureStd":final[1].tolist(),"targetMean":final[2].tolist(),"coefficients":final[3].tolist(),"fieldSigmaIod":.08,"researchOnly":True},indent=2)+"\n")
 report={"outerFoldAlphas":selected,"outerFoldInnerScores":alpha_grid,"subjects":len(data),"oofRows":results,
  "baselineRatioMapePercent":float(np.mean([q["baselineApePercent"] for q in results])),
  "candidateRatioMapePercent":float(np.mean([q["candidateApePercent"] for q in results])),
  "baselineAlarEndpointErrorPercentIod":float(np.mean([q["baselineAlarEndpointErrorPercentIod"] for q in results])),
  "candidateAlarEndpointErrorPercentIod":float(np.mean([q["candidateAlarEndpointErrorPercentIod"] for q in results]))}
 # Directly predict one log-ratio correction instead of six endpoint coordinates.
 ratio_targets=[]
 for a in data:
  base_ratio=np.linalg.norm(a[2][129]-a[2][358])/np.linalg.norm((a[2][33]+a[2][133])/2-(a[2][362]+a[2][263])/2)
  target_eye=np.linalg.norm((a[3][33]+a[3][133])/2-(a[3][362]+a[3][263])/2)
  target_ratio=np.linalg.norm(a[3][129]-a[3][358])/target_eye
  ratio_targets.append(np.log(target_ratio/base_ratio))
 yr=np.asarray(ratio_targets)[:,None]; oof_ratio=np.zeros(len(data)); ratio_alphas=[]
 for k in range(5):
  tr=np.flatnonzero(outer!=k); te=np.flatnonzero(outer==k); inner=np.asarray([fold(int(subjects[i]),4,f"direct-ratio-inner-{k}") for i in tr]); scores=[]
  for alpha in ALPHAS:
   p=np.zeros(len(tr))
   for j in range(4):
    m=fit(x[tr[inner!=j]],yr[tr[inner!=j]],alpha); p[inner==j]=pred(m,x[tr[inner==j]]).ravel()
   baseline_ratios=[]
   for i in tr:
    b=data[i][2]; baseline_ratios.append(np.linalg.norm(b[129]-b[358])/np.linalg.norm((b[33]+b[133])/2-(b[362]+b[263])/2))
   truth_ratios=np.asarray([np.linalg.norm(data[i][3][129]-data[i][3][358])/np.linalg.norm((data[i][3][33]+data[i][3][133])/2-(data[i][3][362]+data[i][3][263])/2) for i in tr]); scores.append((np.mean(np.abs(np.asarray(baseline_ratios)*np.exp(p)/truth_ratios-1)),alpha))
  score,alpha=min(scores); oof_ratio[te]=pred(fit(x[tr],yr[tr],alpha),x[te]).ravel(); ratio_alphas.append(float(alpha))
 ratio_base=[]
 for a in data:
  b=a[2]; ratio_base.append(np.linalg.norm(b[129]-b[358])/np.linalg.norm((b[33]+b[133])/2-(b[362]+b[263])/2))
 ratio_base=np.asarray(ratio_base); ratio_truth=np.asarray([np.linalg.norm(a[3][129]-a[3][358])/np.linalg.norm((a[3][33]+a[3][133])/2-(a[3][362]+a[3][263])/2) for a in data]); ratio_candidate=ratio_base*np.exp(oof_ratio)
 delta=np.abs(ratio_candidate/ratio_truth-1)*100-np.abs(ratio_base/ratio_truth-1)*100
 rng=np.random.default_rng(20261222); draws=delta[rng.integers(0,len(delta),size=(50000,len(delta)))].mean(1)
 ratio_fit=fit(x,yr,float(np.median(ratio_alphas)))
 RATIO_OUT.write_text(json.dumps({"method":"RealDenseFace scan-supervised direct log-ratio ridge","trainingSubjects":len(data),"alpha":float(np.median(ratio_alphas)),
  "featureMean":ratio_fit[0].tolist(),"featureStd":ratio_fit[1].tolist(),"targetMean":ratio_fit[2].tolist(),"coefficients":ratio_fit[3].tolist(),
  "fieldSigmaIod":.08,"researchOnly":True},indent=2)+"\n")
 report["directRatioModel"]={"outerFoldAlphas":ratio_alphas,"baselineRatioMapePercent":float(np.mean(np.abs(ratio_base/ratio_truth-1)*100)),
  "candidateRatioMapePercent":float(np.mean(np.abs(ratio_candidate/ratio_truth-1)*100)),
  "candidateMinusBaselineMapePercent":float(delta.mean()),"pairedSubjectBootstrap95":[float(v) for v in np.quantile(draws,[.025,.975])],
  "subjectsImproved":int((delta<0).sum()),"subjectsWorsened":int((delta>0).sum())}
 REPORT.write_text(json.dumps(report,indent=2)+"\n"); print(json.dumps({k:v for k,v in report.items() if k!="oofRows"},indent=2))
if __name__=="__main__": main()
