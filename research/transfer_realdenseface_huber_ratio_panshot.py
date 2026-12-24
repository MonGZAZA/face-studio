"""Frozen RealDenseFace Huber ratio model on Pan Shot mobile photo subjects."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/"research-data";CAPTURE=DATA/"pan-shot-final"
MODEL=DATA/"realdenseface-huber-ratio-ridge.json";RESULTS=CAPTURE/"ratio-results.json";BASE=CAPTURE/"face-studio-production-crop-model.json"
OUT=DATA/"pan-shot-final"/"realdenseface-huber-ratio-transfer.json"
def bootstrap_delta(d,seed):
 rng=np.random.default_rng(seed);z=d[rng.integers(0,len(d),(50000,len(d)))].mean(axis=1)
 return [float(v) for v in np.quantile(z,[.025,.975])]
def main():
 torch.set_num_threads(4);device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
 if device.type!="cuda":raise RuntimeError("CUDA required")
 import timm
 model=json.loads(MODEL.read_text());manifest=json.loads((CAPTURE/"input-manifest.json").read_text());refs=json.loads(RESULTS.read_text())["subjects"]
 mx,sx,my,coef=(np.asarray(model[k],dtype=np.float64) for k in ("featureMean","featureStd","targetMean","coefficients"))
 baseline_rows={int(r["subject"]):r for r in json.loads(BASE.read_text())["rows"]}
 enc=timm.create_model("vit_base_patch14_dinov2.lvd142m",pretrained=True,dynamic_img_size=True,num_classes=0).to(device).eval()
 for p in enc.parameters():p.requires_grad_(False)
 mean=torch.tensor((.485,.456,.406),device=device)[None,:,None,None];std=torch.tensor((.229,.224,.225),device=device)[None,:,None,None]
 rows=[]
 with torch.inference_mode():
  for sr in manifest["rows"]:
   sid=int(sr["subject"])
   if "ratio" not in refs[str(sid)].get("reference",{}):continue
   photos=sr["photos"]; selected=sorted(range(len(photos)),key=lambda i:abs(abs(float(photos[i]["angle_degrees"]))-45))[:2]
   selected=sorted(selected,key=lambda i:float(photos[i]["angle_degrees"]))
   ims=[]
   for i in selected:
    with Image.open(CAPTURE/"captures"/str(sid)/f"{i}.png") as im:
     im=im.convert("RGB").resize((256,256),Image.Resampling.BILINEAR)
     ims.append(torch.from_numpy(np.asarray(im,dtype=np.float32)/255.).permute(2,0,1))
   rgb=F.interpolate(torch.stack(ims).to(device),size=(252,252),mode="bicubic",align_corners=False)
   tok=enc.forward_features((rgb-mean)/std);per=tok[:,1:,:].mean(dim=1).cpu().numpy().astype(np.float64)
   feat=np.r_[per.mean(0),per.max(0)];log_gain=float((my+((feat-mx)/sx)@coef).ravel()[0])
   baseline=float(refs[str(sid)]["predictions"]["Original Face Studio"]);truth=float(refs[str(sid)]["reference"]["ratio"]);iv=refs[str(sid)]["reference"]["ratio_interval"]
   candidate=baseline*float(np.exp(log_gain));lo,hi=map(float,iv)
   rows.append({"subject":sid,"selectedAnglesDegrees":[float(photos[i]["angle_degrees"]) for i in selected],"baselineRatio":baseline,"candidateLogGain":log_gain,"candidateRatio":candidate,"referenceRatio":truth,"referenceInterval":iv,"baselineApePercent":abs(baseline/truth-1)*100,"candidateApePercent":abs(candidate/truth-1)*100,
     "baselineDistanceToReferenceIntervalPercent":max(lo-baseline,0.,baseline-hi)/truth*100,"candidateDistanceToReferenceIntervalPercent":max(lo-candidate,0.,candidate-hi)/truth*100})
 baseline=np.asarray([r["baselineApePercent"] for r in rows]);candidate=np.asarray([r["candidateApePercent"] for r in rows]);d=candidate-baseline
 output={"method":"frozen RealDenseFace Huber direct-ratio model on Pan Shot views nearest +45/-45 degrees","trainingSubjects":232,"externalPhoneSubjects":len(rows),"targetReference":"Pan Shot Kinect-derived triangulated alar/inner-eye ratio; reference intervals are broad and not metric-scan truth","rows":rows,
  "summary":{"baselineMapePercent":float(baseline.mean()),"candidateMapePercent":float(candidate.mean()),"candidateMinusBaselineMapePercent":float(d.mean()),"pairedSubjectBootstrap95":bootstrap_delta(d,20311226),"subjectsImproved":int((d<0).sum()),"subjectsWorsened":int((d>0).sum()),"baselineMeanDistanceToReferenceIntervalPercent":float(np.mean([r["baselineDistanceToReferenceIntervalPercent"] for r in rows])),"candidateMeanDistanceToReferenceIntervalPercent":float(np.mean([r["candidateDistanceToReferenceIntervalPercent"] for r in rows]))}}
 OUT.write_text(json.dumps(output,indent=2)+"\n");print(json.dumps({"output":str(OUT),"summary":output["summary"]},indent=2))
if __name__=="__main__":main()
