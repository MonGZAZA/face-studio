"""Transfer the frozen direct-ratio ridge as a symmetric alar mesh edit."""
from __future__ import annotations
import json
import argparse
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/"research-data"
MODEL=DATA/"realdenseface-direct-ratio-ridge.json"; BASE=DATA/"skullptor-normal-estimator"/"3dmdlab-global-image-surface-corrector.json"
MANIFEST=DATA/"3dmdlab-real"/"input-manifest.json"; OUTPUT=DATA/"skullptor-normal-estimator"/"3dmdlab-direct-ratio-ridge.json"
END=(129,358); ANCHORS=np.asarray((33,133,362,263,61),dtype=np.int64)
def main():
 parser=argparse.ArgumentParser();parser.add_argument("--model",type=Path,default=MODEL);parser.add_argument("--output",type=Path,default=OUTPUT);parser.add_argument("--match-training-preprocess",action="store_true");args=parser.parse_args()
 torch.set_num_threads(4); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
 if device.type!="cuda": raise RuntimeError("CUDA required")
 import timm
 model=json.loads(args.model.read_text()); base=json.loads(BASE.read_text()); manifest=json.loads(MANIFEST.read_text())
 mx,sx,my,coef=(np.asarray(model[k],dtype=np.float64) for k in ("featureMean","featureStd","targetMean","coefficients"))
 enc=timm.create_model("vit_base_patch14_dinov2.lvd142m",pretrained=True,dynamic_img_size=True,num_classes=0).to(device).eval()
 for p in enc.parameters(): p.requires_grad_(False)
 mean=torch.tensor((.485,.456,.406),device=device)[None,:,None,None]; std=torch.tensor((.229,.224,.225),device=device)[None,:,None,None]
 meshes={}; rows=[]
 with torch.inference_mode():
  for sr in manifest["rows"]:
   subject=int(sr["subject"]); ims=[]
   for ph in sr["photos"]:
    with Image.open(DATA/"3dmdlab-real"/ph["image"]) as im:
     im=im.convert("RGB")
     if args.match_training_preprocess:
      im=im.resize((256,256),Image.Resampling.BILINEAR)
     else:
      w,h=im.size; s=min(w,h); x,y=(w-s)//2,(h-s)//2
      im=im.crop((x,y,x+s,y+s)).resize((256,256),Image.Resampling.LANCZOS)
     ims.append(torch.from_numpy(np.asarray(im,dtype=np.float32)/255.).permute(2,0,1))
   rgb=F.interpolate(torch.stack(ims).to(device),size=(252,252),mode="bicubic",align_corners=False)
   tok=enc.forward_features((rgb-mean)/std); per=tok[:,1:,:].mean(dim=1).cpu().numpy(); feat=np.r_[per.mean(0),per.max(0)]
   log_gain=float((my+((feat-mx)/sx)@coef).ravel()[0]); gain=float(np.exp(log_gain))
   src=base["predictedMeshes"][str(subject)]; original=np.asarray(src["baselineCm"],dtype=np.float64).reshape(468,3)
   surface=np.asarray(src["refinedCm"],dtype=np.float64).reshape(468,3)*10; faces=np.asarray(src["faces"],dtype=np.int64).reshape(-1,3)
   center=(surface[129]+surface[358])/2; iod=np.linalg.norm((surface[33]+surface[133])/2-(surface[362]+surface[263])/2)
   sigma=float(model["fieldSigmaIod"])*iod; corrected=surface.copy()
   for v in END:
    delta=(gain-1)*(surface[v]-center); dist=np.linalg.norm(surface-surface[v],axis=1); weight=np.exp(-.5*(dist/sigma)**2); weight[ANCHORS]=0; weight[v]=1
    corrected+=weight[:,None]*delta[None,:]
   meshes[str(subject)]={"baselineCm":original.tolist(),"refinedCm":(corrected/10).tolist(),"faces":faces.tolist(),
    "views":src.get("views",[]),"inputSupport":src.get("inputSupport",{}),"predictedLogRatioGain":log_gain,
    "fieldAudit":{"sigmaMm":sigma,"maxDisplacementMm":float(np.linalg.norm(corrected-surface,axis=1).max())}}
   rows.extend({"subject":subject,"captureKey":s["capture_key"]} for s in sr["reference_scans"])
 result={"method":model.get("method","RealDenseFace direct log-ratio ridge")+" with symmetric alar mesh edit","trainingSubjects":232,"matchedTrainingPreprocess":args.match_training_preprocess,
  "externalCohort":"iBUG 3dMDLab four subjects, eight scans","scanUse":"excluded from inference and model selection; used only by separate scorer",
  "rows":rows,"predictedMeshes":meshes}
 args.output.write_text(json.dumps(result,indent=2)+"\n"); print(json.dumps({"output":str(args.output),"subjects":len(meshes),"scans":len(rows)},indent=2))
if __name__=="__main__": main()
