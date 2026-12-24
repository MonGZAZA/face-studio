"""Frozen RealDenseFace alar correction evaluated on independent 3dMDLab scans."""
from __future__ import annotations
import json
import argparse
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/"research-data"
MODEL=DATA/"realdenseface-alar-ridge.json"
BASE=DATA/"skullptor-normal-estimator"/"3dmdlab-global-image-surface-corrector.json"
MANIFEST=DATA/"3dmdlab-real"/"input-manifest.json"
OUTPUT=DATA/"skullptor-normal-estimator"/"3dmdlab-realdenseface-alar-ridge.json"
END=(129,358); ANCHORS=np.asarray((33,133,362,263,61),dtype=np.int64)
def main():
 parser=argparse.ArgumentParser();parser.add_argument("--match-training-preprocess",action="store_true");args=parser.parse_args()
 torch.set_num_threads(4); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
 if device.type!="cuda": raise RuntimeError("CUDA required")
 import timm
 # Keep the large frozen encoder on GPU during construction so PyTorch does
 # not need a second full model allocation in the constrained host pagefile.
 torch.set_default_device(device)
 fit=json.loads(MODEL.read_text()); base=json.loads(BASE.read_text()); manifest=json.loads(MANIFEST.read_text())
 mx,sx,my,coef=(np.asarray(fit[k],dtype=np.float64) for k in ("featureMean","featureStd","targetMean","coefficients"))
 enc=timm.create_model("vit_base_patch14_dinov2.lvd142m",pretrained=True,dynamic_img_size=True,num_classes=0).to(device).eval()
 for p in enc.parameters(): p.requires_grad_(False)
 mean=torch.tensor((.485,.456,.406),device=device)[None,:,None,None]; std=torch.tensor((.229,.224,.225),device=device)[None,:,None,None]
 meshes={}; rows=[]
 with torch.inference_mode():
  for sr in manifest["rows"]:
   subject=int(sr["subject"]); images=[]
   for photo in sr["photos"]:
    with Image.open(DATA/"3dmdlab-real"/photo["image"]) as im:
     im=im.convert("RGB")
     if args.match_training_preprocess:
      im=im.resize((256,256),Image.Resampling.BILINEAR)
     else:
      w,h=im.size; side=min(w,h); x0,y0=(w-side)//2,(h-side)//2
      im=im.crop((x0,y0,x0+side,y0+side)).resize((256,256),Image.Resampling.LANCZOS)
     images.append(torch.from_numpy(np.asarray(im,dtype=np.float32)/255.).permute(2,0,1))
   rgb=F.interpolate(torch.stack(images).to(device),size=(252,252),mode="bicubic",align_corners=False)
   tokens=enc.forward_features((rgb-mean)/std); per=tokens[:,1:,:].mean(dim=1).cpu().numpy(); x=np.r_[per.mean(0),per.max(0)]
   y=my+((x-mx)/sx)@coef; src=base["predictedMeshes"][str(subject)]
   baseline=np.asarray(src["baselineCm"],dtype=np.float64).reshape(468,3); surface=np.asarray(src["refinedCm"],dtype=np.float64).reshape(468,3)*10
   faces=np.asarray(src["faces"],dtype=np.int64).reshape(-1,3)
   iod=np.linalg.norm((surface[33]+surface[133])/2-(surface[362]+surface[263])/2); delta=y.reshape(2,3)*iod
   corrected=surface.copy(); sigma=float(fit["fieldSigmaIod"])*iod
   for vertex,d in zip(END,delta,strict=True):
    dist=np.linalg.norm(surface-surface[vertex],axis=1); weight=np.exp(-.5*(dist/sigma)**2); weight[ANCHORS]=0; weight[vertex]=1
    corrected+=weight[:,None]*d[None,:]
   meshes[str(subject)]={"baselineCm":baseline.tolist(),"refinedCm":(corrected/10).tolist(),"faces":faces.tolist(),
    "views":src.get("views",[]),"inputSupport":src.get("inputSupport",{}),"predictedAlarResidualMm":delta.tolist(),
    "fieldAudit":{"sigmaMm":sigma,"maxDisplacementMm":float(np.linalg.norm(corrected-surface,axis=1).max())}}
   rows.extend({"subject":subject,"captureKey":scan["capture_key"]} for scan in sr["reference_scans"])
 result={"method":"frozen RealDenseFace dense-scan-supervised alar endpoint ridge","trainingSubjects":232,
  "externalCohort":"iBUG 3dMDLab four subjects, eight scans","scanUse":"scans excluded from inference and selection; used only by scorer for alignment and metric evaluation",
  "fieldSigmaIod":float(fit["fieldSigmaIod"]),"matchedTrainingPreprocess":args.match_training_preprocess,"rows":rows,"predictedMeshes":meshes}
 OUTPUT.write_text(json.dumps(result,indent=2)+"\n"); print(json.dumps({"output":str(OUTPUT),"subjects":len(meshes),"scans":len(rows)},indent=2))
if __name__=="__main__": main()
