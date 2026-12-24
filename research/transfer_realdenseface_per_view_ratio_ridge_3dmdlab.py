"""Apply a subject-balanced per-view ratio model to 3dMDLab images."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/"research-data"
MODEL=DATA/"realdenseface-per-view-ratio-ridge.json";BASE=DATA/"skullptor-normal-estimator"/"3dmdlab-global-image-surface-corrector.json"
MANIFEST=DATA/"3dmdlab-real"/"input-manifest.json";OUTPUT=DATA/"skullptor-normal-estimator"/"3dmdlab-per-view-ratio-ridge.json"
END=(129,358);ANCHORS=np.asarray((33,133,362,263,61),dtype=np.int64)
def main():
 torch.set_num_threads(4);device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
 if device.type!="cuda":raise RuntimeError("CUDA required")
 import timm
 model=json.loads(MODEL.read_text());base=json.loads(BASE.read_text());manifest=json.loads(MANIFEST.read_text())
 mx,sx,my,coef=(np.asarray(model[k],dtype=np.float64) for k in ("featureMean","featureStd","targetMean","coefficients"))
 enc=timm.create_model("vit_base_patch14_dinov2.lvd142m",pretrained=True,dynamic_img_size=True,num_classes=0).to(device).eval()
 for p in enc.parameters():p.requires_grad_(False)
 mean=torch.tensor((.485,.456,.406),device=device)[None,:,None,None];std=torch.tensor((.229,.224,.225),device=device)[None,:,None,None]
 meshes={};rows=[]
 with torch.inference_mode():
  for sr in manifest["rows"]:
   sid=int(sr["subject"]);ims=[]
   for ph in sr["photos"]:
    with Image.open(DATA/"3dmdlab-real"/ph["image"]) as im:
     im=im.convert("RGB").resize((256,256),Image.Resampling.BILINEAR)
     ims.append(torch.from_numpy(np.asarray(im,dtype=np.float32)/255.).permute(2,0,1))
   rgb=F.interpolate(torch.stack(ims).to(device),size=(252,252),mode="bicubic",align_corners=False)
   token=enc.forward_features((rgb-mean)/std);view=token[:,1:,:].mean(dim=1).cpu().numpy().astype(np.float64)
   per_view=(my+((view-mx)/sx)@coef).ravel();raw_log_gain=float(per_view.mean());disagreement=float(per_view.std())
   log_gain=raw_log_gain/(1+float(model.get("disagreementGateKappa",0.))*disagreement)
   if disagreement>float(model.get("maxViewPredictionStd",float("inf"))):log_gain=0.
   gain=float(np.exp(log_gain))
   src=base["predictedMeshes"][str(sid)];original=np.asarray(src["baselineCm"],dtype=np.float64).reshape(468,3);surface=np.asarray(src["refinedCm"],dtype=np.float64).reshape(468,3)*10
   faces=np.asarray(src["faces"],dtype=np.int64).reshape(-1,3);center=(surface[129]+surface[358])/2;iod=np.linalg.norm((surface[33]+surface[133])/2-(surface[362]+surface[263])/2)
   corrected=surface.copy();sigma=float(model["fieldSigmaIod"])*iod
   for vertex in END:
    delta=(gain-1)*(surface[vertex]-center);dist=np.linalg.norm(surface-surface[vertex],axis=1);weight=np.exp(-.5*(dist/sigma)**2);weight[ANCHORS]=0;weight[vertex]=1;corrected+=weight[:,None]*delta[None,:]
   meshes[str(sid)]={"baselineCm":original.tolist(),"refinedCm":(corrected/10).tolist(),"faces":faces.tolist(),"views":src.get("views",[]),"inputSupport":src.get("inputSupport",{}),"predictedLogRatioGain":log_gain,"rawViewLogGainMean":raw_log_gain,"viewLogGainStd":disagreement,"fieldAudit":{"sigmaMm":sigma,"maxDisplacementMm":float(np.linalg.norm(corrected-surface,axis=1).max())}}
   rows.extend({"subject":sid,"captureKey":scan["capture_key"]} for scan in sr["reference_scans"])
 result={"method":"subject-balanced RealDenseFace per-view log-ratio ridge with RealDenseFace-selected view-disagreement shrinkage","trainingSubjects":232,"viewsPerTrainingSubject":5,"disagreementGateKappa":model.get("disagreementGateKappa",0.),"externalCohort":"iBUG 3dMDLab four people, eight scans","scanUse":"scans excluded from inference and model selection; separate scorer uses scans only for alignment and evaluation","rows":rows,"predictedMeshes":meshes}
 OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps({"output":str(OUTPUT),"subjects":len(meshes),"scans":len(rows)},indent=2))
if __name__=="__main__":main()
