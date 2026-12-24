"""Apply the frozen domain-balanced endpoint model to 3dMDLab meshes."""
from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
MODEL = DATA / "multidomain-endpoint-residual-ridge-model.json"
BASE = DATA / "skullptor-normal-estimator" / "3dmdlab-global-image-surface-corrector.json"
MANIFEST = DATA / "3dmdlab-real" / "input-manifest.json"
OUTPUT = DATA / "skullptor-normal-estimator" / "3dmdlab-multidomain-endpoint-ridge.json"
ANCHORS = np.asarray((33, 133, 362, 263, 61), dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--match-training-preprocess", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("DINOv2 transfer requires CUDA")
    import timm
    torch.set_default_device(device)

    fit = json.loads(MODEL.read_text(encoding="utf-8"))
    mx, sx = np.asarray(fit["featureMean"]), np.asarray(fit["featureStd"])
    my, coef = np.asarray(fit["targetMean"]), np.asarray(fit["coefficients"])
    encoder = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True,
                                dynamic_img_size=True, num_classes=0).to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    mean = torch.tensor((.485, .456, .406), device=device)[None, :, None, None]
    std = torch.tensor((.229, .224, .225), device=device)[None, :, None, None]
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    base = json.loads(BASE.read_text(encoding="utf-8"))
    predictions, rows = {}, []
    with torch.inference_mode():
        for subject_row in manifest["rows"]:
            subject = int(subject_row["subject"])
            crops = []
            for photo in subject_row["photos"]:
                with Image.open(DATA / "3dmdlab-real" / photo["image"]) as im:
                    im = im.convert("RGB")
                    if args.match_training_preprocess:
                        im = im.resize((256, 256), Image.Resampling.BILINEAR)
                    else:
                        w, h = im.size; side = min(w, h)
                        x0, y0 = (w-side)//2, (h-side)//2
                        im = im.crop((x0, y0, x0+side, y0+side)).resize((256,256), Image.Resampling.LANCZOS)
                    crops.append(torch.from_numpy(np.asarray(im, dtype=np.float32)/255.).permute(2,0,1))
            image = F.interpolate(torch.stack(crops).to(device), size=(252,252), mode="bicubic", align_corners=False)
            tokens = encoder.forward_features((image-mean)/std)
            per_view = tokens[:,1:,:].mean(dim=1).cpu().numpy()
            feature = np.concatenate((per_view.mean(axis=0), per_view.max(axis=0)))
            local_normalized = my + ((feature-mx)/sx) @ coef
            source = base["predictedMeshes"][str(subject)]
            baseline = np.asarray(source["baselineCm"], dtype=np.float64).reshape(468,3)
            surface = np.asarray(source["refinedCm"], dtype=np.float64).reshape(468,3) * 10.
            faces = np.asarray(source["faces"], dtype=np.int64).reshape(-1,3)
            iod = float(np.linalg.norm((surface[33]+surface[133])/2 - (surface[362]+surface[263])/2))
            endpoint_delta = local_normalized.reshape(2,3) * iod
            corrected = surface.copy()
            # Separate field widths were selected on held-out RealDenseFace
            # dense neighborhoods: the nose correction needs tighter support.
            for vertex, delta, sigma_fraction in ((1, endpoint_delta[0], .06),
                                                   (291, endpoint_delta[1], .14)):
                sigma = sigma_fraction * iod
                distance = np.linalg.norm(surface-surface[vertex], axis=1)
                weight = np.exp(-.5*(distance/sigma)**2)
                weight[ANCHORS] = 0.; weight[vertex] = 1.
                corrected += weight[:,None]*delta[None,:]
            disp = np.linalg.norm(corrected-surface, axis=1)
            predictions[str(subject)] = {"baselineCm":baseline.tolist(), "refinedCm":(corrected/10.).tolist(),
                "faces":faces.tolist(), "views":source.get("views",[]), "inputSupport":source.get("inputSupport",{}),
                "endpointResidualPredictionLocalMm":endpoint_delta.tolist(),
                "meshFieldAudit":{"sigmaMm":sigma,"maxDisplacementMm":float(disp.max()),
                                  "verticesOver1mm":int((disp>1.).sum())}}
            rows.extend({"subject":subject,"captureKey":scan["capture_key"]} for scan in subject_row["reference_scans"])
            print(json.dumps({"subject":subject,"iodMm":iod,"endpointResidualMm":np.linalg.norm(endpoint_delta,axis=1).tolist(),
                              "maxMeshDisplacementMm":float(disp.max())}),flush=True)
    result={"method":"RealDenseFace surface corrector plus domain-balanced RealDenseFace and 3DWF DINO endpoint ridge",
      "trainingSubjects":{"RealDenseFace":232,"3DWF":90},"externalCohort":"iBUG 3dMDLab, four identities and two expression scans each",
      "scanUse":"3dMDLab scans are excluded from inference and model selection; scorer uses them for alignment and evaluation",
      "featureProtocol":"two full-frame resized RGB images when matched preprocessing is selected; per-view DINO token mean, aggregated by cross-view mean and max",
      "matchedTrainingPreprocess":args.match_training_preprocess,
      "endpointFieldSigmaIod":{"nose":.06,"rightMouth":.14},"rows":rows,"predictedMeshes":predictions}
    args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"output":str(args.output),"subjects":len(predictions),"scanRows":len(rows)},indent=2))

if __name__ == "__main__": main()
