"""Transfer the frozen 3DWF endpoint ridge adapter to 3dMDLab scans.

The 3dMDLab images and scans are not used in training or selection. This is a
small external diagnostic: the correction is trained on all 90 3DWF subjects
and applied to the RealDenseFace-trained surface-corrected 3dMDLab meshes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
RIDGE_REPORT = DATA / "3dwf-endpoint-residual-ridge-cv.json"
BASE_TRANSFER = DATA / "skullptor-normal-estimator" / "3dmdlab-global-image-surface-corrector.json"
MANIFEST = DATA / "3dmdlab-real" / "input-manifest.json"
OUTPUT = DATA / "skullptor-normal-estimator" / "3dmdlab-3dwf-ridge-surface-corrector.json"
SIGMA_MM = 12.
ANCHOR_VERTEX_IDS = np.asarray((33, 133, 362, 263, 61), dtype=np.int64)


def main() -> None:
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("DINOv2 transfer requires CUDA")
    import timm

    ridge_report = json.loads(RIDGE_REPORT.read_text(encoding="utf-8"))
    fit = ridge_report["researchOnlyFullFit"]
    feature_mean = np.asarray(fit["featureMean"], dtype=np.float64)
    feature_std = np.asarray(fit["featureStd"], dtype=np.float64)
    target_mean = np.asarray(fit["targetMean"], dtype=np.float64)
    coefficients = np.asarray(fit["coefficients"], dtype=np.float64)
    alignment_scale = float(fit["meanAlignmentScale"])
    alignment_rotation = np.asarray(fit["meanAlignmentRotation"], dtype=np.float64)
    encoder = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True,
                                dynamic_img_size=True, num_classes=0).to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    mean = torch.tensor((.485, .456, .406), device=device)[None, :, None, None]
    std = torch.tensor((.229, .224, .225), device=device)[None, :, None, None]
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    base_transfer = json.loads(BASE_TRANSFER.read_text(encoding="utf-8"))
    predictions = {}
    rows = []
    with torch.inference_mode():
        for subject_row in manifest["rows"]:
            subject = int(subject_row["subject"])
            images = []
            for photo in subject_row["photos"]:
                path = DATA / "3dmdlab-real" / photo["image"]
                with Image.open(path) as image:
                    image = image.convert("RGB")
                    width, height = image.size
                    side = min(width, height)
                    left, top = (width - side) // 2, (height - side) // 2
                    image = image.crop((left, top, left + side, top + side)).resize(
                        (256, 256), Image.Resampling.LANCZOS)
                    rgb = np.asarray(image, dtype=np.float32) / 255.
                images.append(torch.from_numpy(rgb).permute(2, 0, 1))
            tensor = torch.stack(images).to(device)
            tensor = F.interpolate(tensor, size=(252, 252), mode="bicubic", align_corners=False)
            tokens = encoder.forward_features((tensor - mean) / std)
            token_mean_by_view = tokens[:, 1:, :].mean(dim=1).cpu().numpy()
            feature = np.concatenate((token_mean_by_view.mean(axis=0),
                                      token_mean_by_view.max(axis=0)))
            predicted_target_residual = target_mean + ((feature - feature_mean) / feature_std) @ coefficients
            endpoint_delta_target = predicted_target_residual.reshape(2, 3)
            endpoint_delta_local = endpoint_delta_target @ alignment_rotation.T / alignment_scale

            source_mesh = base_transfer["predictedMeshes"][str(subject)]
            baseline_cm = np.asarray(source_mesh["baselineCm"], dtype=np.float64).reshape(468, 3)
            surface_cm = np.asarray(source_mesh["refinedCm"], dtype=np.float64).reshape(468, 3)
            faces = np.asarray(source_mesh["faces"], dtype=np.int64).reshape(-1, 3)
            surface_mm = surface_cm * 10.
            corrections = []
            for vertex_id, displacement in ((1, endpoint_delta_local[0]),
                                            (291, endpoint_delta_local[1])):
                distance = np.linalg.norm(surface_mm - surface_mm[vertex_id], axis=1)
                weight = np.exp(-.5 * (distance / SIGMA_MM) ** 2)
                weight[ANCHOR_VERTEX_IDS] = 0.
                weight[vertex_id] = 1.
                corrections.append(weight[:, None] * displacement[None, :])
            corrected_mm = surface_mm + corrections[0] + corrections[1]
            displacement = np.linalg.norm(corrected_mm - surface_mm, axis=1)
            predictions[str(subject)] = {
                "baselineCm": baseline_cm.tolist(),
                "refinedCm": (corrected_mm / 10.).tolist(),
                "faces": faces.tolist(),
                "views": source_mesh.get("views", []),
                "inputSupport": source_mesh.get("inputSupport", {}),
                "endpointResidualPrediction": endpoint_delta_target.tolist(),
                "meshFieldAudit": {"sigmaMm": SIGMA_MM,
                                   "maxDisplacementMm": float(displacement.max()),
                                   "verticesOver1mm": int((displacement > 1.).sum())},
            }
            for scan in subject_row["reference_scans"]:
                rows.append({"subject": subject, "captureKey": scan["capture_key"]})
            print(json.dumps({"subject": subject,
                              "maxMeshDisplacementMm": float(displacement.max()),
                              "endpointResidualMm": np.linalg.norm(endpoint_delta_local, axis=1).tolist()}), flush=True)

    output = {
        "method": "RealDenseFace-trained surface corrector plus 3DWF-trained nested-CV DINO endpoint residual ridge",
        "model": "global-image-surface + 3dwf-endpoint-residual-ridge",
        "training": "surface model trained/selected on RealDenseFace; ridge fitted on all 90 3DWF identities with alpha 10000 selected in nested subject CV",
        "externalCohort": "iBUG 3dMDLab real; four independent subjects, two views and two expression scans each",
        "cameraPoseSource": "same scan-independent FaceStudio pose and meshes as the frozen surface-corrector transfer",
        "scanUse": "3dMDLab scans are not loaded by inference; the separate scorer uses them only for alignment and evaluation",
        "featureProtocol": "two centered RGB crops aggregated as view-wise DINO token mean/max; training used three 3DWF views",
        "alignmentFrameTransfer": {"meanScaleFrom3DWF": alignment_scale,
                                   "meanRotationFrom3DWF": alignment_rotation.tolist()},
        "endpointFieldSigmaMm": SIGMA_MM,
        "rows": rows,
        "predictedMeshes": predictions,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "subjects": len(predictions), "scanRows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
