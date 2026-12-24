"""Transfer the frozen projected-vertex corrector to two-view iBUG 3dMDLab.

The corrector is fit on RealDenseFace only. Camera poses come from the
scan-independent FaceStudio/2D-landmark self-calibration audit. Scans are not
loaded by this inference script. A training-selected 1.5-IOD spatial
attenuation is applied to the predicted residual.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiment_3dmdlab_generic_dinov2_normal_transfer import make_inputs
from train_realdenseface_generic_dinov2_camera_normal_predictor import FEATURES
from train_realdenseface_projected_vertex_feature_corrector import (
    OUT_DIR, SCALE_MM, VertexViewCorrector,
)
from train_global_image_shape_corrector import GlobalFeatureCorrector, SpatialPatchCorrector

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=OUT_DIR / "projected-vertex-feature-corrector-best.pt")
    parser.add_argument("--model", choices=("projected", "global-image", "spatial-image", "global-image-surface"), default="projected",
                        help="use projected per-vertex features, pooled image features, or spatial image patches")
    parser.add_argument("--sigma-iod", type=float, default=1.5,
                        help="radius selected on 44 RealDenseFace early-stop subjects")
    parser.add_argument("--train-face-scale", action="store_true",
                        help="match the median RealDenseFace training face-box scale and update crop intrinsics")
    parser.add_argument("--output", type=Path,
                        default=OUT_DIR / "3dmdlab-projected-vertex-corrector.json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Projected vertex feature transfer requires CUDA")
    import facer
    import types
    parser_model = facer.face_parser(
        "farl/celebm/448", device=device,
        model_path=str(DATA / "dense-torch-cache" / "hub" / "checkpoints" /
                       "face_parsing.farl.celebm.main_ema_181500_jit.pt"))
    original_unify = parser_model.unify_image_dtype
    def tolerate_roundoff(self, images):
        if isinstance(images, torch.Tensor) and images.is_floating_point() and images.numel():
            maximum = float(images.detach().max())
            if 1. < maximum <= 1.01: images = images.clamp(0, 1)
            elif 1.01 < maximum <= 255: images = images / 255.
        return original_unify(images)
    parser_model.unify_image_dtype = types.MethodType(tolerate_roundoff, parser_model)

    import timm
    encoder = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True,
                                dynamic_img_size=True, num_classes=0).to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    if args.checkpoint == OUT_DIR / "projected-vertex-feature-corrector-best.pt":
        if args.model == "global-image":
            args.checkpoint = OUT_DIR / "global-image-shape-corrector-best.pt"
        elif args.model == "spatial-image":
            args.checkpoint = OUT_DIR / "spatial-patch-image-shape-corrector-best.pt"
        elif args.model == "global-image-surface":
            args.checkpoint = OUT_DIR / "global-image-surface-shape-corrector-best.pt"
    checkpoint = args.checkpoint if args.checkpoint.is_absolute() else ROOT / args.checkpoint
    if args.model in ("global-image", "global-image-surface"):
        model = GlobalFeatureCorrector()
    elif args.model == "spatial-image":
        model = SpatialPatchCorrector()
    else:
        model = VertexViewCorrector()
    model = model.to(device).eval()
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))

    manifest = json.loads((DATA / "3dmdlab-real" / "input-manifest.json").read_text(encoding="utf-8"))
    mesh_report = json.loads((DATA / "3dmdlab-face-studio-meshes.json").read_text(encoding="utf-8"))
    pose_report = json.loads((DATA / "3dmdlab-camera-pose-from-facestudio.json").read_text(encoding="utf-8"))
    detector_report = json.loads((DATA / "3dmdlab-face-studio-landmarks.json").read_text(encoding="utf-8"))
    mesh_rows = {int(row["subject"]): row for row in mesh_report["rows"]}
    detector_rows = {(int(row["subject"]), int(row["view"])): row for row in detector_report["rows"]}
    pose_rows = {(int(row["subject"]), int(row["view"])): row for row in pose_report["views"]}
    train_face_box = None
    if args.train_face_scale:
        train_report = json.loads((DATA / "realdenseface-train-face-studio-landmarks.json").read_text(encoding="utf-8"))
        boxes = []
        for row in train_report["rows"]:
            if not row.get("detected") or len(row.get("landmarks", [])) < 468:
                continue
            width, height = int(row["width"]), int(row["height"])
            side = min(width, height)
            x0, y0 = (width - side) / 2, (height - side) / 2
            points = np.asarray(row["landmarks"], dtype=np.float64)[:468, :2] * [width, height]
            points = (points - [x0, y0]) / side
            lo, hi = np.quantile(points, [.01, .99], axis=0)
            boxes.append(hi - lo)
        if not boxes:
            raise ValueError("No valid RealDenseFace training face boxes found")
        train_face_box = np.median(np.asarray(boxes), axis=0)
    mean = torch.tensor((.485, .456, .406), device=device)[None, :, None, None]
    std = torch.tensor((.229, .224, .225), device=device)[None, :, None, None]
    predictions, rows = {}, []
    for subject_row in manifest["rows"]:
        subject = int(subject_row["subject"])
        mesh_row = mesh_rows[subject]
        cameras = [{**pose_rows[(subject, int(photo["view"]))],
                    "K": pose_report["cameraModel"]["K"],
                    "landmarks": detector_rows[(subject, int(photo["view"]))]["landmarks"]}
                   for photo in subject_row["photos"]]
        image_paths = [DATA / "3dmdlab-real" / photo["image"] for photo in subject_row["photos"]]
        x, masks, view_records = make_inputs(image_paths, cameras, parser_model, device,
                                             [mesh_row] * len(cameras), train_face_box)
        with torch.inference_mode():
            rgb = F.interpolate(x[:, :3], size=(252, 252), mode="bicubic", align_corners=False)
            tokens = encoder.forward_features((rgb - mean) / std)
            features = tokens[:, 1:, :].reshape(len(tokens), 18, 18, 768).permute(0, 3, 1, 2).contiguous()

        base_cm = np.asarray(mesh_row["geometry"]["positionsCm"], dtype=np.float64).reshape(468, 3)
        base_mm = base_cm * 10.
        center = (base_mm[129] + base_mm[358] + base_mm[133] + base_mm[362]) / 4.
        eye = np.linalg.norm(base_mm[133] - base_mm[362])
        camera_centers, projected, visible = [], [], []
        for camera, view in zip(cameras, view_records, strict=True):
            rotation = np.asarray(camera["R"], dtype=np.float64)
            translation = np.asarray(camera["tCm"], dtype=np.float64).reshape(3)
            k = np.asarray(view["adjustedK"], dtype=np.float64)
            camera_centers.append((-rotation.T @ translation) * 10.)
            points_camera = base_cm @ rotation.T + translation
            homogeneous = points_camera @ k.T
            pixels = homogeneous[:, :2] / np.maximum(homogeneous[:, 2:3], 1e-6)
            z_ok = points_camera[:, 2] > 0
            inside = (z_ok & (pixels[:, 0] >= 0) & (pixels[:, 0] < view["width"]) &
                      (pixels[:, 1] >= 0) & (pixels[:, 1] < view["height"]))
            mask = masks[len(projected)]
            mask_x = np.clip(np.rint(pixels[:, 0]).astype(np.int64), 0, view["width"] - 1)
            mask_y = np.clip(np.rint(pixels[:, 1]).astype(np.int64), 0, view["height"] - 1)
            inside &= mask[mask_y, mask_x] >= .5
            projected.append(pixels.astype(np.float32))
            visible.append(inside.astype(np.float32))
        grid = np.asarray(projected, dtype=np.float32) / 256. * 2. - 1.
        directions = np.asarray(camera_centers, dtype=np.float64) - center[None, :]
        directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-8)
        directions = directions.astype(np.float32)
        position = ((base_mm - center[None, :]) / SCALE_MM).astype(np.float32)
        with torch.inference_mode():
            feature_tensor = torch.from_numpy(np.asarray(features.cpu())).to(device)[None]
            position_tensor = torch.from_numpy(position).to(device)[None]
            if args.model in ("global-image", "spatial-image", "global-image-surface"):
                delta = model(feature_tensor, position_tensor)[0].cpu().numpy() * SCALE_MM
            else:
                delta = model(feature_tensor,
                              torch.from_numpy(grid).to(device)[None],
                              torch.from_numpy(np.asarray(visible)).to(device)[None],
                              torch.from_numpy(directions).to(device)[None],
                              position_tensor)[0].cpu().numpy() * SCALE_MM
        radius = max(args.sigma_iod * eye, 1e-6)
        spatial_weight = np.exp(-.5 * (np.linalg.norm(base_mm - center[None, :], axis=1) / radius) ** 2)
        candidate_mm = base_mm + spatial_weight[:, None] * delta
        faces = np.asarray(mesh_row["geometry"]["triangles"], dtype=np.int64).reshape(-1, 3)
        predictions[str(subject)] = {"baselineCm": base_cm.tolist(),
                                     "refinedCm": (candidate_mm / 10.).tolist(),
                                     "faces": faces.tolist(),
                                     "views": view_records,
                                     "inputSupport": {"validProjectedVerticesPerView":
                                                      [int(v.sum()) for v in visible],
                                                      "cameraPoseRmsPx":
                                                      [float(c["meanReprojectionPx"]) for c in cameras]}}
        for scan in subject_row["reference_scans"]:
            rows.append({"subject": subject, "captureKey": scan["capture_key"]})
        print(json.dumps({"subject": subject,
                          "rmsResidualMm": float(np.linalg.norm(candidate_mm - base_mm, axis=1).mean()),
                          "visibleVerticesByView": [int(v.sum()) for v in visible]}), flush=True)

    output = {
        "method": ("RealDenseFace-fit global pooled DINO corrector with registered whole-face and tip-centered nasal surface losses"
                   if args.model == "global-image-surface" and "nose" in checkpoint.stem else
                   "RealDenseFace-fit global pooled DINO image corrector without camera projection sampling"
                   if args.model == "global-image" else
                   "RealDenseFace-fit spatial DINO patch cross-attention corrector without camera projection sampling"
                   if args.model == "spatial-image" else
                   "RealDenseFace-fit global pooled DINO corrector trained with registered scan surface loss"
                   if args.model == "global-image-surface" else
                   "RealDenseFace-fit projected-vertex DINO corrector with train-selected 1.5-IOD Gaussian attenuation"),
        "model": args.model,
        "checkpoint": str(checkpoint.relative_to(ROOT)) if checkpoint.is_relative_to(ROOT) else str(checkpoint),
        "training": "RealDenseFace training split; checkpoint selected on the disjoint early-stop fold",
        "externalCohort": "iBUG 3dMDLab real; four independent subjects, two views and two expression scans each",
        "cameraPoseSource": pose_report["method"],
        "cameraCalibrationRmsPx": pose_report["rmsReprojectionPx"],
        "scanUse": "no 3dMDLab scan is loaded during inference; scans are used only by the separate scorer",
        "spatialAttenuationSigmaIod": args.sigma_iod,
        "trainingMedianFaceBox": train_face_box.tolist() if train_face_box is not None else None,
        "rows": rows, "predictedMeshes": predictions,
    }
    out = args.output if args.output.is_absolute() else ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "subjects": len(predictions), "scanRows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
