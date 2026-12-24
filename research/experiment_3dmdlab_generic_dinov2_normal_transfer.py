"""Frozen generic-DINO normal-guided refinement pilot on iBUG 3dMDLab.

The learned normal decoder is trained only on RealDenseFace-Ava256. The 3dMDLab
scans are used only for final evaluation and the established scan-anchor
alignment. Camera poses are the scan-independent FaceStudio/2D-landmark
self-calibration from audit_3dmdlab_camera_pose_from_facestudio.py.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import argparse
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import trimesh
from torch.utils.data import DataLoader

from train_realdenseface_generic_dinov2_camera_normal_predictor import (
    CHECKPOINT, DinoNormalDecoder, camera_aux,
)
from score_3dmdlab_face_studio_surface import (
    face_region_surface_error, surface_error, uniform_surface,
)
from score_3dmdlab_surface import read_obj, transform_mesh

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
SIZE = 256
STABLE_FS = np.asarray((33, 133, 362, 263, 61, 291, 152), dtype=np.int64)
STABLE_SCAN = np.asarray((36, 39, 42, 45, 48, 54, 8), dtype=np.int64)
RATIO_IDS = (31, 35, 39, 42)


def make_inputs(images: list[Path], camera_rows: list[dict], parser, device, mesh_rows,
                train_face_box: np.ndarray | None = None):
    import facer
    detector = facer.face_detector("retinaface/mobilenet", device=device)
    rgb_rows, mask_rows, rotations = [], [], []
    view_records = []
    for image_path, cam, mesh_row in zip(images, camera_rows, mesh_rows, strict=True):
        with Image.open(image_path) as im:
            width, height = im.size
            full = np.asarray(im.convert("RGB"), dtype=np.uint8)
        tensor = torch.from_numpy(full.copy()).permute(2, 0, 1)[None].to(device)
        with torch.inference_mode():
            detected = detector(tensor)
            count = len(detected["image_ids"])
            if count > 1:
                rects = detected["rects"]
                area = (rects[:, 2] - rects[:, 0]).clamp(min=0) * (rects[:, 3] - rects[:, 1]).clamp(min=0)
                idx = int(area.argmax().item())
                detected = {k: (v[idx:idx+1] if isinstance(v, torch.Tensor) and v.ndim and len(v) == count else v)
                            for k, v in detected.items()}
            if count < 1:
                # RetinaFace misses some expression views in this tiny scanner
                # cohort. Provide FaRL its required five alignment points from
                # the scan-independent FaceStudio mesh and estimated camera.
                v = np.asarray(mesh_row["geometry"]["positionsCm"], dtype=np.float64).reshape(-1, 3)
                k = np.asarray(cam["K"], dtype=np.float64)
                c = v @ np.asarray(cam["R"], dtype=np.float64).T + np.asarray(cam["tCm"])
                pix = c @ k.T
                pix = pix[:, :2] / pix[:, 2:3]
                pts = torch.as_tensor(pix[np.asarray((33, 263, 1, 61, 291))], dtype=torch.float32,
                                      device=device)[None]
                detected = {"image_ids": torch.zeros(1, dtype=torch.long, device=device), "points": pts}
                count = 0
            labels = parser(tensor, detected)["seg"]["logits"].argmax(1)[0].cpu().numpy().astype(np.uint8)
        crop = min(width, height)
        left, top = (width - crop) // 2, (height - crop) // 2
        scale = 1.
        if train_face_box is not None and cam.get("landmarks"):
            lm = np.asarray(cam["landmarks"], dtype=np.float64)[:468, :2] * [width, height]
            lo, hi = np.quantile(lm, [.01, .99], axis=0)
            box = (hi - lo) / crop
            scale = float(np.sqrt((box[0] / train_face_box[0]) * (box[1] / train_face_box[1])))
            scale = float(np.clip(scale, .8, 1.8))
            side = max(crop, int(round(crop * scale)))
            center = (lo + hi) * .5
            left, top = int(round(center[0] - side/2)), int(round(center[1] - side/2))
        else:
            side = crop
        right, bottom = left + side, top + side
        pad_l, pad_t = max(0, -left), max(0, -top)
        pad_r, pad_b = max(0, right-width), max(0, bottom-height)
        source = cv2.copyMakeBorder(full, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)
        source_labels = cv2.copyMakeBorder(labels, pad_t, pad_b, pad_l, pad_r,
                                           cv2.BORDER_CONSTANT, value=0)
        crop_rgb = source[top+pad_t:bottom+pad_t, left+pad_l:right+pad_l]
        crop_labels = source_labels[top+pad_t:bottom+pad_t, left+pad_l:right+pad_l]
        rgb = np.asarray(Image.fromarray(crop_rgb).resize((SIZE, SIZE), Image.Resampling.LANCZOS),
                         dtype=np.float32) / 255.
        mask = (~np.isin(crop_labels, (0, 3, 14, 15, 16))).astype(np.float32)
        mask = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize(
            (SIZE, SIZE), Image.Resampling.NEAREST), dtype=np.float32) / 255.
        rgb_rows.append(rgb)
        mask_rows.append(mask)
        rotations.append(np.asarray(cam["R"], dtype=np.float32))
        k = np.asarray(cam["K"], dtype=np.float64)
        adjusted_k = [[k[0,0]*SIZE/side, 0, (k[0,2]-left)*SIZE/side],
                      [0, k[1,1]*SIZE/side, (k[1,2]-top)*SIZE/side], [0,0,1]]
        view_records.append({"image": str(image_path.relative_to(ROOT)), "width": SIZE, "height": SIZE,
                             "originalWidth": width, "originalHeight": height,
                             "cropSidePx": side, "faceScaleFactor": float(scale),
                             "adjustedK": adjusted_k,
                             "meanMaskCoverage": float(mask.mean()), "faceDetections": count,
                             "maskAlignment": "retinaface" if count else "FaceStudio projection fallback"})
    rgb_t = torch.from_numpy(np.stack(rgb_rows)).permute(0, 3, 1, 2)
    mask_t = torch.from_numpy(np.stack(mask_rows))[:, None]
    rotation_t = torch.from_numpy(np.stack(rotations))[:, :, :, None, None].expand(-1, -1, -1, SIZE, SIZE)
    x = torch.cat((rgb_t, mask_t, rotation_t.reshape(-1, 9, SIZE, SIZE)), dim=1).to(device)
    return x, mask_t[:, 0].numpy(), view_records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-face-scale", action="store_true",
                    help="normalize the input face box to the median training crop occupancy")
    ap.add_argument("--displacement-weight", type=float, default=.03)
    ap.add_argument("--ratio-preservation-weight", type=float, default=0.,
                    help="preserve initial alar-width/inner-canthal ratio without scan labels")
    ap.add_argument("--nasal-suppression-sigma-iod", type=float, default=0.,
                    help="smoothly suppress normal-guided vertex updates near nasal and inner-canthal landmarks")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("This pilot uses the configured CUDA rasterizer")
    import facer
    import types
    parser = facer.face_parser("farl/celebm/448", device=device,
        model_path=str(DATA / "dense-torch-cache" / "hub" / "checkpoints" /
                       "face_parsing.farl.celebm.main_ema_181500_jit.pt"))
    original_unify = parser.unify_image_dtype
    def tolerate_roundoff(self, images):
        if isinstance(images, torch.Tensor) and images.is_floating_point() and images.numel():
            maximum = float(images.detach().max())
            if 1. < maximum <= 1.01: images = images.clamp(0, 1)
            elif 1.01 < maximum <= 255: images = images / 255.
        return original_unify(images)
    parser.unify_image_dtype = types.MethodType(tolerate_roundoff, parser)

    import timm
    encoder = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True,
                                dynamic_img_size=True, num_classes=0).to(device).eval()
    for p in encoder.parameters(): p.requires_grad_(False)
    decoder = DinoNormalDecoder().to(device).eval()
    decoder.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))

    mesh_report = json.loads((DATA / "3dmdlab-face-studio-meshes.json").read_text(encoding="utf-8"))
    manifest = json.loads((DATA / "3dmdlab-real" / "input-manifest.json").read_text(encoding="utf-8"))
    pose_report = json.loads((DATA / "3dmdlab-camera-pose-from-facestudio.json").read_text(encoding="utf-8"))
    detector_report = json.loads((DATA / "3dmdlab-face-studio-landmarks.json").read_text(encoding="utf-8"))
    detector_rows = {(int(r["subject"]), int(r["view"])): r for r in detector_report["rows"]}
    train_face_box = None
    if args.train_face_scale:
        train_report = json.loads((DATA / "realdenseface-train-face-studio-landmarks.json").read_text(encoding="utf-8"))
        boxes = []
        for r in train_report["rows"]:
            if not r.get("detected") or len(r.get("landmarks", [])) < 468: continue
            w,h=int(r["width"]),int(r["height"]); side=min(w,h); x0=(w-side)//2; y0=(h-side)//2
            q=np.asarray(r["landmarks"],dtype=np.float64)[:468,:2]*[w,h]
            q=(q-[x0,y0])/side; lo,hi=np.quantile(q,[.01,.99],axis=0); boxes.append(hi-lo)
        if not boxes: raise ValueError("No valid training face boxes found")
        train_face_box=np.median(np.asarray(boxes),axis=0)
    poses = {(int(r["subject"]), int(r["view"])): r for r in pose_report["views"]}
    with (ROOT / "research" / "external" / "itwmm" / "evaluation" / "lsfm_lms_indexes.pkl").open("rb") as f:
        lsfm = np.asarray(pickle.load(f), dtype=np.int64)
    from experiment_realdenseface_normal_guided_mesh_refinement import (
        read_ascii_mesh, read_ply, RES,
    )
    fs_rows = {int(r["subject"]): r for r in mesh_report["rows"]}
    results, mesh_predictions = [], {}
    from experiment_realdenseface_normal_guided_mesh_refinement import (
        refine as run_refine, suppress_nasal_updates,
    )
    run_refine.silhouette_weight = .15
    run_refine.displacement_weight = args.displacement_weight
    run_refine.smoothness_weight = .025
    from experiment_realdenseface_normal_guided_mesh_refinement import dr
    ctx = dr.RasterizeCudaContext()
    for subject_row in manifest["rows"]:
        sid = int(subject_row["subject"])
        fs = fs_rows[sid]
        images = [DATA / "3dmdlab-real" / p["image"] for p in subject_row["photos"]]
        cams = [{**poses[(sid, int(p["view"]))], "K": pose_report["cameraModel"]["K"],
                 "landmarks": detector_rows[(sid,int(p["view"]))]["landmarks"]}
                for p in subject_row["photos"]]
        x, masks, view_records = make_inputs(images, cams, parser, device, [fs, fs], train_face_box)
        mean = torch.tensor((.485, .456, .406), device=device)[None, :, None, None]
        std = torch.tensor((.229, .224, .225), device=device)[None, :, None, None]
        with torch.inference_mode():
            rgb = F.interpolate(x[:, :3], size=(252, 252), mode="bicubic", align_corners=False)
            tokens = encoder.forward_features((rgb - mean) / std)
            features = tokens[:, 1:, :].reshape(len(tokens), 18, 18, 768).permute(0, 3, 1, 2).contiguous()
            aux = F.interpolate(camera_aux(x), size=(18, 18), mode="bilinear", align_corners=False)
            normals = F.normalize(decoder(features, aux), dim=1, eps=1e-8).cpu().numpy()
        vertices_cm = np.asarray(fs["geometry"]["positionsCm"], dtype=np.float64).reshape(-1, 3)
        faces = np.asarray(fs["geometry"]["triangles"], dtype=np.int64).reshape(-1, 3)
        # Self-calibration is expressed in the FaceStudio mesh's centimetre frame;
        # refinement runs in millimetres.
        camera_list = [{"R": c["R"], "t": (np.asarray(c["tCm"]) * 10.).tolist(),
                        "K": v["adjustedK"]} for c,v in zip(cams,view_records,strict=True)]
        sizes = [(int(v["width"]), int(v["height"])) for v in view_records]
        base_mm = vertices_cm * 10.
        refined_mm, history, diag = run_refine(ctx, base_mm, faces, normals, masks,
            camera_list, sizes, device, view_weight_alpha=2., orientation_final_projection=True,
            ratio_preservation_weight=args.ratio_preservation_weight)
        refined_mm = suppress_nasal_updates(base_mm, refined_mm, args.nasal_suppression_sigma_iod)
        refined_cm = refined_mm / 10.
        mesh_predictions[sid] = {"baselineCm": vertices_cm.tolist(), "refinedCm": refined_cm.tolist(),
                                 "faces": faces.tolist(), "views": view_records,
                                 "optimization": history, "orientation": diag}
        for scan_row in subject_row["reference_scans"]:
            scan_path = DATA / "3dmdlab-real" / scan_row["scan"]
            scan_vertices = read_obj(scan_path)
            scan_mesh = trimesh.load(scan_path, force="mesh", process=False)
            scan_marks = scan_vertices[lsfm]
            target_anchors = scan_marks[STABLE_SCAN]
            nose_marks = scan_marks[np.asarray(RATIO_IDS)]
            eye_width = float(np.linalg.norm(nose_marks[2] - nose_marks[3]))
            nose_center = nose_marks[:2].mean(axis=0)
            aligned = []
            for vertices in (vertices_cm, refined_cm):
                aligned.append(transform_mesh(vertices, vertices[STABLE_FS], target_anchors))
            target_sample = uniform_surface(np.asarray(scan_mesh.vertices), np.asarray(scan_mesh.faces), 7182 + sid)
            method_scores = {}
            for name, pred in zip(("FaceStudio", "GenericDINOv2NormalRefined"), aligned, strict=True):
                sample = uniform_surface(pred, faces, 20261222 + sid)
                ratio = float(np.linalg.norm(pred[129] - pred[358]) / np.linalg.norm(pred[133] - pred[362]))
                method_scores[name] = {"ratio": ratio,
                    "surface": surface_error(sample, target_sample, nose_center, eye_width),
                    "faceSurface": face_region_surface_error(sample, target_sample, scan_marks, eye_width)}
            results.append({"subject": sid, "captureKey": scan_row["capture_key"],
                            "reprojectionMeanPx": cams[int(scan_row["capture_key"][-1] == "b")]["meanReprojectionPx"],
                            "methods": method_scores})
        print(json.dumps({"subject": sid, "rmsDisplacementMm": float(np.linalg.norm(refined_mm-base_mm,axis=1).mean()),
                          "orientation": diag}), flush=True)
    output = {"method": "generic DINOv2 camera-conditioned normal predictor trained on RealDenseFace; frozen external transfer",
        "split": "3dMDLab real; four independent subjects, two expression scans each",
        "cameraPoseSource": pose_report["method"], "cameraCalibrationRmsPx": pose_report["rmsReprojectionPx"],
        "scanUse": "scan geometry used only for fixed seven-anchor similarity alignment and final surface evaluation",
        "inputFraming": "RealDenseFace training-median face scale, per-image landmark-based padded square crop" if args.train_face_scale else "center square crop",
        "trainingMedianFaceBox": train_face_box.tolist() if train_face_box is not None else None,
        "weights": {"silhouette": .15, "displacement": args.displacement_weight, "smoothness": .025, "viewFacingAlpha": 2,
                    "ratioPreservation": args.ratio_preservation_weight,
                    "nasalSuppressionSigmaIod": args.nasal_suppression_sigma_iod,
                    "orientationFinalProjection": True}, "rows": results,
        "predictedMeshes": mesh_predictions}
    filename = "3dmdlab-generic-dinov2-normal-transfer-face-scale.json" if args.train_face_scale else "3dmdlab-generic-dinov2-normal-transfer.json"
    out = args.output or (DATA / "skullptor-normal-estimator" / filename)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "rows": len(results), "subjects": len(mesh_predictions)}, indent=2))


if __name__ == "__main__":
    main()
