"""Exploratory three-view transfer of the frozen surface-aware corrector."""
from __future__ import annotations

import hashlib
import json
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import trimesh

from dense_ply_io import read_ply, write_ply, TriangleMesh
from score_cross_dataset_ratios import uv_assets
from score_pixelface_surface_sample import anchor_points
from score_realdenseface_dense_surface_shape_cues import canonical_fs
from score_realdenseface_dense_uv_correction import measurements
from score_3dmdlab_face_studio_surface import apply_ratio_to_mesh
from train_realdenseface_generic_dinov2_camera_normal_predictor import load_encoder
from train_realdenseface_topology_regularized_corrector import SCALE_MM, VertexViewCorrector

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
CAPTURE = DATA / "pixelface-public"
BASE = DATA / "skullptor-normal-estimator"
CHECKPOINT = BASE / "surface-aware-projected-corrector-area-guard5-best.pt"
OUT = CAPTURE / "surface-aware-corrector-transfer.json"
MESH_DIR = CAPTURE / "surface-aware-corrector-meshes"
ANCHORS = np.asarray([129, 358, 133, 362], dtype=np.int64)


def crop_and_grid(image_path: Path, lm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    xy = np.asarray(lm[:468, :2], dtype=np.float64) * np.asarray([w, h])
    lo, hi = np.quantile(xy, [.01, .99], axis=0)
    center = (lo + hi) / 2
    side = max(float((hi - lo).max() * 1.65), 128.)
    left, top = center - side / 2
    affine = np.asarray([[256. / side, 0., -left * 256. / side],
                         [0., 256. / side, -top * 256. / side]], dtype=np.float32)
    crop = cv2.warpAffine(image, affine, (256, 256), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    crop_xy = (xy - np.asarray([left, top])) * (256. / side)
    grid = crop_xy / 256. * 2. - 1.
    hull = cv2.convexHull(np.rint(crop_xy).astype(np.int32))
    mask = np.zeros((256, 256), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    px = np.rint(crop_xy[:, 0]).astype(int); py = np.rint(crop_xy[:, 1]).astype(int)
    inside = (px >= 0) & (px < 256) & (py >= 0) & (py < 256)
    visible = np.zeros(468, dtype=bool)
    ids = np.flatnonzero(inside[:468])
    visible[ids] = mask[py[ids], px[ids]] > 0
    return crop, np.nan_to_num(grid, nan=2., posinf=2., neginf=2.).astype(np.float32), visible, crop_xy.astype(np.float32)


def encode_views(crops: list[np.ndarray], device: torch.device, encoder) -> np.ndarray:
    mean = torch.tensor((.485, .456, .406), device=device)[None, :, None, None]
    std = torch.tensor((.229, .224, .225), device=device)[None, :, None, None]
    rgb = torch.from_numpy(np.stack(crops).astype(np.float32) / 255.).permute(0, 3, 1, 2).to(device)
    rgb = F.interpolate(rgb, size=(252, 252), mode="bicubic", align_corners=False)
    with torch.inference_mode():
        tokens = encoder.forward_features((rgb - mean) / std)
    if tokens.shape[1:] != (325, 768):
        raise ValueError(f"Unexpected DINO feature shape: {tuple(tokens.shape)}")
    return tokens[:, 1:].reshape(len(crops), 18, 18, 768).permute(0, 3, 1, 2).cpu().numpy().astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--mesh-dir", type=Path, default=MESH_DIR)
    parser.add_argument("--model-name", default="five-view-trained area-guard5")
    parser.add_argument("--training-views", type=int, default=5)
    cli = parser.parse_args()
    checkpoint = cli.checkpoint if cli.checkpoint.is_absolute() else ROOT / cli.checkpoint
    out_path = cli.output if cli.output.is_absolute() else ROOT / cli.output
    mesh_dir = cli.mesh_dir if cli.mesh_dir.is_absolute() else ROOT / cli.mesh_dir
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    capture = json.loads((CAPTURE / "facestudio-meshes.json").read_text(encoding="utf-8"))
    transfer = json.loads((CAPTURE / "realdenseface-corrector-transfer.json").read_text(encoding="utf-8"))
    if capture["inputsSha256"] != transfer["sameFrozenPhotoHashesAsBaseline"]:
        raise ValueError("Corrector and Face Studio inputs differ")
    photos = json.loads((CAPTURE / "input-manifest.json").read_text(encoding="utf-8"))["rows"][0]["photos"]
    observations = np.asarray(capture["perViewLandmarks"], dtype=np.float64).reshape(3, -1, 3)
    if observations.shape[1] < 468:
        raise ValueError(f"Need 468 landmarks per input view, found {observations.shape}")
    _, fs_faces = canonical_fs()
    uv, uv_faces = read_ply(DATA / "dense-benchmark/uvfacefusion/pixelface-public-all/subjects/0/result.ply")
    uv_template, uv_template_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    if not np.array_equal(uv_faces, uv_template_faces):
        raise ValueError("UVFaceFusion result topology mismatch")
    output = next(x for x in capture["outputs"] if x["name"] == "Face Studio photo path with thin-profile prior")
    base = np.asarray(output["positionsCm"], dtype=np.float64).reshape(468, 3)
    crops, grids, visibles, crop_points = [], [], [], []
    for i, photo in enumerate(photos):
        image_path = CAPTURE / "captures" / "0" / f"{i}.png"
        if hashlib.sha256(image_path.read_bytes()).hexdigest() != photo["sha256"]:
            raise ValueError(f"Photo hash mismatch for view {i}")
        crop, grid, visible, xy = crop_and_grid(image_path, observations[i])
        crops.append(crop); grids.append(grid); visibles.append(visible); crop_points.append(xy)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Surface-aware corrector inference requires the staged CUDA runtime")
    torch.set_num_threads(4)
    encoder = load_encoder(device).eval()
    features = encode_views(crops, device, encoder)
    del encoder
    encoder_snapshots = sorted((Path.home() / ".cache/huggingface/hub/models--timm--vit_base_patch14_dinov2.lvd142m/snapshots").glob("*/model.safetensors"))
    if len(encoder_snapshots) != 1:
        raise RuntimeError(f"Expected one cached DINOv2 weight file, found {len(encoder_snapshots)}")
    model = VertexViewCorrector().to(device).eval()
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    yaw = np.asarray(output["yawDeg"], dtype=np.float32)
    if len(yaw) != 3:
        raise ValueError(f"Expected three yaw values, got {len(yaw)}")
    radians = np.deg2rad(yaw)
    directions = np.column_stack((np.sin(radians), np.zeros(3), np.cos(radians))).astype(np.float32)
    base_mm = (base * 10.).astype(np.float32)
    center = base_mm[ANCHORS].mean(axis=0)
    position = ((base_mm - center) / SCALE_MM).astype(np.float32)
    tensor_args = [torch.from_numpy(x[None]).to(device) for x in (
        features, np.asarray(grids, np.float32), np.asarray(visibles, np.float32), directions,
        position)]
    with torch.inference_mode():
        delta_mm = model(*tensor_args)[0].cpu().numpy() * SCALE_MM
    candidate = (base_mm.astype(np.float64) + delta_mm.astype(np.float64)) / 10.
    # Camera-estimated ablation: project the mesh with a scan-free PnP solve
    # under the app's documented 63-degree vertical-FOV default, then sample
    # DINO features at mesh projections as the training pipeline does.
    focal = 128. / np.tan(np.deg2rad(63.) / 2.)
    camera = np.asarray([[focal, 0., 128.], [0., focal, 128.], [0., 0., 1.]], dtype=np.float64)
    mesh_normals = np.asarray(trimesh.Trimesh(vertices=base, faces=fs_faces, process=False).vertex_normals)
    pnp_grids, pnp_visibles, pnp_directions, pnp_logs = [], [], [], []
    for i in range(3):
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            base_mm.astype(np.float64), crop_points[i][:468].astype(np.float64), camera, None,
            flags=cv2.SOLVEPNP_EPNP, reprojectionError=8., iterationsCount=1000, confidence=.999)
        if not ok or inliers is None or len(inliers) < 100:
            raise RuntimeError(f"Scan-free Pixel-Face PnP failed on view {i}")
        ii = inliers[:, 0]
        cv2.solvePnPRefineLM(base_mm[ii].astype(np.float64), crop_points[i][ii].astype(np.float64), camera, None, rvec, tvec)
        projected = cv2.projectPoints(base_mm.astype(np.float64), rvec, tvec, camera, None)[0][:, 0]
        rms = float(np.sqrt(np.mean(np.sum((projected[ii] - crop_points[i][ii]) ** 2, axis=1))))
        R = cv2.Rodrigues(rvec)[0]
        camera_center = -R.T @ np.asarray(tvec, dtype=np.float64).reshape(3)
        direction = camera_center - center
        direction /= max(float(np.linalg.norm(direction)), 1e-8)
        lm_hull = cv2.convexHull(np.rint(crop_points[i][:468]).astype(np.int32))
        mask = np.zeros((256, 256), dtype=np.uint8)
        cv2.fillConvexPoly(mask, lm_hull, 1)
        px = np.rint(projected[:, 0]).astype(int); py = np.rint(projected[:, 1]).astype(int)
        in_bounds = (px >= 0) & (px < 256) & (py >= 0) & (py < 256)
        support = np.zeros(468, dtype=bool)
        ids = np.flatnonzero(in_bounds[:468])
        support[ids] = mask[py[ids], px[ids]] > 0
        visible = support & ((mesh_normals * direction[None, :]).sum(axis=1) > -0.05)
        pnp_grids.append(projected / 256. * 2. - 1.)
        pnp_visibles.append(visible.astype(np.float32))
        pnp_directions.append(direction.astype(np.float32))
        pnp_logs.append({"view": i, "inliers": int(len(ii)), "inlierReprojectionRmsPx": rms,
                         "visibleVertices": int(visible.sum()), "cameraCenterCm": (camera_center / 10.).tolist(),
                         "yawDeg": float(np.rad2deg(np.arctan2(direction[0], direction[2])))})
    pnp_args = [torch.from_numpy(x[None]).to(device) for x in (
        features, np.asarray(pnp_grids, np.float32), np.asarray(pnp_visibles, np.float32),
        np.asarray(pnp_directions, np.float32), position)]
    with torch.inference_mode():
        pnp_delta = model(*pnp_args)[0].cpu().numpy() * SCALE_MM
    pnp_candidate = (base_mm.astype(np.float64) + pnp_delta.astype(np.float64)) / 10.
    # UVFaceFusion and Face Studio ratios are scale-free; ratio hybrid uses the
    # UV model's own matched-input alar/IWD as a no-scan measurement prior.
    _, _, _, uv_anchors, _, _ = uv_assets(DATA)
    uv_points = anchor_points(uv, uv_anchors)
    uv_ratio = float(np.linalg.norm(uv_points[0] - uv_points[1]) /
                     max(np.linalg.norm(uv_points[2] - uv_points[3]), 1e-10))
    hybrid = apply_ratio_to_mesh(candidate, uv_ratio)
    pnp_hybrid = apply_ratio_to_mesh(pnp_candidate, uv_ratio)
    mesh_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, mesh in (("SurfaceAwareCorrector", candidate), ("SurfaceAwarePlusUVRatio", hybrid),
                       ("SurfaceAwarePnpCorrector", pnp_candidate), ("SurfaceAwarePnpPlusUVRatio", pnp_hybrid)):
        path = mesh_dir / f"{name.lower()}.ply"
        write_ply(path, TriangleMesh(mesh, fs_faces))
        rows.append({"name": name, "positionsCm": mesh.reshape(-1).tolist(),
                     "meshDerivedMeasurementsCm": measurements(mesh.reshape(-1)),
                     "mesh": str(path.relative_to(DATA))})
    result = {"dataset": "Pixel-Face public example; one subject; three synchronized RGB views",
              "subjects": 1, "views": 3, "scanUsedDuringInference": False,
              "sameFrozenPhotoHashesAsBaseline": capture["inputsSha256"],
              "checkpoint": str(checkpoint.relative_to(DATA)),
              "checkpointSha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              "modelName": cli.model_name,
              "trainingViewsPerInput": cli.training_views,
              "featureEncoder": "timm/vit_base_patch14_dinov2.lvd142m",
              "featureEncoderSnapshot": encoder_snapshots[0].parent.name,
              "featureEncoderWeightsSha256": hashlib.sha256(encoder_snapshots[0].read_bytes()).hexdigest(),
              "method": "Frozen RealDenseFace five-view area-guard5 VertexViewCorrector; compared direct-landmark sampling with scan-free PnP-projected-vertex sampling, with three view tokens in both cases.",
              "inputAdaptations": ["Training uses five calibrated views; this transfer has three views.",
                                   "Training uses parser masks; transfer support uses a convex hull from FaceLandmarker points.",
                                   "Direct adapter samples at landmarks and uses estimated yaw; PnP adapter projects vertices using the Face Studio mesh, detected landmarks and fixed 63-degree vertical FOV.",
                                   "Transfer face-centered square crops differ from training crops.",
                                   "These adaptations make this a stress-test transfer, not a matched preprocessing reproduction."],
              "pnpDiagnostics": pnp_logs,
              "uvRatioPrior": uv_ratio,
              "rows": rows,
              "meshQuality": {"candidateOrientationFlipsVsFaceStudio": None,
                              "note": "The common Pixel-Face scan scorer reports surface metrics; topology is separately audited below."}}
    # Record scan-independent local triangle quality for each output.
    base_tri = base[fs_faces]
    base_cross = np.cross(base_tri[:, 1] - base_tri[:, 0], base_tri[:, 2] - base_tri[:, 0])
    quality = {}
    for row in rows:
        mesh = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3)
        tri = mesh[fs_faces]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area_ratio = np.linalg.norm(cross, axis=1) / np.maximum(np.linalg.norm(base_cross, axis=1), 1e-12)
        quality[row["name"]] = {"degenerateTriangles": int(np.sum(np.linalg.norm(cross, axis=1) < 1e-10)),
                                 "orientationReversalsVsFaceStudio": int(np.sum(np.einsum("ij,ij->i", cross, base_cross) < 0)),
                                 "areaRatioP01": float(np.quantile(area_ratio, .01)),
                                 "areaRatioP99": float(np.quantile(area_ratio, .99))}
    result["meshQuality"] = quality
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out_path), "views": 3, "scanUsedDuringInference": False,
                      "uvRatioPrior": uv_ratio, "quality": quality,
                      "meshDerivedMeasurements": {r["name"]: r["meshDerivedMeasurementsCm"] for r in rows}}, indent=2))


if __name__ == "__main__":
    main()
