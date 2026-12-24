"""Train the projected-vertex corrector with a dense scan-surface loss.

The model sees only projected RGB features, masks and input-mesh geometry.
During training, a fixed-sample symmetric Chamfer loss against registered scan
surfaces complements the current corresponding-vertex objective. A frozen
baseline-to-scan anchor transform avoids differentiating through Procrustes.
Early-stop identities select the checkpoint using both measurement and
surface objectives; validation scans are used only once for final scoring.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import nvdiffrast.torch as dr
from torch.utils.data import DataLoader

import experiment_normal_guided_local_alar_correction as alar
from dense_ply_io import write_ply
from score_realdenseface_shape_correction_surface import similarity_transform
from train_realdenseface_generic_dinov2_camera_normal_predictor import FEATURES
from train_realdenseface_topology_regularized_corrector import (
    BASE_REPORT, FS_PATH, OUT_DIR, ProjectedSubjects,
    SCALE_MM, SEED, TARGETS_PATH, VertexViewCorrector, load_records,
    mesh_metrics, predict_metrics, balanced_score, bootstrap, geometry_regularizers,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
REGISTRATIONS = DATA / "RealDenseFace-Ava256" / "registrations"
ASSETS = DATA / "dense-weights" / "realdenseface-flame-assets.npz"
OUTPUT = OUT_DIR / "surface-aware-projected-corrector.json"
MODEL_PATH = OUT_DIR / "surface-aware-projected-corrector-best.pt"
MESH_DIR = OUT_DIR / "surface-aware-projected-corrector-meshes"
ANCHORS = np.asarray([129, 358, 133, 362], dtype=np.int64)
POINTMAP_RES = 128
NOSE_VERTEX_IDS = np.asarray([168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 97,
                              326, 327, 294, 278, 344, 440, 275, 45, 220, 115, 48, 64], dtype=np.int64)


def sample_scan_surface(vertices: np.ndarray, faces: np.ndarray, count: int,
                        seed: int) -> np.ndarray:
    triangles = vertices[faces]
    area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                   triangles[:, 2] - triangles[:, 0]), axis=1) / 2
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(faces), count, p=area / area.sum())
    uv = rng.random((count, 2))
    reflect = uv.sum(axis=1) > 1
    uv[reflect] = 1 - uv[reflect]
    tri = triangles[selected]
    return tri[:, 0] + uv[:, :1] * (tri[:, 1] - tri[:, 0]) + uv[:, 1:] * (tri[:, 2] - tri[:, 0])


def sample_prediction_surface(base: np.ndarray, faces: np.ndarray, count: int,
                              seed: int) -> tuple[np.ndarray, np.ndarray]:
    tri = base[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    rng = np.random.default_rng(seed)
    face_ids = rng.choice(len(faces), count, p=area / area.sum())
    bary = rng.random((count, 3))
    bary /= bary.sum(axis=1, keepdims=True)
    return face_ids.astype(np.int64), bary.astype(np.float32)


class SurfaceSubjects(ProjectedSubjects):
    def __init__(self, records, features, indices, surface_map, faces, target_map,
                 view_pair=None, random_pair=False, view_subset=None, random_view_count=None):
        super().__init__(records, features, indices)
        self.surface_map, self.faces, self.target_map = surface_map, faces, target_map
        self.view_pair, self.random_pair = view_pair, random_pair
        self.view_subset, self.random_view_count = view_subset, random_view_count

    def __getitem__(self, item):
        index = self.indices[item]
        base_item = super().__getitem__(item)
        record = self.records[index]
        if self.random_pair:
            pair = random.choice([(a, b) for a in range(base_item[0].shape[0])
                                  for b in range(a + 1, base_item[0].shape[0])])
            selected_views = pair
        elif self.random_view_count is not None:
            selected_views = tuple(sorted(random.sample(range(base_item[0].shape[0]), self.random_view_count)))
        else:
            selected_views = self.view_subset if self.view_subset is not None else self.view_pair
        if selected_views is not None:
            base_item = (base_item[0][list(selected_views)], base_item[1][list(selected_views)],
                         base_item[2][list(selected_views)], base_item[3][list(selected_views)], *base_item[4:])
        subject = record["subject"]
        tri_ids, bary = sample_prediction_surface(record["base_mm"], self.faces,
                                                   256, 150_000 + subject)
        rot, scale, trans = self.surface_map[subject]["baselineTransform"]
        return (*base_item[:-1],
                torch.from_numpy(self.surface_map[subject]["targetSurface"].astype(np.float32)),
                torch.from_numpy(tri_ids), torch.from_numpy(bary),
                torch.from_numpy(rot.astype(np.float32)), torch.tensor(scale, dtype=torch.float32),
                torch.from_numpy(trans.astype(np.float32)), base_item[-1])


class ProjectedViewSubset(ProjectedSubjects):
    def __init__(self, records, features, indices, views):
        super().__init__(records, features, indices)
        self.views = views

    def __getitem__(self, item):
        row = super().__getitem__(item)
        return (row[0][list(self.views)], row[1][list(self.views)],
                row[2][list(self.views)], row[3][list(self.views)], *row[4:])


def prepare_surfaces(records, target_rows, faces, dense_faces, count: int) -> dict:
    output = {}
    for record in records:
        subject = int(record["subject"])
        target = target_rows[subject]
        registration = np.load(REGISTRATIONS / f"{target['sourceSubject']}.npz", allow_pickle=False)
        frame = np.flatnonzero(registration["frame_ids"].astype(str) == str(target["sourceFrame"]))
        if len(frame) != 1:
            raise ValueError(f"Expected one registered frame for subject {subject}")
        scan_vertices = registration["vertices_world"][int(frame[0])].astype(np.float64)
        scan_surface = sample_scan_surface(scan_vertices, dense_faces, count, 20281300 + subject)
        anchor_target = np.asarray(target["referencePointsWorld"], dtype=np.float64)
        rot, scale, trans = similarity_transform(record["base_mm"][ANCHORS], anchor_target)
        output[subject] = {"targetSurface": scan_surface,
                           "baselineTransform": (rot, scale, trans),
                           "targetAnchors": anchor_target}
    return output


def surface_chamfer(candidate: torch.Tensor, sample_faces: torch.Tensor,
                    bary: torch.Tensor, rot: torch.Tensor, scale: torch.Tensor,
                    trans: torch.Tensor, target: torch.Tensor,
                    faces: torch.Tensor) -> torch.Tensor:
    vertex_ids = faces.long()[sample_faces.long()]
    batch, count = vertex_ids.shape[:2]
    gather_ids = vertex_ids.reshape(batch, -1)
    triangles = candidate.gather(1, gather_ids[:, :, None].expand(-1, -1, 3)).reshape(batch, count, 3, 3)
    sampled = (triangles * bary[:, :, :, None]).sum(dim=2)
    world = scale[:, None, None] * (sampled @ rot) + trans[:, None, :]
    distances = torch.cdist(world, target)
    forward = distances.min(dim=2).values.mean(dim=1)
    backward = distances.min(dim=1).values.mean(dim=1)
    return (forward + backward).mean() / SCALE_MM


def clip_vertices(vertices: torch.Tensor, camera: dict, resolution: int) -> torch.Tensor:
    width, height = int(camera["width"]), int(camera["height"])
    k = np.asarray(camera["K"], dtype=np.float64)
    r = torch.as_tensor(camera["R"], dtype=vertices.dtype, device=vertices.device)
    t = torch.as_tensor(camera["t"], dtype=vertices.dtype, device=vertices.device)
    camera_points = vertices @ r.T + t
    z = camera_points[:, 2].clamp(min=1e-3)
    crop = min(width, height)
    left, top = (width - crop) / 2., (height - crop) / 2.
    scale = resolution / crop
    fx, fy = k[0, 0] * scale, k[1, 1] * scale
    cx, cy = (k[0, 2] - left) * scale, (k[1, 2] - top) * scale
    x = 2 * (fx * camera_points[:, 0] / z + cx) / resolution - 1
    y = 1 - 2 * (fy * camera_points[:, 1] / z + cy) / resolution
    near, far = 1., 5000.
    z_ndc = (far + near) / (far - near) - (2 * far * near) / ((far - near) * z)
    return torch.stack((x * z, y * z, z_ndc * z, z), dim=-1)[None]


def vertex_normals(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    triangles = vertices[faces.long()]
    face_normals = torch.cross(triangles[:, 1] - triangles[:, 0],
                               triangles[:, 2] - triangles[:, 0], dim=1)
    normals = torch.zeros_like(vertices)
    for corner in range(3):
        normals.index_add_(0, faces[:, corner].long(), face_normals)
    return F.normalize(normals, dim=1, eps=1e-8)


def prepare_pointmap_targets(records, target_rows, device) -> dict:
    """Rasterize registered scan positions and normals in the calibrated views."""
    refs = json.loads((DATA / "realdenseface-av256-train" / "reference-ratios.json").read_text(encoding="utf-8"))["subjects"]
    camera_db = json.loads((DATA / "RealDenseFace-Ava256" / "metadata" / "cameras.json").read_text(encoding="utf-8"))
    scan_faces = torch.as_tensor(np.load(ASSETS, allow_pickle=False)["key_region_faces"].astype(np.int32),
                                 dtype=torch.int32, device=device)
    context = dr.RasterizeCudaContext(device=device)
    maps = {}
    for record in records:
        subject = int(record["subject"])
        target = target_rows[subject]
        reference = refs[str(subject)]
        camera_ids = reference.get("camera_ids", [])
        camera_views = reference.get("camera_views") or [{"camera_id": cid} for cid in camera_ids]
        if len(camera_views) != 5:
            raise ValueError(f"Expected five calibrated point-map cameras for subject {subject}")
        registration = np.load(REGISTRATIONS / f"{target['sourceSubject']}.npz", allow_pickle=False)
        frame = np.flatnonzero(registration["frame_ids"].astype(str) == str(target["sourceFrame"]))
        if len(frame) != 1:
            raise ValueError(f"Expected one scan frame for subject {subject}")
        scan = torch.as_tensor(registration["vertices_world"][int(frame[0])].astype(np.float32),
                               dtype=torch.float32, device=device)
        normals = vertex_normals(scan, scan_faces)
        subject_maps = []
        for view in camera_views:
            camera = dict(camera_db[target["sourceSubject"]][str(view["camera_id"])])
            clip = clip_vertices(scan, camera, POINTMAP_RES)
            rast, _ = dr.rasterize(context, clip, scan_faces,
                                   resolution=[POINTMAP_RES, POINTMAP_RES])
            pointmap, _ = dr.interpolate(scan[None], rast, scan_faces)
            normalmap, _ = dr.interpolate(normals[None], rast, scan_faces)
            valid = (rast[..., 3:4] > 0).to(torch.float16)
            subject_maps.append((pointmap[0].half(), F.normalize(normalmap[0], dim=-1, eps=1e-8).half(), valid[0]))
        maps[subject] = (camera_db[target["sourceSubject"]], camera_views, subject_maps)
    return maps, context, scan_faces


def pointmap_loss(candidate: torch.Tensor, subject_ids, rotations: torch.Tensor,
                  scales: torch.Tensor, translations: torch.Tensor, pointmaps: dict,
                  context, mesh_faces: torch.Tensor, scan_faces: torch.Tensor,
                  device: torch.device, nasal_weight: float = 0.0,
                  nasal_only: bool = False) -> torch.Tensor:
    losses = []
    raster_faces = mesh_faces.to(dtype=torch.int32)
    for i, subject_raw in enumerate(subject_ids):
        subject = int(subject_raw)
        camera_db, camera_views, targets = pointmaps[subject]
        world = scales[i] * (candidate[i] @ rotations[i]) + translations[i]
        mesh_normals = vertex_normals(world, mesh_faces)
        for camera_view, (target_points, target_normals, target_valid) in zip(camera_views, targets, strict=True):
            camera = dict(camera_db[str(camera_view["camera_id"])])
            clip = clip_vertices(world, camera, POINTMAP_RES)
            rast, _ = dr.rasterize(context, clip, raster_faces,
                                   resolution=[POINTMAP_RES, POINTMAP_RES])
            pred_points, _ = dr.interpolate(world[None], rast, raster_faces)
            pred_normals, _ = dr.interpolate(mesh_normals[None], rast, raster_faces)
            overlap = (target_valid[None] > 0) & (rast[..., 3:4] > 0)
            if not bool(overlap.any()):
                continue
            target_points_f = target_points[None].to(dtype=pred_points.dtype)
            target_normals_f = target_normals[None].to(dtype=pred_normals.dtype)
            point_error = (pred_points - target_points_f).abs().sum(-1, keepdim=True) / SCALE_MM
            normal_dot = (F.normalize(pred_normals, dim=-1, eps=1e-8) * target_normals_f).sum(-1, keepdim=True).abs()
            normal_error = 1 - normal_dot.clamp(0, 1)
            weights = overlap.to(dtype=point_error.dtype)
            count = weights.sum().clamp(min=1)
            dense_loss = (point_error * weights).sum() / count + 0.1 * (normal_error * weights).sum() / count
            if nasal_weight > 0 or nasal_only:
                # Smooth ROI around the projected nasal bridge/tip/alar vertices.
                # The ROI is defined from the predicted mesh and normalized by projected IOD.
                px = (clip[0, :, 0] / clip[0, :, 3].clamp(min=1e-8) + 1) * (POINTMAP_RES / 2)
                py = (1 - clip[0, :, 1] / clip[0, :, 3].clamp(min=1e-8)) * (POINTMAP_RES / 2)
                nose_ids = torch.as_tensor([168, 4, 2, 98, 327], dtype=torch.long, device=device)
                eye_ids = torch.as_tensor([133, 362], dtype=torch.long, device=device)
                center_x, center_y = px[nose_ids].mean(), py[nose_ids].mean()
                iod = torch.linalg.vector_norm(torch.stack([px[eye_ids[0]] - px[eye_ids[1]],
                                                            py[eye_ids[0]] - py[eye_ids[1]]])).clamp(min=4.)
                yy, xx = torch.meshgrid(torch.arange(POINTMAP_RES, device=device, dtype=px.dtype),
                                        torch.arange(POINTMAP_RES, device=device, dtype=px.dtype), indexing="ij")
                roi = torch.exp(-0.5 * (((xx - center_x) / (0.55 * iod)).square() +
                                        ((yy - center_y) / (0.70 * iod)).square()))[None, ..., None]
                nasal_weights = weights * roi
                nasal_count = nasal_weights.sum().clamp(min=1)
                nasal_loss = ((point_error + 0.1 * normal_error) * nasal_weights).sum() / nasal_count
                if nasal_only:
                    losses.append(nasal_loss)
                else:
                    losses.append(dense_loss + nasal_weight * nasal_loss)
            else:
                losses.append(dense_loss)
    return torch.stack(losses).mean() if losses else candidate.sum() * 0


def nose_part_reprojection_loss(candidate: torch.Tensor, subject_ids, rotations: torch.Tensor,
                                scales: torch.Tensor, translations: torch.Tensor,
                                pointmaps: dict, nose_masks: dict, context,
                                mesh_faces: torch.Tensor, device: torch.device) -> torch.Tensor:
    """PRDL-style screen-space nose-part descriptor loss against FaRL masks."""
    losses = []
    raster_faces = mesh_faces.to(dtype=torch.int32)
    nose_ids = torch.as_tensor(NOSE_VERTEX_IDS, dtype=torch.long, device=device)
    nose_face_mask = (torch.isin(mesh_faces.long(), nose_ids).sum(dim=1) >= 2)
    nose_faces = mesh_faces.long()[nose_face_mask]
    axis = torch.linspace(8., POINTMAP_RES - 8., 8, dtype=candidate.dtype, device=device)
    anchor_y, anchor_x = torch.meshgrid(axis, axis, indexing="ij")
    anchors = torch.stack((anchor_x.reshape(-1), anchor_y.reshape(-1)), dim=1)
    for batch_i, subject_raw in enumerate(subject_ids):
        subject = int(subject_raw)
        camera_db, camera_views, targets = pointmaps[subject]
        mask_views = nose_masks[subject]
        world = scales[batch_i] * (candidate[batch_i] @ rotations[batch_i]) + translations[batch_i]
        for view_i, (camera_view, target_data) in enumerate(zip(camera_views, targets, strict=True)):
            camera = dict(camera_db[str(camera_view["camera_id"])])
            clip = clip_vertices(world, camera, POINTMAP_RES)
            rast, _ = dr.rasterize(context, clip, raster_faces,
                                   resolution=[POINTMAP_RES, POINTMAP_RES])
            visible_ids = torch.unique(rast[..., 3].to(torch.int64))
            visible_ids = visible_ids[visible_ids > 0] - 1
            if visible_ids.numel() == 0:
                continue
            face_indices = torch.nonzero(nose_face_mask, as_tuple=False).flatten()
            visible_nose_faces = nose_faces[torch.isin(face_indices, visible_ids)]
            if visible_nose_faces.numel() == 0:
                continue
            target_mask = torch.as_tensor(mask_views[view_i] > 0, dtype=torch.bool, device=device)
            target_valid = target_data[2][..., 0] > 0
            target_coords = torch.nonzero(target_mask & target_valid, as_tuple=False)
            if target_coords.shape[0] < 16:
                continue
            target_points = torch.stack((target_coords[:, 1], target_coords[:, 0]), dim=1).to(candidate.dtype)
            clip_points = clip[0]
            projected = torch.stack(((clip_points[:, 0] / clip_points[:, 3].clamp(min=1e-8) + 1) * (POINTMAP_RES / 2),
                                     (1 - clip_points[:, 1] / clip_points[:, 3].clamp(min=1e-8)) * (POINTMAP_RES / 2)), dim=1)
            triangles = projected[visible_nose_faces]
            a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
            predicted_points = torch.cat((a, b, c, (a + b) * .5, (b + c) * .5,
                                          (c + a) * .5, (a + b + c) / 3), dim=0)
            iod = torch.linalg.vector_norm(projected[133] - projected[362]).clamp(min=4.)
            pred_dist = torch.cdist(anchors, predicted_points)
            target_dist = torch.cdist(anchors, target_points)
            pred_desc = torch.stack((pred_dist.min(dim=1).values,
                                     pred_dist.mean(dim=1), pred_dist.max(dim=1).values), dim=1) / iod
            target_desc = torch.stack((target_dist.min(dim=1).values,
                                       target_dist.mean(dim=1), target_dist.max(dim=1).values), dim=1) / iod
            losses.append(F.smooth_l1_loss(pred_desc, target_desc, beta=.05))
    return torch.stack(losses).mean() if losses else candidate.sum() * 0


def eval_early_surface(model, loader, device, faces: torch.Tensor) -> float:
    model.eval()
    candidate, baseline = [], []
    with torch.inference_mode():
        for batch in loader:
            feat, grid, visible, direction, pos, base, target, target_surface, sample_faces, bary, rot, scale, trans, _ = batch
            feat, grid, visible = feat.to(device), grid.to(device), visible.to(device)
            direction, pos, base = direction.to(device), pos.to(device), base.to(device)
            target_surface, sample_faces, bary = target_surface.to(device), sample_faces.to(device), bary.to(device)
            rot, scale, trans = rot.to(device), scale.to(device), trans.to(device)
            delta = model(feat, grid, visible, direction, pos) * SCALE_MM
            candidate_vertices = base + delta
            candidate.append(float(surface_chamfer(candidate_vertices, sample_faces, bary,
                                                   rot, scale, trans, target_surface, faces).cpu()))
            baseline.append(float(surface_chamfer(base, sample_faces, bary,
                                                  rot, scale, trans, target_surface, faces).cpu()))
    return float(np.mean(candidate) / max(np.mean(baseline), 1e-8))


def main() -> None:
    parser = __import__("argparse").ArgumentParser(description=__doc__)
    parser.add_argument("--surface-loss-weight", type=float, default=0.1)
    parser.add_argument("--surface-points", type=int, default=512)
    parser.add_argument("--edge-smooth-weight", type=float, default=0.25)
    parser.add_argument("--triangle-validity-weight", type=float, default=2.0,
                        help="weight on collapse, flip and >10x triangle-area penalties")
    parser.add_argument("--triangle-validity-top-fraction", type=float, default=0.0,
                        help="0 uses the historical all-face mean; positive values focus the penalty on the worst triangles per mesh")
    parser.add_argument("--nose-correspondence-weight", type=float, default=0.0,
                        help="additional registered-scan corresponding-vertex loss weight on the predefined nose bridge/tip/alar vertices")
    parser.add_argument("--nose-correspondence-falloff-rings", type=int, default=0,
                        help="include this many mesh-adjacency rings around the nose vertices with linearly decayed extra supervision")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=MODEL_PATH)
    parser.add_argument("--mesh-dir", type=Path, default=MESH_DIR)
    parser.add_argument("--two-view", action="store_true",
                        help="randomly train on two of five views and select/evaluate fixed views 0 and 4")
    parser.add_argument("--three-view", action="store_true",
                        help="randomly train on three of five views and select/evaluate fixed views 0, 2 and 4")
    parser.add_argument("--pointmap-loss-weight", type=float, default=0.,
                        help="weight of calibrated rendered scan point-map plus normal loss")
    parser.add_argument("--nasal-pointmap-weight", type=float, default=0.,
                        help="additional smooth nose-ROI point-map and normal loss weight")
    parser.add_argument("--nose-segmentation-loss-weight", type=float, default=0.,
                        help="weight of visibility-filtered PRDL-style nose contour descriptor loss")
    parser.add_argument("--nose-segmentation-mask-cache", type=Path,
                        default=DATA / "farl-realdenseface-nose-masks.npz")
    parser.add_argument("--init-checkpoint", type=Path,
                        default=OUT_DIR / "surface-aware-projected-corrector-area-guard5-best.pt")
    args = parser.parse_args()
    if args.two_view and args.three_view:
        parser.error("--two-view and --three-view are mutually exclusive")
    view_count = 2 if args.two_view else (3 if args.three_view else 5)
    fixed_views = (0, 4) if view_count == 2 else ((0, 2, 4) if view_count == 3 else None)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA required")
    records, _, _, _ = load_records()
    targets = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))["datasets"]
    train_targets = {int(r["subject"]): r for r in targets["train"]["rows"]}
    val_targets = {int(r["subject"]): r for r in targets["validation"]["rows"]}
    fs_json = json.loads(FS_PATH.read_text(encoding="utf-8"))
    faces = np.asarray(fs_json["triangles"], dtype=np.int64).reshape(-1, 3)
    dense_faces = np.load(ASSETS, allow_pickle=False)["faces"].astype(np.int64)
    train_records = [r for r in records if r["split"] == "train"]
    early_records = [r for r in train_records if r["subject"] % 5 == 0]
    train_surface = prepare_surfaces(train_records, train_targets, faces, dense_faces, args.surface_points)
    pointmaps = pointmap_context = scan_faces = None
    if args.pointmap_loss_weight > 0 or args.nasal_pointmap_weight > 0 or args.nose_segmentation_loss_weight > 0:
        pointmaps, pointmap_context, scan_faces = prepare_pointmap_targets(train_records, train_targets, device)
    nose_masks = None
    if args.nose_segmentation_loss_weight > 0:
        mask_path = args.nose_segmentation_mask_cache if args.nose_segmentation_mask_cache.is_absolute() else ROOT / args.nose_segmentation_mask_cache
        with np.load(mask_path, allow_pickle=False) as archive:
            mask_subjects = archive["subjects"].astype(np.int64)
            masks = archive["masks"].astype(np.uint8)
        if masks.shape[1:] != (5, POINTMAP_RES, POINTMAP_RES):
            raise ValueError(f"Unexpected FaRL nose mask shape {masks.shape}")
        nose_masks = {int(subject): masks[i] for i, subject in enumerate(mask_subjects)}
        required = {int(r["subject"]) for r in train_records}
        missing = sorted(required - set(nose_masks))
        if missing:
            raise ValueError(f"FaRL nose mask cache missing training subjects: {missing[:8]}")
    early_surface = {s: train_surface[s] for s in (r["subject"] for r in early_records)}
    train_indices = np.asarray([i for i, r in enumerate(records)
                                if r["split"] == "train" and r["subject"] % 5 != 0], dtype=np.int64)
    early_indices = np.asarray([i for i, r in enumerate(records)
                               if r["split"] == "train" and r["subject"] % 5 == 0], dtype=np.int64)
    features = np.load(FEATURES, mmap_mode="r")
    train_loader = DataLoader(SurfaceSubjects(records, features, train_indices, train_surface,
                                              faces, train_targets,
                                              random_pair=args.two_view,
                                              random_view_count=(view_count if view_count < 5 and not args.two_view else None)), batch_size=2,
                              shuffle=True, num_workers=0, pin_memory=True)
    early_loader = DataLoader(SurfaceSubjects(records, features, early_indices, early_surface,
                                              faces, train_targets, view_subset=fixed_views), batch_size=2,
                             shuffle=False, num_workers=0)
    model = VertexViewCorrector().to(device)
    if view_count < 5:
        init_checkpoint = args.init_checkpoint if args.init_checkpoint.is_absolute() else ROOT / args.init_checkpoint
        model.load_state_dict(torch.load(init_checkpoint, map_location=device, weights_only=True))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=.5, patience=3)
    face_tensor = torch.as_tensor(faces, dtype=torch.long, device=device)
    nose_weights = np.zeros(int(faces.max()) + 1, dtype=np.float32)
    nose_weights[NOSE_VERTEX_IDS] = 1.0
    if args.nose_correspondence_falloff_rings > 0:
        adjacency = [set() for _ in range(len(nose_weights))]
        for tri in faces:
            for u, v in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                adjacency[int(u)].add(int(v)); adjacency[int(v)].add(int(u))
        frontier = set(int(v) for v in NOSE_VERTEX_IDS)
        visited = set(frontier)
        for ring in range(1, args.nose_correspondence_falloff_rings + 1):
            frontier = {neighbor for vertex in frontier for neighbor in adjacency[vertex]} - visited
            for vertex in frontier:
                nose_weights[vertex] = 1.0 - ring / (args.nose_correspondence_falloff_rings + 1.0)
            visited.update(frontier)
    nose_vertex_tensor = torch.as_tensor(np.flatnonzero(nose_weights > 0), dtype=torch.long, device=device)
    nose_weight_tensor = torch.as_tensor(nose_weights[nose_vertex_tensor.cpu().numpy()], dtype=torch.float32, device=device)
    best, best_epoch, stale, history = float("inf"), 0, 0, []
    for epoch in range(1, 61):
        model.train(); losses = []; segmentation_losses = []
        for batch in train_loader:
            feat, grid, visible, direction, pos, base, target, target_surface, sample_faces, bary, rot, scale, trans, _ = batch
            feat, grid, visible = feat.to(device), grid.to(device), visible.to(device)
            direction, pos, base, target = direction.to(device), pos.to(device), base.to(device), target.to(device)
            target_surface, sample_faces, bary = target_surface.to(device), sample_faces.to(device), bary.to(device)
            rot, scale, trans = rot.to(device), scale.to(device), trans.to(device)
            pred = model(feat, grid, visible, direction, pos)
            smooth, validity = geometry_regularizers(
                pred, base, face_tensor, validity_top_fraction=args.triangle_validity_top_fraction)
            cand = base + pred * SCALE_MM
            loss_surface = surface_chamfer(cand, sample_faces, bary, rot, scale, trans,
                                           target_surface, face_tensor)
            target_delta = (target - base) / SCALE_MM
            loss_correspondence = F.smooth_l1_loss(pred, target_delta, beta=.1)
            if args.nose_correspondence_weight > 0:
                nose_error = F.smooth_l1_loss(
                    pred.index_select(1, nose_vertex_tensor),
                    target_delta.index_select(1, nose_vertex_tensor), beta=.1, reduction="none").mean(dim=2)
                nose_correspondence = (nose_error * nose_weight_tensor[None]).sum() / (nose_weight_tensor.sum() * pred.shape[0])
            else:
                nose_correspondence = pred.sum() * 0
            loss = (loss_correspondence + args.nose_correspondence_weight * nose_correspondence +
                    1e-4 * pred.square().mean() + args.edge_smooth_weight * smooth +
                    args.triangle_validity_weight * validity +
                    args.surface_loss_weight * loss_surface)
            if args.pointmap_loss_weight > 0 or args.nasal_pointmap_weight > 0:
                subject_ids = batch[-1]
                loss_pointmap = pointmap_loss(cand, subject_ids, rot, scale, trans,
                                              pointmaps, pointmap_context, face_tensor,
                                              scan_faces, device, args.nasal_pointmap_weight)
                loss = loss + args.pointmap_loss_weight * loss_pointmap
            if args.nose_segmentation_loss_weight > 0:
                loss_segmentation = nose_part_reprojection_loss(
                    cand, batch[-1], rot, scale, trans, pointmaps, nose_masks,
                    pointmap_context, face_tensor, device)
                loss = loss + args.nose_segmentation_loss_weight * loss_segmentation
                segmentation_losses.append(float(loss_segmentation.detach().item()))
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
            losses.append(float(loss.item()))
        early_projected = (ProjectedViewSubset(records, features, early_indices, fixed_views)
                           if fixed_views else ProjectedSubjects(records, features, early_indices))
        metric_pred = predict_metrics(model, DataLoader(early_projected,
                                                        batch_size=2, shuffle=False, num_workers=0),
                                      device, records, early_indices)
        early_rows = [{"subject": s, **r["candidateMetrics"]} for s, r in metric_pred.items()]
        base_rows = [{"subject": s, **r["baselineMetrics"]} for s, r in metric_pred.items()]
        balanced = balanced_score(early_rows, base_rows)
        surface_ratio = eval_early_surface(model, early_loader, device, face_tensor)
        score = (balanced + surface_ratio) / 2.
        scheduler.step(score)
        history.append({"epoch": epoch, "trainLoss": float(np.mean(losses)),
                        "noseSegmentationLoss": float(np.mean(segmentation_losses)) if segmentation_losses else None,
                        "earlyBalancedRelativeScore": balanced,
                        "earlySurfaceChamferRatio": surface_ratio, "selectionScore": score})
        seg_note = f"; nosePRDL {np.mean(segmentation_losses):.5f}" if segmentation_losses else ""
        print(f"epoch {epoch:02d}: loss {np.mean(losses):.5f}{seg_note}; measurements {balanced:.4f}; surface {surface_ratio:.4f}; score {score:.4f}", flush=True)
        if score < best - 1e-4:
            best, best_epoch, stale = score, epoch, 0
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            temp = args.checkpoint.with_suffix(args.checkpoint.suffix + ".tmp")
            torch.save(model.state_dict(), temp); os.replace(temp, args.checkpoint)
        else:
            stale += 1
        if stale >= 9:
            break
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    val_indices = np.asarray([i for i, r in enumerate(records) if r["split"] == "validation"], dtype=np.int64)
    val_projected = (ProjectedViewSubset(records, features, val_indices, fixed_views)
                     if fixed_views else ProjectedSubjects(records, features, val_indices))
    val_pred = predict_metrics(model, DataLoader(val_projected,
                                                batch_size=2, shuffle=False, num_workers=0),
                               device, records, val_indices)
    val_ids = sorted(val_pred)
    report_map = {int(r["subject"]): r for r in json.loads(BASE_REPORT.read_text(encoding="utf-8"))["rows"]}
    target_val = {int(r["subject"]): r for r in targets["validation"]["rows"]}
    region_faces = np.load(ASSETS, allow_pickle=False)["key_region_faces"].astype(np.int64)
    val_rows = [report_map[s] for s in val_ids]
    val_surfaces = alar.load_surfaces(val_rows, target_val, faces, region_faces)
    candidates_world, baseline_world = {}, {}
    quality = {k: 0 for k in ("degenerate", "orientationFlips", "areaRatioBelow0_1", "areaRatioAbove10")}
    args.mesh_dir.mkdir(parents=True, exist_ok=True)
    for subject in val_ids:
        candidate = val_pred[subject]["candidate"]
        anchors = np.asarray(target_val[subject]["referencePointsWorld"], dtype=np.float64)
        rot, scale, trans = similarity_transform(candidate[ANCHORS], anchors)
        candidates_world[subject] = scale * candidate @ rot + trans
        baseline_world[subject] = np.asarray(report_map[subject]["faceStudioPositionsMm"], dtype=np.float64).reshape(468, 3)
        q = alar.mesh_quality(val_pred[subject]["baseline"], candidate, faces)
        for key in quality: quality[key] += q[key]
        write_ply(args.mesh_dir / f"validation-{subject:03d}.ply", SimpleNamespace(vertices=candidate / 10., triangles=faces))
    cand_surface = alar.score_surfaces(val_rows, candidates_world, faces, val_surfaces)
    base_surface = alar.score_surfaces(val_rows, baseline_world, faces, val_surfaces)
    whole = np.asarray([r["wholeSurface"]["mean_mm"] for r in cand_surface])
    base_whole = np.asarray([r["wholeSurface"]["mean_mm"] for r in base_surface])
    face = np.asarray([r["faceRegionSurface"]["mean_mm"] for r in cand_surface])
    base_face = np.asarray([r["faceRegionSurface"]["mean_mm"] for r in base_surface])
    results = {
        "method": "projected-vertex corrector with dense scan point-map and PRDL-style visible nose-part projection supervision" if args.nose_segmentation_loss_weight > 0 else ("projected-vertex feature corrector with corresponding-vertex, mesh-validity, and nasal ROI point-map/normal losses" if args.nasal_pointmap_weight > 0 else "projected-vertex feature corrector with corresponding-vertex, mesh-validity and dense registered scan-surface losses"),
        "viewsPerInput": view_count,
        "trainingViewSampling": (f"random subset of {view_count} among five calibrated views; fixed validation subset {fixed_views}"
                                 if view_count < 5 else "all five calibrated views"),
        "trainingSubjects": len(train_indices), "earlyStopSubjects": len(early_indices), "validationSubjects": len(val_ids),
        "surfaceLossWeight": args.surface_loss_weight, "surfacePointsPerScan": args.surface_points,
        "edgeSmoothWeight": args.edge_smooth_weight,
        "triangleValidityWeight": args.triangle_validity_weight,
        "triangleValidityTopFraction": args.triangle_validity_top_fraction,
        "noseCorrespondenceWeight": args.nose_correspondence_weight,
        "noseCorrespondenceFalloffRings": args.nose_correspondence_falloff_rings,
        "pointmapLossWeight": args.pointmap_loss_weight,
        "nasalPointmapLossWeight": args.nasal_pointmap_weight,
        "noseSegmentationLossWeight": args.nose_segmentation_loss_weight,
        "bestEpoch": best_epoch, "bestEarlySelectionScore": best, "history": history,
        "selectionObjective": "mean of the balanced relative landmark/shape metric and symmetric sampled surface Chamfer ratio on subject-disjoint early-stop identities; segmentation loss is not part of selection",
        "validationMetrics": {"wholeSurface": {"candidateMeanMm": float(whole.mean()), "baselineMeanMm": float(base_whole.mean()), "paired": bootstrap(whole, base_whole, 20281361)},
                              "faceRegion": {"candidateMeanMm": float(face.mean()), "baselineMeanMm": float(base_face.mean()), "paired": bootstrap(face, base_face, 20281362)},
                              "perSubject": {str(s): val_pred[s]["candidateMetrics"] for s in val_ids}},
        "meshQuality": quality,
    }
    out = args.output if args.output.is_absolute() else ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
