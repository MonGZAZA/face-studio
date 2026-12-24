"""Research-only normal-guided refinement of frozen Face Studio meshes.

The camera-normal network supplies RGB-only predictions and FaRL masks. Scan
geometry is used only for the established four-anchor alignment and final
surface scoring, never in the optimizer loss. This initial run is a feasibility
pilot: optimizer weights are fixed here and must be selected on training IDs
before any validation result can be treated as confirmatory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import nvdiffrast.torch as dr
from scipy.spatial import cKDTree
from torch import nn
from torch.utils.data import DataLoader

from train_realdenseface_camera_normal_predictor import CameraNormalUNet, FaceViews, OUTPUT, ROOT
from score_realdenseface_shape_correction_surface import sample_surface, surface_metrics, similarity_transform
from score_realdenseface_shape_correction_surface import bootstrap
from score_dense_benchmark import reference_anchors, vgg_reference
from dense_ply_io import read_ply, write_ply


DATA = Path("research-data")
BENCH = DATA / "realdenseface-av256-validation"
FS_PATH = DATA / "realdenseface-face-studio-meshes.json"
REF_PATH = BENCH / "reference-ratios.json"
CAMERAS_PATH = DATA / "RealDenseFace-Ava256" / "metadata" / "cameras.json"
REGISTRATIONS = DATA / "RealDenseFace-Ava256" / "registrations"
RES = 256
ANCHORS = np.asarray([129, 358, 133, 362], dtype=np.int64)


def read_ascii_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = path.read_text(encoding="ascii").splitlines()
    if lines[0] != "ply" or lines[1] != "format ascii 1.0":
        raise ValueError(f"Expected ASCII PLY: {path}")
    vertex_count = int(next(line for line in lines if line.startswith("element vertex ")).split()[-1])
    face_count = int(next(line for line in lines if line.startswith("element face ")).split()[-1])
    start = lines.index("end_header") + 1
    vertices = np.asarray([[float(v) for v in line.split()[:3]] for line in lines[start:start+vertex_count]])
    faces = np.asarray([[int(v) for v in line.split()[1:4]] for line in lines[start+vertex_count:start+vertex_count+face_count]], dtype=np.int64)
    return vertices, faces


def render_clip(vertices: torch.Tensor, R: torch.Tensor, t: torch.Tensor, K: torch.Tensor,
                width: int, height: int) -> torch.Tensor:
    crop = min(width, height)
    left, top = (width - crop) // 2, (height - crop) // 2
    scale = RES / crop
    fx, fy = K[0, 0] * scale, K[1, 1] * scale
    cx, cy = (K[0, 2] - left) * scale, (K[1, 2] - top) * scale
    camera = vertices @ R.T + t
    z = camera[:, 2].clamp(min=1e-3)
    x = 2 * (fx * camera[:, 0] / z + cx) / RES - 1
    y = 1 - 2 * (fy * camera[:, 1] / z + cy) / RES
    near, far = 1.0, 5000.0
    z_ndc = (far + near) / (far - near) - (2 * far * near) / ((far - near) * z)
    return torch.stack((x * z, y * z, z_ndc * z, z), dim=-1)[None]


def vertex_normals(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    tri = vertices[faces]
    fn = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)
    out = torch.zeros_like(vertices)
    for corner in range(3):
        out.index_add_(0, faces[:, corner], fn)
    return F.normalize(out, dim=1, eps=1e-8)


def suppress_nasal_updates(initial: np.ndarray, refined: np.ndarray, sigma_iod: float) -> np.ndarray:
    if sigma_iod < 0:
        raise ValueError("nasal suppression sigma must be nonnegative")
    if sigma_iod == 0:
        return refined
    controls = np.asarray((129, 358, 133, 362, 168, 4, 2), dtype=np.int64)
    distances = np.linalg.norm(initial[:, None, :] - initial[controls][None, :, :], axis=2)
    distance_to_controls = distances.min(axis=1)
    iod = float(np.linalg.norm(initial[133] - initial[362]))
    phase = np.clip(distance_to_controls / max(sigma_iod * iod, 1e-8), 0., 1.)
    gate = .5 - .5 * np.cos(np.pi * phase)
    return initial + (refined - initial) * gate[:, None]


def refine(ctx, initial: np.ndarray, faces_np: np.ndarray, normal_maps: np.ndarray,
           masks: np.ndarray, cameras: list[dict], size_hw: list[tuple[int, int]],
           device: torch.device, view_weight_alpha: float = 0., orientation_weight: float = 0.,
           orientation_final_projection: bool = False, learning_rate: float = 0.08,
           normal_robust_threshold_degrees: float = 0., ratio_preservation_weight: float = 0.):
    faces = torch.as_tensor(faces_np, dtype=torch.int32, device=device)
    base = torch.as_tensor(initial, dtype=torch.float32, device=device)
    base_nose_ratio_log = torch.log(
        torch.linalg.vector_norm(base[129] - base[358]).clamp(min=1e-6) /
        torch.linalg.vector_norm(base[133] - base[362]).clamp(min=1e-6))
    delta = nn.Parameter(torch.zeros_like(base))
    face_long = faces.to(torch.long)
    tri_edges = torch.unique(torch.cat((face_long[:, [0, 1]], face_long[:, [1, 2]], face_long[:, [2, 0]])), dim=0)
    base_tri = base[face_long]
    base_cross = torch.cross(base_tri[:, 1] - base_tri[:, 0], base_tri[:, 2] - base_tri[:, 0], dim=1)
    base_twice_area = base_cross.norm(dim=1).clamp(min=1e-8)
    base_unit_normal = F.normalize(base_cross, dim=1, eps=1e-8)
    pred_normals = torch.as_tensor(normal_maps, dtype=torch.float32, device=device)
    target_masks = torch.as_tensor(masks, dtype=torch.float32, device=device)
    matrices = [(torch.as_tensor(c["R"], dtype=torch.float32, device=device),
                 torch.as_tensor(c["t"], dtype=torch.float32, device=device),
                 torch.as_tensor(c["K"], dtype=torch.float32, device=device), w, h)
                for c, (w, h) in zip(cameras, size_hw)]
    optimizer = torch.optim.Adam([delta], lr=learning_rate)
    history = []
    for step in range(180):
        optimizer.zero_grad(set_to_none=True)
        vertices = base + delta
        normals = vertex_normals(vertices, face_long)
        normal_loss, mask_loss = [], []
        for i, (R, t, K, width, height) in enumerate(matrices):
            clip = render_clip(vertices, R, t, K, width, height)
            rast, _ = dr.rasterize(ctx, clip, faces, resolution=[RES, RES])
            interp, _ = dr.interpolate(normals[None], rast, faces)
            valid = rast[..., 3:4] > 0
            dots = (F.normalize(interp, dim=-1, eps=1e-8) * pred_normals[i:i+1].permute(0, 2, 3, 1)).sum(-1, keepdim=True).clamp(-1, 1)
            if normal_robust_threshold_degrees > 0:
                # Tukey-style reliability suppresses normal pixels that strongly
                # disagree with the current cross-view surface hypothesis.
                # The threshold is selected using training identities only.
                angle = torch.acos(dots.clamp(-1. + 1e-6, 1. - 1e-6))
                threshold = np.deg2rad(normal_robust_threshold_degrees)
                scaled = angle / threshold
                robust = torch.square(torch.clamp(1. - scaled.square(), min=0.))
            else:
                robust = 1.
            if view_weight_alpha > 0:
                view_direction = -R.T[:, 2]
                facing = (pred_normals[i:i+1] * view_direction[None, :, None, None]).sum(1)[..., None].clamp(0, 1)
                confidence = (torch.exp(view_weight_alpha * facing) - 1.) / (np.exp(view_weight_alpha) - 1.)
            else:
                confidence = 1.
            weights = target_masks[i:i+1, :, :, None] * valid * confidence * robust
            normal_loss.append(((1 - dots) * weights).sum() / weights.sum().clamp(min=1))
            silhouette = valid.float()
            mask_loss.append(F.binary_cross_entropy(silhouette.clamp(1e-5, 1-1e-5), target_masks[i:i+1, :, :, None]))
        edge_delta = delta[tri_edges[:, 0]] - delta[tri_edges[:, 1]]
        prior = (delta.square().sum(1).mean() / 100.)
        smooth = edge_delta.square().sum(1).mean() / 25.
        current_tri = vertices[face_long]
        current_cross = torch.cross(current_tri[:, 1] - current_tri[:, 0],
                                    current_tri[:, 2] - current_tri[:, 0], dim=1)
        signed_area_ratio = (current_cross * base_unit_normal).sum(1) / base_twice_area
        orientation = F.relu(.1 - signed_area_ratio).square().mean()
        loss_n = torch.stack(normal_loss).mean()
        loss_m = torch.stack(mask_loss).mean()
        current_nose_ratio_log = torch.log(
            torch.linalg.vector_norm(vertices[129] - vertices[358]).clamp(min=1e-6) /
            torch.linalg.vector_norm(vertices[133] - vertices[362]).clamp(min=1e-6))
        ratio_preservation = (current_nose_ratio_log - base_nose_ratio_log).square()
        loss = (loss_n + refine.silhouette_weight * loss_m + refine.displacement_weight * prior +
                refine.smoothness_weight * smooth + orientation_weight * orientation +
                ratio_preservation_weight * ratio_preservation)
        loss.backward()
        optimizer.step()
        if step % 30 == 0 or step == 179:
            history.append({"step": step, "total": float(loss.detach()), "normal": float(loss_n.detach()),
                            "silhouette": float(loss_m.detach()), "rms_displacement_mm": float(delta.detach().norm(dim=1).square().mean().sqrt())})
    final_delta = delta.detach().clone()
    diagnostics = {"enabled": orientation_final_projection, "violating_triangles_before": 0,
                   "local_contraction_passes": 0, "projection_fallback": False}
    if orientation_final_projection:
        def area_ratios(candidate_delta):
            candidate_tri = (base + candidate_delta)[face_long]
            candidate_cross = torch.cross(candidate_tri[:, 1] - candidate_tri[:, 0],
                                          candidate_tri[:, 2] - candidate_tri[:, 0], dim=1)
            unsigned = candidate_cross.norm(dim=1) / base_twice_area
            signed = (candidate_cross * base_unit_normal).sum(1) / base_twice_area
            return signed, unsigned

        trial_delta = final_delta
        initial_signed, initial_unsigned = area_ratios(trial_delta)
        initial_bad = (initial_signed < .1) | (initial_unsigned < .1) | (initial_unsigned > 10.)
        diagnostics["violating_triangles_before"] = int(initial_bad.sum().item())
        accepted = False
        for projection_pass in range(100):
            trial_signed, trial_unsigned = area_ratios(trial_delta)
            bad_triangles = ((trial_signed < .1) | (trial_unsigned < .1) |
                             (trial_unsigned > 10.))
            if not bool(bad_triangles.any()):
                diagnostics["local_contraction_passes"] = projection_pass
                accepted = True
                final_delta = trial_delta
                break
            bad_vertices = torch.unique(face_long[bad_triangles].reshape(-1))
            trial_delta = trial_delta.clone()
            trial_delta[bad_vertices] *= .5
        if not accepted:
            # The original mesh is valid and is a deterministic safe fallback.
            diagnostics["local_contraction_passes"] = 100
            diagnostics["projection_fallback"] = True
            final_delta = torch.zeros_like(final_delta)
    return (base + final_delta).detach().cpu().numpy(), history, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--max-subjects", type=int, default=0)
    parser.add_argument("--silhouette-weight", type=float, default=0.15)
    parser.add_argument("--displacement-weight", type=float, default=0.08)
    parser.add_argument("--smoothness-weight", type=float, default=0.025)
    parser.add_argument("--view-weight-alpha", type=float, default=0.)
    parser.add_argument("--orientation-weight", type=float, default=0.)
    parser.add_argument("--orientation-final-projection", action="store_true",
                        help="After unconstrained optimization, contract only vertices in offending triangles until their area ratio is within [0.1, 10]")
    parser.add_argument("--normal-robust-threshold-degrees", type=float, default=0.,
                        help="Tukey-style angular reliability threshold for normal pixels; 0 keeps the original loss")
    parser.add_argument("--ratio-preservation-weight", type=float, default=0.,
                        help="Penalize log nose-width/inner-canthal ratio change from the initial mesh (no scan labels used)")
    parser.add_argument("--nasal-suppression-sigma-iod", type=float, default=0.,
                        help="Smoothly suppress normal-guided vertex updates near the nose and inner-canthal landmarks within this IOD radius")
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--normal-predictor", choices=("scratch-unet", "dino-vitb16", "generic-dinov2",
                                                        "crossview-generic-dinov2"), default="scratch-unet",
                        help="Use the scratch U-Net, Pixel3DMM-DINO, generic DINOv2, or cross-view DINOv2 normal decoder")
    parser.add_argument("--dino-normal-blend-weight", type=float, default=1.,
                        help="When using dino-vitb16, blend this fraction of DINO normals with the scratch U-Net normals")
    parser.add_argument("--mesh-output-dir", type=Path, default=None,
                        help="Optional mesh directory override for isolated research ablations")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--initial-mesh-correction", action="store_true",
                        help="Start from the frozen UVFaceFusion-mapped scan correction; validation only")
    args = parser.parse_args()
    refine.silhouette_weight = args.silhouette_weight
    refine.displacement_weight = args.displacement_weight
    refine.smoothness_weight = args.smoothness_weight
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("nvdiffrast mesh refinement requires the configured CUDA environment")
    if args.split == "validation":
        fs = json.loads(FS_PATH.read_text(encoding="utf-8"))
        fs_rows = {int(row["subject"]): {**row, "referencePointsWorld":
                    json.loads(REF_PATH.read_text(encoding="utf-8"))["subjects"][str(row["subject"])]
                    ["reference_points_world"]} for row in fs["rows"]}
        refs_path = REF_PATH
        split_prefix = "zvalidation"
    else:
        train_targets = json.loads((DATA / "realdenseface-shape-correction-targets.json").read_text(encoding="utf-8"))
        fs_rows = {int(row["subject"]): {"subject": int(row["subject"]), "positionsCm": row["positionsCm"],
                    "sourceSubject": row["sourceSubject"], "sourceFrame": row["sourceFrame"],
                    "referencePointsWorld": row["referencePointsWorld"]}
                   for row in train_targets["datasets"]["train"]["rows"]}
        refs_path = DATA / "realdenseface-av256-train" / "reference-ratios.json"
        split_prefix = "atrain"
    refs = json.loads(refs_path.read_text(encoding="utf-8"))["subjects"]
    camera_db = json.loads(CAMERAS_PATH.read_text(encoding="utf-8"))
    target_dataset = json.loads((DATA / "realdenseface-shape-correction-targets.json").read_text(encoding="utf-8"))["datasets"][args.split]
    target_rows = {int(row["subject"]): row for row in target_dataset["rows"]}
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uv = np.load(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    uv_anchors = reference_anchors(uv_template, uv_faces, uv)
    _, _, vgg_anchors = vgg_reference(DATA, uv_anchors)
    triangles = fs["triangles"] if args.split == "validation" else json.loads(FS_PATH.read_text(encoding="utf-8"))["triangles"]
    faces = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    val_dirs = sorted(ROOT.glob(f"{split_prefix}-*"), key=lambda p: int(p.name.split("-")[-1]))
    if args.split == "train":
        val_dirs = [p for p in val_dirs if int(p.name.split("-")[-1]) % 5 == 0]
    if args.max_subjects:
        val_dirs = val_dirs[:args.max_subjects]
    if args.normal_predictor == "scratch-unet":
        model = CameraNormalUNet(width=16).to(device)
        model.load_state_dict(torch.load(OUTPUT / "camera_normal_unet_best.pt", map_location=device, weights_only=True))
        model.eval()
        dino_features = None
        dino_camera_aux = None
        dino_train_count = 0
        train_feature_index = validation_feature_index = None
    else:
        if not 0. <= args.dino_normal_blend_weight <= 1.:
            raise ValueError("--dino-normal-blend-weight must be in [0, 1]")
        if args.normal_predictor == "generic-dinov2":
            from train_realdenseface_generic_dinov2_camera_normal_predictor import (
                DinoNormalDecoder, FEATURES as DINO_FEATURES, CHECKPOINT as DINO_DECODER,
                camera_aux as dino_camera_aux_fn)
            expected_grid = (18, 18)
        elif args.normal_predictor == "crossview-generic-dinov2":
            from train_realdenseface_crossview_dinov2_normal_predictor import (
                CrossViewDecoder as DinoNormalDecoder, FEATURES as DINO_FEATURES,
                CHECKPOINT as DINO_DECODER)
            from train_realdenseface_generic_dinov2_camera_normal_predictor import camera_aux as dino_camera_aux_fn
            expected_grid = (18, 18)
        else:
            from train_realdenseface_dino_camera_normal_predictor import (
                DinoNormalDecoder, FEATURES as DINO_FEATURES, camera_aux as dino_camera_aux_fn)
            DINO_DECODER = OUTPUT / "dino_camera_normal_decoder_best.pt"
            expected_grid = (16, 16)
        model = DinoNormalDecoder().to(device)
        model.load_state_dict(torch.load(DINO_DECODER, map_location=device, weights_only=True))
        model.eval()
        scratch_model = None
        if args.dino_normal_blend_weight < 1.:
            scratch_model = CameraNormalUNet(width=16).to(device)
            scratch_model.load_state_dict(torch.load(OUTPUT / "camera_normal_unet_best.pt",
                                                      map_location=device, weights_only=True))
            scratch_model.eval()
        dino_features = np.load(DINO_FEATURES, mmap_mode="r")
        dino_camera_aux = dino_camera_aux_fn
        all_train_dirs = sorted(ROOT.glob("atrain-*"), key=lambda p: int(p.name.split("-")[-1]))
        all_validation_dirs = sorted(ROOT.glob("zvalidation-*"), key=lambda p: int(p.name.split("-")[-1]))
        train_feature_index = {p.name: i for i, p in enumerate(all_train_dirs)}
        validation_feature_index = {p.name: i for i, p in enumerate(all_validation_dirs)}
        dino_train_count = len(all_train_dirs)
        if dino_features.shape != (5 * (len(all_train_dirs) + len(all_validation_dirs)), 768, *expected_grid):
            raise ValueError(f"Unexpected DINO feature cache shape {dino_features.shape}")
    ctx = dr.RasterizeCudaContext()
    results = []
    for subject_dir in val_dirs:
        subject = int(subject_dir.name.split("-")[-1])
        if subject not in fs_rows:
            continue
        ref = refs[str(subject)]
        source = ref["source_subject"]
        frow = fs_rows[subject]
        raw_cm = np.asarray(frow["positionsCm"], dtype=np.float64).reshape(-1, 3)
        anchor_target = np.asarray(frow["referencePointsWorld"], dtype=np.float64)
        rotation, scale, translation = similarity_transform(raw_cm[ANCHORS] * 10., anchor_target)
        face_studio_world = scale * (raw_cm * 10.) @ rotation + translation
        initial_world = face_studio_world
        mesh_to_world_rotation, mesh_to_world_scale, mesh_to_world_translation = rotation, scale, translation
        initial_canonical_mm = raw_cm * 10.
        if args.initial_mesh_correction:
            if args.split != "validation":
                raise ValueError("The stored correction meshes are held-out validation predictions only")
            correction_rows = json.loads((DATA / "uvfacefusion-native-mesh-correction-results.json").read_text(encoding="utf-8"))["validationRows"]
            correction_row = next((row for row in correction_rows if int(row["subject"]) == subject), None)
            if correction_row is None:
                raise ValueError(f"Missing frozen UVFaceFusion correction for subject {subject}")
            correction_cm, correction_faces = read_ascii_mesh(DATA / correction_row["meshPly"])
            if not np.array_equal(correction_faces, faces):
                raise ValueError(f"Correction topology mismatch for subject {subject}")
            c_rotation, c_scale, c_translation = similarity_transform(correction_cm[ANCHORS] * 10., anchor_target)
            initial_world = c_scale * correction_cm * 10. @ c_rotation + c_translation
            mesh_to_world_rotation, mesh_to_world_scale, mesh_to_world_translation = c_rotation, c_scale, c_translation
            initial_canonical_mm = correction_cm * 10.
        # The learned model sees only RGB, runtime FaRL mask and known camera rotation.
        batch = next(iter(DataLoader(FaceViews([subject_dir], augment=False), batch_size=5, shuffle=False, num_workers=0)))
        x = batch[0].to(device)
        with torch.inference_mode():
            if args.normal_predictor == "scratch-unet":
                predicted = model(x).cpu().numpy()
            else:
                if args.split == "train":
                    feature_start = train_feature_index[subject_dir.name] * 5
                else:
                    feature_start = (dino_train_count + validation_feature_index[subject_dir.name]) * 5
                feature_batch = torch.from_numpy(np.asarray(
                    dino_features[feature_start:feature_start + 5], dtype=np.float32)).to(device)
                aux = dino_camera_aux(x)
                if args.normal_predictor == "generic-dinov2":
                    aux = F.interpolate(aux, size=expected_grid, mode="bilinear", align_corners=False)
                if args.normal_predictor == "crossview-generic-dinov2":
                    dino_predicted = model(feature_batch[None], aux[None])[0]
                else:
                    dino_predicted = model(feature_batch, aux)
                if scratch_model is not None:
                    scratch_predicted = scratch_model(x)
                    predicted = torch.nn.functional.normalize(
                        args.dino_normal_blend_weight * dino_predicted +
                        (1. - args.dino_normal_blend_weight) * scratch_predicted, dim=1, eps=1e-8)
                else:
                    predicted = dino_predicted
                predicted = predicted.cpu().numpy()
        runtime_masks = batch[0][:, 3].numpy()
        cams, sizes = [], []
        camera_views = ref.get("camera_views") or [{"camera_id": camera_id} for camera_id in ref["camera_ids"]]
        for viewrow in camera_views:
            raw_cam = camera_db[source][str(viewrow["camera_id"])]
            cams.append({"R": raw_cam["R"], "t": raw_cam["t"], "K": raw_cam["K"]})
            sizes.append((int(raw_cam["width"]), int(raw_cam["height"])))
        refined, history, orientation_diagnostics = refine(
            ctx, initial_world, faces, predicted, runtime_masks, cams, sizes, device,
            view_weight_alpha=args.view_weight_alpha,
            orientation_weight=args.orientation_weight,
            orientation_final_projection=args.orientation_final_projection,
            learning_rate=args.learning_rate,
            normal_robust_threshold_degrees=args.normal_robust_threshold_degrees,
            ratio_preservation_weight=args.ratio_preservation_weight)
        refined = suppress_nasal_updates(initial_world, refined, args.nasal_suppression_sigma_iod)
        reg = np.load(REGISTRATIONS / f"{source}.npz", allow_pickle=False)
        frame = np.flatnonzero(reg["frame_ids"].astype(str) == str(ref["source_frame"]))
        if len(frame) != 1:
            raise ValueError(f"Missing registered frame {subject}")
        target_vertices = reg["vertices_world"][int(frame[0])].astype(np.float64)
        assets = np.load(DATA / "dense-weights" / "realdenseface-flame-assets.npz", allow_pickle=False)
        target_faces = assets["faces"].astype(np.int64)
        region_faces = assets["key_region_faces"].astype(np.int64)
        seed = 20280112 + subject
        target_surface = sample_surface(target_vertices, target_faces, seed)
        target_region_surface = sample_surface(target_vertices, region_faces, seed + 2)
        raw_surface = sample_surface(initial_world, faces, seed + 1)
        face_studio_surface = sample_surface(face_studio_world, faces, seed + 11)
        refined_surface = sample_surface(refined, faces, seed + 1)
        raw_metrics = surface_metrics(raw_surface, target_surface)
        face_studio_metrics = surface_metrics(face_studio_surface, target_surface)
        refined_metrics = surface_metrics(refined_surface, target_surface)
        raw_region = surface_metrics(raw_surface, target_region_surface)
        face_studio_region = surface_metrics(face_studio_surface, target_region_surface)
        refined_region = surface_metrics(refined_surface, target_region_surface)
        target_row = target_rows[subject]
        target_positions = np.asarray(target_row["targetPositionsCm"], dtype=np.float64).reshape(-1, 3) * 10.
        def measurements(points):
            d = lambda a, b: float(np.linalg.norm(points[a] - points[b]))
            alar, eye = d(129, 358), d(133, 362)
            length, height = d(168, 4), d(168, 2)
            anchors = points[ANCHORS]
            _, _, vt = np.linalg.svd(anchors - anchors.mean(axis=0), full_matrices=False)
            face_normal = vt[-1]
            if np.dot(face_normal, points[4] - anchors.mean(axis=0)) < 0:
                face_normal = -face_normal
            tip_projection = float(np.dot(points[4] - points[168], face_normal))
            return {"alarWidthMm": alar, "innerCanthalDistanceMm": eye,
                    "noseLengthMm": length, "nasalHeightMm": height,
                    "tipProjectionMm": tip_projection,
                    "noseWidthOverInnerCanthal": alar / eye,
                    "noseLengthOverInnerCanthal": length / eye,
                    "nasalHeightOverInnerCanthal": height / eye,
                    "tipProjectionOverInnerCanthal": tip_projection / eye}
        raw_measurements = measurements(initial_canonical_mm)
        refined_canonical_mm = (refined - mesh_to_world_translation) @ mesh_to_world_rotation.T / mesh_to_world_scale
        refined_measurements = measurements(refined_canonical_mm)
        face_studio_measurements = measurements(raw_cm * 10.)
        target_measurements = measurements(target_positions)
        measurement_mae = {key: abs(refined_measurements[key] - target_measurements[key])
                           for key in ("alarWidthMm", "noseLengthMm", "nasalHeightMm", "tipProjectionMm")}
        initial_measurement_mae = {key: abs(raw_measurements[key] - target_measurements[key])
                                   for key in ("alarWidthMm", "noseLengthMm", "nasalHeightMm", "tipProjectionMm")}
        raw_ratio_ape = abs(raw_measurements["noseWidthOverInnerCanthal"] / float(target_row["referenceRatio"]) - 1) * 100
        face_studio_ratio_ape = abs(face_studio_measurements["noseWidthOverInnerCanthal"] / float(target_row["referenceRatio"]) - 1) * 100
        refined_ratio_ape = abs(refined_measurements["noseWidthOverInnerCanthal"] / float(target_row["referenceRatio"]) - 1) * 100
        competitor_scores = {}
        for label, folder, anchor_spec in (("UVFaceFusion", "uvfacefusion", uv_anchors), ("VGGTFace", "vggtface", vgg_anchors)):
            capture_split = "train" if args.split == "train" else "validation"
            mesh_path = DATA / "dense-benchmark" / folder / f"realdenseface-av256-{capture_split}-all" / "subjects" / str(subject) / "result.ply"
            if not mesh_path.exists():
                continue
            vertices, method_faces = read_ply(mesh_path)
            method_anchors = np.stack([np.asarray(a["weights"]) @ vertices[np.asarray(a["face"], dtype=np.int64)] for a in anchor_spec])
            r, method_scale, trans = similarity_transform(method_anchors, anchor_target)
            aligned = method_scale * vertices @ r + trans
            sampled = sample_surface(aligned, method_faces.astype(np.int64), seed + 20)
            competitor_scores[label] = {"faceRegionSurface": surface_metrics(sampled, target_region_surface),
                                        "noseWidthOverInnerCanthal": float(np.linalg.norm(method_anchors[0] - method_anchors[1]) /
                                                                             np.linalg.norm(method_anchors[2] - method_anchors[3]))}
        mesh_root = args.mesh_output_dir or (DATA / "skullptor-normal-estimator" / "normal-guided-mesh-meshes" / args.split)
        mesh_dir = mesh_root / str(subject)
        mesh_dir.mkdir(parents=True, exist_ok=True)
        write_ply(mesh_dir / "face-studio.ply", SimpleNamespace(vertices=face_studio_world, triangles=faces))
        write_ply(mesh_dir / "normal-guided-initial.ply", SimpleNamespace(vertices=initial_world, triangles=faces))
        write_ply(mesh_dir / "normal-guided.ply", SimpleNamespace(vertices=refined, triangles=faces))
        results.append({"subject": subject, "baseline": raw_metrics, "normal_guided": refined_metrics,
                        "face_studio_baseline": face_studio_metrics,
                        "face_region_baseline": raw_region, "face_region_normal_guided": refined_region,
                        "face_studio_face_region": face_studio_region,
                        "delta_mean_mm": refined_metrics["mean_mm"] - raw_metrics["mean_mm"],
                        "face_region_delta_mean_mm": refined_region["mean_mm"] - raw_region["mean_mm"],
                        "competitors": competitor_scores,
                        "baseline_measurements": raw_measurements, "normal_guided_measurements": refined_measurements,
                        "face_studio_measurements": face_studio_measurements,
                        "mapped_scan_measurements": target_measurements, "normal_guided_measurement_mae_mm": measurement_mae,
                        "initial_measurement_mae_mm": initial_measurement_mae,
                        "baseline_nose_width_ratio_ape_percent": raw_ratio_ape,
                        "face_studio_nose_width_ratio_ape_percent": face_studio_ratio_ape,
                        "normal_guided_nose_width_ratio_ape_percent": refined_ratio_ape,
                        "faceStudioPositionsMm": face_studio_world.tolist(), "initialPositionsMm": initial_world.tolist(),
                        "normalGuidedPositionsMm": refined.tolist(),
                        "rms_vertex_displacement_mm": float(np.mean(np.linalg.norm(refined-initial_world,axis=1))),
                        "orientation_projection": orientation_diagnostics,
                        "optimization_history": history})
        print(json.dumps({"subject": subject, "baseline_mm": raw_metrics["mean_mm"],
                          "normal_guided_mm": refined_metrics["mean_mm"], "delta_mm": results[-1]["delta_mean_mm"]}), flush=True)
    deltas = np.asarray([row["delta_mean_mm"] for row in results])
    region_deltas = np.asarray([row["face_region_delta_mean_mm"] for row in results])
    rng = np.random.default_rng(20280112)
    def boot(values):
        draws = values[rng.integers(0, len(values), size=(20000, len(values)))].mean(axis=1)
        return [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]
    output = {"status": ("train-set hyperparameter run" if args.split == "train" else
                          "exploratory validation result; split reused for method selection"),
              "split": args.split, "subjects": len(results),
              "initialization": "frozen UVFaceFusion native mesh correction" if args.initial_mesh_correction else "Face Studio 468-point mesh",
              "protocol": "fixed four-anchor scan alignment; optimizer uses predicted normals and RGB-derived masks only; scan surfaces used only for final scoring",
              "loss": ("Tukey-style reliability-weighted predicted-normal cosine" if args.normal_robust_threshold_degrees > 0
                       else "predicted-normal cosine") + " + runtime-mask silhouette + displacement and edge smoothness penalties + optional initial nose-ratio preservation",
              "weights": {"silhouette": args.silhouette_weight, "displacement": args.displacement_weight,
                          "edge_smoothness": args.smoothness_weight,
                          "view_facing_confidence_alpha": args.view_weight_alpha,
                          "triangle_orientation_barrier": args.orientation_weight,
                          "triangle_orientation_final_projection": args.orientation_final_projection,
                          "initial_nose_ratio_preservation": args.ratio_preservation_weight,
                          "normal_robust_threshold_degrees": args.normal_robust_threshold_degrees,
                          "learning_rate": args.learning_rate},
              "normalPredictor": args.normal_predictor,
              "nasalSuppressionSigmaIod": args.nasal_suppression_sigma_iod,
              "dinoNormalBlendWeight": args.dino_normal_blend_weight if args.normal_predictor == "dino-vitb16" else None,
              "mean_delta_mm": float(deltas.mean()), "mean_delta_ci95_mm": boot(deltas),
              "subjects_improved": int((deltas < 0).sum()),
              "face_region_mean_delta_mm": float(region_deltas.mean()),
              "face_region_mean_delta_ci95_mm": boot(region_deltas),
              "face_region_subjects_improved": int((region_deltas < 0).sum()), "rows": results}
    output["noseWidthRatioMapePercent"] = {
        "initialMesh": float(np.mean([r["baseline_nose_width_ratio_ape_percent"] for r in results])),
        "FaceStudio": float(np.mean([r["face_studio_nose_width_ratio_ape_percent"] for r in results])),
        "normalGuided": float(np.mean([r["normal_guided_nose_width_ratio_ape_percent"] for r in results])),
        "normalGuidedMinusInitialMeshPp": float(np.mean([r["normal_guided_nose_width_ratio_ape_percent"] - r["baseline_nose_width_ratio_ape_percent"] for r in results]))}
    output["nasalMeasurementMaeMm"] = {key: float(np.mean([r["normal_guided_measurement_mae_mm"][key] for r in results]))
                                        for key in ("alarWidthMm", "noseLengthMm", "nasalHeightMm", "tipProjectionMm")}
    output["initialMeasurementMaeMm"] = {key: float(np.mean([r["initial_measurement_mae_mm"][key] for r in results]))
                                          for key in ("alarWidthMm", "noseLengthMm", "nasalHeightMm", "tipProjectionMm")}
    output["faceStudioFaceRegionSurfaceMeanMm"] = float(np.mean([r["face_studio_face_region"]["mean_mm"] for r in results]))
    output["competitorFaceRegionSurfaceMeanMm"] = {method: float(np.mean([
        r["competitors"][method]["faceRegionSurface"]["mean_mm"] for r in results if method in r["competitors"]]))
        for method in ("UVFaceFusion", "VGGTFace") if any(method in r["competitors"] for r in results)}
    output["competitorNoseWidthRatioMapePercent"] = {method: float(np.mean([
        abs(r["competitors"][method]["noseWidthOverInnerCanthal"] /
            float(target_rows[int(r["subject"])]["referenceRatio"]) - 1) * 100 for r in results if method in r["competitors"]]))
        for method in ("UVFaceFusion", "VGGTFace") if any(method in r["competitors"] for r in results)}
    output["normalGuidedMinusCompetitorFaceRegionMeanMm"] = {method: float(np.mean([
        r["face_region_normal_guided"]["mean_mm"] - r["competitors"][method]["faceRegionSurface"]["mean_mm"]
        for r in results if method in r["competitors"]])) for method in ("UVFaceFusion", "VGGTFace")
        if any(method in r["competitors"] for r in results)}
    output["normalGuidedMinusCompetitorRatioMapePp"] = {method: float(np.mean([
        r["normal_guided_nose_width_ratio_ape_percent"] - abs(
            r["competitors"][method]["noseWidthOverInnerCanthal"] /
            float(target_rows[int(r["subject"])]["referenceRatio"]) - 1) * 100
        for r in results if method in r["competitors"]])) for method in ("UVFaceFusion", "VGGTFace")
        if any(method in r["competitors"] for r in results)}
    tag = f"sil{args.silhouette_weight:g}-disp{args.displacement_weight:g}-smooth{args.smoothness_weight:g}-view{args.view_weight_alpha:g}-orient{args.orientation_weight:g}"
    OUT = args.output or DATA / "skullptor-normal-estimator" / f"normal-guided-mesh-{args.split}-{tag}.json"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "subjects": len(results), "mean_delta_mm": float(deltas.mean()),
                      "ci95_mm": output["mean_delta_ci95_mm"], "improved": int((deltas < 0).sum()),
                      "face_region_delta_mm": float(region_deltas.mean()),
                      "face_region_ci95_mm": output["face_region_mean_delta_ci95_mm"],
                      "ratioMape": output["noseWidthRatioMapePercent"],
                      "nasalMaeMm": output["nasalMeasurementMaeMm"],
                      "competitorFaceRegionSurfaceMeanMm": output["competitorFaceRegionSurfaceMeanMm"],
                      "normalGuidedMinusCompetitorFaceRegionMeanMm": output["normalGuidedMinusCompetitorFaceRegionMeanMm"],
                      "normalGuidedMinusCompetitorRatioMapePp": output["normalGuidedMinusCompetitorRatioMapePp"]}, indent=2))


if __name__ == "__main__":
    main()

