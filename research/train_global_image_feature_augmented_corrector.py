"""Train a camera-pose-free, two-view DINO shape corrector.

Each view is represented by spatially pooled DINOv2 features. A shared
attention block and symmetric mean/max pooling combine views; per-vertex
position conditioning predicts a topology-regularized residual. It deliberately
does not sample image features using estimated camera projections.
"""
from __future__ import annotations

import json
import os
import random
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import experiment_normal_guided_local_alar_correction as alar
from dense_ply_io import write_ply
from train_realdenseface_generic_dinov2_camera_normal_predictor import FEATURES
from train_realdenseface_topology_regularized_corrector import (
    BASE_REPORT, FS_PATH, OUT_DIR, SCALE_MM, SEED, TARGETS_PATH,
    bootstrap, balanced_score, geometry_regularizers, load_records, mesh_metrics,
)
from score_realdenseface_shape_correction_surface import similarity_transform

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
REGISTRATIONS = DATA / "RealDenseFace-Ava256" / "registrations"
CHECKPOINT = OUT_DIR / "global-image-shape-corrector-best.pt"
OUTPUT = OUT_DIR / "global-image-shape-corrector.json"
MESH_DIR = OUT_DIR / "global-image-shape-corrector-meshes"
ANCHORS = np.asarray([129, 358, 133, 362], dtype=np.int64)
PAIRS = [(a, b) for a in range(5) for b in range(a + 1, 5)]


class GlobalFeatureCorrector(nn.Module):
    def __init__(self, hidden: int = 128):
        super().__init__()
        self.view_projection = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, hidden), nn.GELU())
        self.view_attention = nn.MultiheadAttention(hidden, num_heads=4, dropout=.05, batch_first=True)
        self.context_projection = nn.Sequential(nn.LayerNorm(hidden * 2), nn.Linear(hidden * 2, hidden), nn.GELU())
        self.position_projection = nn.Sequential(nn.Linear(3, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.decoder = nn.Sequential(nn.LayerNorm(hidden * 2), nn.Linear(hidden * 2, hidden), nn.GELU(),
                                     nn.Dropout(.05), nn.Linear(hidden, 3))

    def forward(self, feature_maps: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
        view = feature_maps.mean(dim=(-1, -2))
        view = self.view_projection(view)
        attended, _ = self.view_attention(view, view, view, need_weights=False)
        context = self.context_projection(torch.cat((attended.mean(1), attended.amax(1)), dim=-1))
        position_embedding = self.position_projection(position)
        expanded = context[:, None, :].expand(-1, position.shape[1], -1)
        return self.decoder(torch.cat((position_embedding, expanded), dim=-1))


class SpatialPatchCorrector(nn.Module):
    """Fuse local DINO patch tokens without camera calibration or projection."""
    def __init__(self, hidden: int = 128):
        super().__init__()
        self.patch_projection = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, hidden), nn.GELU())
        self.patch_position = nn.Sequential(nn.Linear(2, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.position_projection = nn.Sequential(nn.Linear(3, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.view_set_projection = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU())
        self.cross_attention = nn.MultiheadAttention(hidden, num_heads=4, dropout=.05, batch_first=True)
        self.decoder = nn.Sequential(nn.LayerNorm(hidden * 3), nn.Linear(hidden * 3, hidden), nn.GELU(),
                                     nn.Dropout(.05), nn.Linear(hidden, 3))

    def forward(self, feature_maps: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
        batch, views, channels, height, width = feature_maps.shape
        tokens = feature_maps.permute(0, 1, 3, 4, 2).reshape(batch, views * height * width, channels)
        tokens = self.patch_projection(tokens)
        yy, xx = torch.meshgrid(
            torch.linspace(-1., 1., height, device=feature_maps.device, dtype=feature_maps.dtype),
            torch.linspace(-1., 1., width, device=feature_maps.device, dtype=feature_maps.dtype),
            indexing="ij")
        xy = torch.stack((xx, yy), dim=-1).reshape(1, 1, height * width, 2)
        xy = xy.expand(batch, views, -1, -1).reshape(batch, views * height * width, 2)
        tokens = tokens + self.patch_position(xy)
        context = self.view_set_projection(tokens.mean(dim=1))
        vertex = self.position_projection(position)
        query = vertex + context[:, None, :]
        attended, _ = self.cross_attention(query, tokens, tokens, need_weights=False)
        expanded = context[:, None, :].expand(-1, position.shape[1], -1)
        return self.decoder(torch.cat((vertex, attended, expanded), dim=-1))


class PairDataset(Dataset):
    def __init__(self, records, features, indices, pair=None, random_pair=False):
        self.records, self.features, self.indices = records, features, list(indices)
        self.pair, self.random_pair = pair, random_pair

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        record_index = self.indices[item]
        record = self.records[record_index]
        pair = random.choice(PAIRS) if self.random_pair else self.pair
        maps = np.asarray(self.features[record["feature_indices"]], dtype=np.float32).copy()
        center = (record["base_mm"][129] + record["base_mm"][358] +
                  record["base_mm"][133] + record["base_mm"][362]) / 4.
        position = ((record["base_mm"] - center) / SCALE_MM).astype(np.float32)
        return (torch.from_numpy(maps[list(pair)]), torch.from_numpy(position),
                torch.from_numpy(record["base_mm"].astype(np.float32)),
                torch.from_numpy(record["target_mm"].astype(np.float32)),
                int(record["subject"]), record_index)


class SurfacePairDataset(PairDataset):
    def __init__(self, *args, surface_module, surface_map, faces, surface_points=256, **kwargs):
        super().__init__(*args, **kwargs)
        self.surface_module, self.surface_map = surface_module, surface_map
        self.faces, self.surface_points = faces, surface_points

    def __getitem__(self, item):
        row = super().__getitem__(item)
        record = self.records[self.indices[item]]
        subject = int(record["subject"])
        triangle_ids, bary = self.surface_module.sample_prediction_surface(
            record["base_mm"], self.faces, self.surface_points, 150_000 + subject)
        surface = self.surface_map[subject]
        rot, scale, trans = surface["baselineTransform"]
        result = (*row, torch.from_numpy(surface["targetSurface"].astype(np.float32)),
                  torch.from_numpy(triangle_ids), torch.from_numpy(bary),
                  torch.from_numpy(rot.astype(np.float32)), torch.tensor(scale, dtype=torch.float32),
                  torch.from_numpy(trans.astype(np.float32)))
        if "noseTargetSurface" in surface:
            result += (torch.from_numpy(surface["noseTargetSurface"].astype(np.float32)),
                       torch.from_numpy(surface["noseTriangleIds"]),
                       torch.from_numpy(surface["noseBary"].astype(np.float32)))
        return result


def predict(model, loader, device, records):
    model.eval(); output = {}
    with torch.inference_mode():
        for batch in loader:
            maps, position, base, target, subjects, record_indices = batch[:6]
            pred = model(maps.to(device), position.to(device)).cpu().numpy() * SCALE_MM
            for i, subject in enumerate(subjects):
                rec = records[int(record_indices[i])]
                vertices = base.numpy()[i] + pred[i]
                output[int(subject)] = {"candidate": vertices, "baseline": base.numpy()[i],
                    "candidateMetrics": mesh_metrics(vertices, target.numpy()[i], rec["reference_ratio"]),
                    "baselineMetrics": mesh_metrics(base.numpy()[i], target.numpy()[i], rec["reference_ratio"])}
    return output


def early_surface_ratio(model, loader, device, faces, surface_module) -> float:
    model.eval(); candidate, baseline = [], []
    with torch.inference_mode():
        for batch in loader:
            maps, position, base = batch[0].to(device), batch[1].to(device), batch[2].to(device)
            target_surface, triangle_ids, bary = (batch[6].to(device), batch[7].to(device), batch[8].to(device))
            rot, scale, trans = batch[9].to(device), batch[10].to(device), batch[11].to(device)
            vertices = base + model(maps, position) * SCALE_MM
            candidate.append(float(surface_module.surface_chamfer(
                vertices, triangle_ids, bary, rot, scale, trans, target_surface, faces).cpu()))
            baseline.append(float(surface_module.surface_chamfer(
                base, triangle_ids, bary, rot, scale, trans, target_surface, faces).cpu()))
    return float(np.mean(candidate) / max(np.mean(baseline), 1e-8))


def early_nose_surface_ratio(model, loader, device, faces, surface_module) -> float:
    """Evaluate scan distance in a fixed sphere around baseline nose tip."""
    model.eval(); candidate, baseline = [], []
    with torch.inference_mode():
        for batch in loader:
            maps, position, base = batch[0].to(device), batch[1].to(device), batch[2].to(device)
            target, tri_ids, bary = batch[12].to(device), batch[13].to(device), batch[14].to(device)
            rot, scale, trans = batch[9].to(device), batch[10].to(device), batch[11].to(device)
            vertices = base + model(maps, position) * SCALE_MM
            candidate.append(float(surface_module.surface_chamfer(
                vertices, tri_ids, bary, rot, scale, trans, target, faces).cpu()))
            baseline.append(float(surface_module.surface_chamfer(
                base, tri_ids, bary, rot, scale, trans, target, faces).cpu()))
    return float(np.mean(candidate) / max(np.mean(baseline), 1e-8))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("global-pooled", "spatial-patch"), default="global-pooled")
    parser.add_argument("--surface-loss-weight", type=float, default=0.,
                        help="add registered scan surface Chamfer supervision and select on early-stop surface error")
    parser.add_argument("--nose-surface-loss-weight", type=float, default=0.,
                        help="additional scan Chamfer loss in a fixed 0.75-IOD sphere around the baseline nose tip")
    parser.add_argument("--surface-points", type=int, default=512)
    parser.add_argument("--patch-dropout", type=float, default=0.10,
                        help="randomly mask this fraction of DINO spatial tokens during training")
    parser.add_argument("--feature-noise", type=float, default=0.05,
                        help="Gaussian feature noise as a fraction of each view's feature standard deviation")
    args = parser.parse_args()
    if not 0 <= args.patch_dropout < 1 or args.feature_noise < 0:
        raise ValueError("Patch dropout must be in [0, 1); feature noise must be nonnegative")
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("The current DINO feature and training setup requires CUDA")
    records, _, _, _ = load_records()
    features = np.load(FEATURES, mmap_mode="r")
    fs = json.loads(FS_PATH.read_text(encoding="utf-8"))
    faces = np.asarray(fs["triangles"], dtype=np.int64).reshape(-1, 3)
    train_indices = np.asarray([i for i, r in enumerate(records) if r["split"] == "train"], dtype=np.int64)
    val_indices = np.asarray([i for i, r in enumerate(records) if r["split"] == "validation"], dtype=np.int64)
    fit_indices = np.asarray([i for i in train_indices if records[i]["subject"] % 5 != 0], dtype=np.int64)
    early_indices = np.asarray([i for i in train_indices if records[i]["subject"] % 5 == 0], dtype=np.int64)
    train_dataset = PairDataset(records, features, fit_indices, random_pair=True)
    early_dataset = PairDataset(records, features, early_indices, pair=(0, 4))
    surface_module = surface_map = None
    if args.nose_surface_loss_weight > 0 and args.surface_loss_weight <= 0:
        raise ValueError("--nose-surface-loss-weight requires --surface-loss-weight > 0")
    if args.surface_loss_weight > 0:
        import train_surface_aware_projected_corrector as surface_module
        targets = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))["datasets"]["train"]["rows"]
        target_map = {int(row["subject"]): row for row in targets}
        train_records = [records[int(index)] for index in train_indices]
        dense_faces = np.load(DATA / "dense-weights" / "realdenseface-flame-assets.npz",
                              allow_pickle=False)["faces"].astype(np.int64)
        surface_map = surface_module.prepare_surfaces(train_records, target_map, faces, dense_faces,
                                                      args.surface_points)
        if args.nose_surface_loss_weight > 0:
            for record in train_records:
                sid = int(record["subject"])
                item = surface_map[sid]
                rot, scale, trans = item["baselineTransform"]
                target_anchors = item["targetAnchors"]
                iod = float(np.linalg.norm(target_anchors[2] - target_anchors[3]))
                center = scale * (record["base_mm"][4] @ rot) + trans
                # Fixed reference samples and a fixed candidate support set keep
                # the per-identity ROI stable for all epochs and alpha terms.
                dense_registration = np.load(REGISTRATIONS / f"{target_map[sid]['sourceSubject']}.npz",
                                             allow_pickle=False)
                frame = np.flatnonzero(dense_registration["frame_ids"].astype(str) ==
                                       str(target_map[sid]["sourceFrame"]))
                if len(frame) != 1:
                    raise ValueError(f"Expected one registered scan frame for subject {sid}")
                scan_vertices = dense_registration["vertices_world"][int(frame[0])].astype(np.float64)
                target_samples = surface_module.sample_scan_surface(
                    scan_vertices, dense_faces, 12_000, 20281200 + sid)
                inside = np.linalg.norm(target_samples - center[None], axis=1) <= .75 * iod
                local_target = target_samples[inside]
                if len(local_target) < 128:
                    nearest = np.argsort(np.linalg.norm(target_samples - center[None], axis=1))[:128]
                    local_target = target_samples[nearest]
                rng = np.random.default_rng(20281210 + sid)
                choice = rng.choice(len(local_target), 128, replace=len(local_target) < 128)
                centroids = record["base_mm"][faces].mean(axis=1)
                centroids_world = scale * (centroids @ rot) + trans
                local_faces = np.flatnonzero(np.linalg.norm(centroids_world - center[None], axis=1) <= .9 * iod)
                if len(local_faces) < 8:
                    local_faces = np.argsort(np.linalg.norm(centroids_world - center[None], axis=1))[:8]
                tri_area = np.linalg.norm(np.cross(
                    record["base_mm"][faces[local_faces, 1]] - record["base_mm"][faces[local_faces, 0]],
                    record["base_mm"][faces[local_faces, 2]] - record["base_mm"][faces[local_faces, 0]]), axis=1)
                tri_area /= max(float(tri_area.sum()), 1e-12)
                local_ids = rng.choice(local_faces, 96, replace=True, p=tri_area)
                bary = rng.dirichlet(np.ones(3), size=96).astype(np.float32)
                item["noseTargetSurface"] = local_target[choice].astype(np.float32)
                item["noseTriangleIds"] = local_ids.astype(np.int64)
                item["noseBary"] = bary
        train_dataset = SurfacePairDataset(records, features, fit_indices, random_pair=True,
                                           surface_module=surface_module, surface_map=surface_map,
                                           faces=faces, surface_points=256)
        early_dataset = SurfacePairDataset(records, features, early_indices, pair=(0, 4),
                                           surface_module=surface_module, surface_map=surface_map,
                                           faces=faces, surface_points=256)
    train_loader = DataLoader(train_dataset,
                              batch_size=8, shuffle=True, num_workers=0, pin_memory=True)
    early_loader = DataLoader(early_dataset,
                              batch_size=8, shuffle=False, num_workers=0)
    model = (SpatialPatchCorrector() if args.architecture == "spatial-patch" else GlobalFeatureCorrector()).to(device)
    stem = ("spatial-patch-image-shape-corrector" if args.architecture == "spatial-patch"
            else "global-image-shape-corrector")
    if args.surface_loss_weight > 0:
        stem = "global-image-surface-shape-corrector" if args.architecture == "global-pooled" else "spatial-patch-surface-shape-corrector"
    if args.nose_surface_loss_weight > 0:
        stem = ("global-image-surface-nose-shape-corrector" if args.architecture == "global-pooled"
                else "spatial-patch-surface-nose-shape-corrector")
    stem = f"{stem}-patchaug-p{args.patch_dropout:g}-n{args.feature_noise:g}"
    checkpoint = OUT_DIR / f"{stem}-best.pt"
    output_path = OUT_DIR / f"{stem}.json"
    mesh_dir = OUT_DIR / f"{stem}-meshes"
    face_tensor = torch.as_tensor(faces, dtype=torch.long, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=.5, patience=3)
    best, best_epoch, stale, history = float("inf"), 0, 0, []
    for epoch in range(1, 61):
        model.train(); losses = []
        for batch in train_loader:
            maps, position, base, target = batch[:4]
            maps, position = maps.to(device), position.to(device)
            base, target = base.to(device), target.to(device)
            if args.patch_dropout > 0:
                keep = (torch.rand(maps.shape[0], maps.shape[1], 1, maps.shape[-2], maps.shape[-1],
                                   device=device) >= args.patch_dropout).to(maps.dtype)
                maps = maps * keep
            if args.feature_noise > 0:
                scale = maps.std(dim=(2, 3, 4), keepdim=True, unbiased=False).clamp_min(1e-6)
                maps = maps + torch.randn_like(maps) * scale * args.feature_noise
            pred = model(maps, position)
            smooth, valid = geometry_regularizers(pred, base, face_tensor)
            loss = (F.smooth_l1_loss(pred, (target - base) / SCALE_MM, beta=.1) +
                    1e-4 * pred.square().mean() + .25 * smooth + 5. * valid)
            if args.surface_loss_weight > 0:
                target_surface, triangle_ids, bary = (batch[6].to(device), batch[7].to(device), batch[8].to(device))
                rot, scale, trans = batch[9].to(device), batch[10].to(device), batch[11].to(device)
                loss += args.surface_loss_weight * surface_module.surface_chamfer(
                    base + pred * SCALE_MM, triangle_ids, bary, rot, scale, trans,
                    target_surface, face_tensor)
            if args.nose_surface_loss_weight > 0:
                nose_target, nose_triangles, nose_bary = (batch[12].to(device), batch[13].to(device), batch[14].to(device))
                rot, scale, trans = batch[9].to(device), batch[10].to(device), batch[11].to(device)
                loss += args.nose_surface_loss_weight * surface_module.surface_chamfer(
                    base + pred * SCALE_MM, nose_triangles, nose_bary, rot, scale, trans,
                    nose_target, face_tensor)
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
            losses.append(float(loss.item()))
        early = predict(model, early_loader, device, records)
        cand_rows = [{"subject": s, **r["candidateMetrics"]} for s, r in early.items()]
        base_rows = [{"subject": s, **r["baselineMetrics"]} for s, r in early.items()]
        score = balanced_score(cand_rows, base_rows)
        surface_ratio = None
        nose_surface_ratio = None
        if args.surface_loss_weight > 0:
            surface_ratio = early_surface_ratio(model, early_loader, device, face_tensor, surface_module)
            if args.nose_surface_loss_weight > 0:
                nose_surface_ratio = early_nose_surface_ratio(model, early_loader, device, face_tensor, surface_module)
                score = (score + surface_ratio + args.nose_surface_loss_weight * nose_surface_ratio) / (2. + args.nose_surface_loss_weight)
            else:
                score = (score + surface_ratio) / 2.
        scheduler.step(score)
        history.append({"epoch": epoch, "trainLoss": float(np.mean(losses)),
                        "earlyBalancedRelativeScoreFixedPair04": score,
                        "earlySurfaceChamferRatio": surface_ratio,
                        "earlyNoseSurfaceChamferRatio": nose_surface_ratio})
        print(f"epoch {epoch:02d}: loss {np.mean(losses):.5f}; early score {score:.4f}" +
              (f"; surface ratio {surface_ratio:.4f}" if surface_ratio is not None else "") +
              (f"; nose surface ratio {nose_surface_ratio:.4f}" if nose_surface_ratio is not None else ""),
              flush=True)
        if score < best - 1e-4:
            best, best_epoch, stale = score, epoch, 0
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            temp = checkpoint.with_suffix(".pt.tmp"); torch.save(model.state_dict(), temp); os.replace(temp, checkpoint)
        else:
            stale += 1
        if stale >= 9:
            break
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    val_loader = DataLoader(PairDataset(records, features, val_indices, pair=(0, 4)),
                            batch_size=8, shuffle=False, num_workers=0)
    validation = predict(model, val_loader, device, records)
    target_rows = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))["datasets"]["validation"]["rows"]
    target_map = {int(r["subject"]): r for r in target_rows}
    base_report = json.loads(BASE_REPORT.read_text(encoding="utf-8"))["rows"]
    base_map = {int(r["subject"]): r for r in base_report}
    ids = sorted(validation)
    rows = [base_map[s] for s in ids]
    surfaces = alar.load_surfaces(rows, target_map, faces,
                                  np.load(DATA / "dense-weights" / "realdenseface-flame-assets.npz",
                                          allow_pickle=False)["key_region_faces"].astype(np.int64))
    candidate_world, baseline_world, quality = {}, {}, {k: 0 for k in ("degenerate", "orientationFlips", "areaRatioBelow0_1", "areaRatioAbove10")}
    for sid in ids:
        candidate = validation[sid]["candidate"]
        base = validation[sid]["baseline"]
        anchors = np.asarray(target_map[sid]["referencePointsWorld"], dtype=np.float64)
        rot, scale, trans = similarity_transform(candidate[ANCHORS], anchors)
        candidate_world[sid] = scale * candidate @ rot + trans
        rot, scale, trans = similarity_transform(base[ANCHORS], anchors)
        baseline_world[sid] = scale * base @ rot + trans
        q = alar.mesh_quality(base, candidate, faces)
        for k in quality: quality[k] += q[k]
        mesh_dir.mkdir(parents=True, exist_ok=True)
        write_ply(mesh_dir / f"validation-{sid:03d}.ply", SimpleNamespace(vertices=candidate / 10., triangles=faces))
    crows = alar.score_surfaces(rows, candidate_world, faces, surfaces)
    brows = alar.score_surfaces(rows, baseline_world, faces, surfaces)
    whole_c = np.asarray([r["wholeSurface"]["mean_mm"] for r in crows]); whole_b = np.asarray([r["wholeSurface"]["mean_mm"] for r in brows])
    face_c = np.asarray([r["faceRegionSurface"]["mean_mm"] for r in crows]); face_b = np.asarray([r["faceRegionSurface"]["mean_mm"] for r in brows])
    result = {"method": ("spatial DINOv2 patch cross-attention shape correction without camera projection sampling"
                         if args.architecture == "spatial-patch" else
                         "global pooled DINOv2 view-set shape correction without camera projection sampling"),
        "architecture": args.architecture,
        "surfaceLossWeight": args.surface_loss_weight,
        "noseSurfaceLossWeight": args.nose_surface_loss_weight,
        "patchDropout": args.patch_dropout,
        "featureNoiseStdRelative": args.feature_noise,
        "surfacePointsPerTrainingSubject": args.surface_points if args.surface_loss_weight > 0 else None,
        "viewsPerInput": 2, "trainingPairSampling": "random one of ten view pairs per epoch; fixed outer pair 0,4 for early stop and validation",
        "trainingSubjects": len(fit_indices), "earlyStopSubjects": len(early_indices), "validationSubjects": len(ids),
        "bestEpoch": best_epoch, "bestEarlyBalancedRelativeScore": best,
        "earlyStopHistory": history,
        "selectionOnRealDenseFaceTrainingFoldOnly": True,
        "validationMetrics": {"wholeSurface": {"candidateMeanMm": float(whole_c.mean()), "baselineMeanMm": float(whole_b.mean()), "paired": bootstrap(whole_c, whole_b, 202612260)},
                              "faceRegion": {"candidateMeanMm": float(face_c.mean()), "baselineMeanMm": float(face_b.mean()), "paired": bootstrap(face_c, face_b, 202612261)},
                              "perSubject": {str(s): validation[s]["candidateMetrics"] for s in ids}},
        "meshQuality": quality,
        "limitations": ["The 11 validation identities have been repeatedly evaluated.",
                        "The four-subject 3dMDLab pilot is used only for frozen diagnostic transfer.",
                        "Input images still use the existing centered crop and DINO encoder; this removes PnP projection sampling from shape prediction, not all capture shift."]}
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
