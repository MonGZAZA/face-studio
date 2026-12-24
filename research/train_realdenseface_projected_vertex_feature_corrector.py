"""Train a scan-supervised vertex corrector from explicitly projected image features.

Per-view feature coordinates are produced from the Face Studio mesh and 2D
MediaPipe detections using PnP. No scan landmarks or scan geometry enter the
feature sampler. The 232/11 scan split is used for training/selection/final
validation; validation scans are never used for optimization or selection.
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
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

import experiment_normal_guided_local_alar_correction as alar
from dense_ply_io import write_ply
from train_realdenseface_generic_dinov2_camera_normal_predictor import FEATURES
from train_realdenseface_camera_normal_predictor import ROOT

DATA = Path("research-data")
OUT_DIR = DATA / "skullptor-normal-estimator"
CORRESPONDENCES = OUT_DIR / "projected-mesh-view-correspondences.npz"
TARGETS_PATH = DATA / "realdenseface-shape-correction-targets.json"
FS_PATH = DATA / "realdenseface-face-studio-meshes.json"
BASE_REPORT = OUT_DIR / "generic-dinov2-normal-guided-mesh-validation.json"
CHECKPOINT = OUT_DIR / "projected-vertex-feature-corrector-best.pt"
OUTPUT = OUT_DIR / "projected-vertex-feature-corrector.json"
MESH_DIR = OUT_DIR / "projected-vertex-feature-corrector-meshes"
SEED = 20261224
SCALE_MM = 50.0


class VertexViewCorrector(nn.Module):
    def __init__(self, feature_dim: int = 768, hidden: int = 128,
                 visibility_gate: bool = False):
        super().__init__()
        self.visibility_gate = visibility_gate
        self.feature_projection = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, hidden), nn.GELU())
        self.position_projection = nn.Sequential(nn.Linear(3, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.view_projection = nn.Sequential(nn.Linear(3, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.view_attention = nn.MultiheadAttention(hidden, num_heads=4, dropout=0.05, batch_first=True)
        self.attn_norm = nn.LayerNorm(hidden)
        self.decoder = nn.Sequential(nn.Linear(hidden * 2, 256), nn.GELU(), nn.Dropout(0.1),
                                     nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 3))

    def forward(self, image_features, grid, visible, view_direction, position):
        # image_features: B,V,C,H,W; grid: B,V,N,2; visibility: B,V,N.
        b, views, channels, height, width = image_features.shape
        vertices = grid.shape[2]
        sampled = F.grid_sample(image_features.reshape(b * views, channels, height, width),
                                grid.reshape(b * views, 1, vertices, 2),
                                mode="bilinear", padding_mode="zeros", align_corners=False)
        sampled = sampled[..., 0, :].reshape(b, views, channels, vertices).permute(0, 3, 1, 2)
        position_embedding = self.position_projection(position)
        view_embedding = self.view_projection(view_direction)[:, None, :, :]
        tokens = self.feature_projection(sampled) + position_embedding[:, :, None, :] + view_embedding
        tokens = tokens.reshape(b * vertices, views, -1)
        keep = visible.permute(0, 2, 1).reshape(b * vertices, views).bool()
        # MultiheadAttention cannot accept an all-masked row. The fallback token
        # samples zero padding outside the image and is kept only for that row.
        all_hidden = ~keep.any(dim=1)
        if all_hidden.any():
            keep[all_hidden, 0] = True
        attended, _ = self.view_attention(tokens, tokens, tokens, key_padding_mask=~keep, need_weights=False)
        attended = self.attn_norm(attended + tokens)
        weights = keep.to(attended.dtype).unsqueeze(-1)
        pooled = (attended * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)
        pooled = pooled.reshape(b, vertices, -1)
        delta = self.decoder(torch.cat((pooled, position_embedding), dim=-1))
        if self.visibility_gate:
            support = visible.amax(dim=1).unsqueeze(-1)
            delta = delta * support
        return delta


class ProjectedSubjects(Dataset):
    def __init__(self, records, features, indices):
        self.records, self.features, self.indices = records, features, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = self.indices[item]
        record = self.records[index]
        image_features = np.asarray(self.features[record["feature_indices"]], dtype=np.float32).copy()
        projected = record["projected"]
        # Projected locations are measured in 512x512 crop pixels; normalized
        # coordinates are unchanged by the DINO cache's 512 -> 256 resize.
        grid = projected / 512.0 * 2.0 - 1.0
        grid = np.nan_to_num(grid, nan=2.0, posinf=2.0, neginf=2.0).astype(np.float32)
        base = record["base_mm"]
        center = (base[129] + base[358] + base[133] + base[362]) / 4.0
        position = ((base - center) / SCALE_MM).astype(np.float32)
        dirs = record["camera_centres"] - center[None, :]
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-8)
        # Failed PnP views carry NaN camera centers. Their visibility is false;
        # replace their direction too so masked attention never receives NaNs.
        dirs = np.nan_to_num(dirs, nan=0.0, posinf=0.0, neginf=0.0)
        return (torch.from_numpy(image_features), torch.from_numpy(grid.astype(np.float32)),
                torch.from_numpy(record["visible"].astype(np.float32)), torch.from_numpy(dirs.astype(np.float32)),
                torch.from_numpy(position), torch.from_numpy(record["base_mm"].astype(np.float32)),
                torch.from_numpy(record["target_mm"].astype(np.float32)), record["subject"])


def load_records():
    target_sets = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))["datasets"]
    face_json = json.loads(FS_PATH.read_text(encoding="utf-8"))
    validation_base = {int(r["subject"]): np.asarray(r["positionsCm"], dtype=np.float64).reshape(468, 3)
                       for r in face_json["rows"]}
    corr = np.load(CORRESPONDENCES, allow_pickle=False)
    train_dirs = sorted((p for p in ROOT.glob("atrain-*") if p.is_dir()), key=lambda p: int(p.name.split("-")[-1]))
    val_dirs = sorted((p for p in ROOT.glob("zvalidation-*") if p.is_dir()), key=lambda p: int(p.name.split("-")[-1]))
    train_feature_index = {int(p.name.split("-")[-1]): i for i, p in enumerate(train_dirs)}
    val_feature_index = {int(p.name.split("-")[-1]): i for i, p in enumerate(val_dirs)}
    train_targets = {int(r["subject"]): r for r in target_sets["train"]["rows"]}
    val_targets = {int(r["subject"]): r for r in target_sets["validation"]["rows"]}
    records = []
    for i, subject_raw in enumerate(corr["subject_ids"]):
        subject = int(subject_raw)
        split = "train" if int(corr["split_code"][i]) == 0 else "validation"
        target = train_targets[subject] if split == "train" else val_targets[subject]
        if split == "train":
            base = np.asarray(target["positionsCm"], dtype=np.float64).reshape(468, 3)
            feature_index = train_feature_index[subject]
        else:
            base = validation_base[subject]
            feature_index = len(train_dirs) + val_feature_index[subject]
        records.append({"split": split, "subject": subject,
                        "base_mm": base * 10.0,
                        "target_mm": np.asarray(target["targetPositionsCm"], dtype=np.float64).reshape(468, 3) * 10.0,
                        "reference_ratio": float(target["referenceRatio"]),
                        "reference_points_world": np.asarray(target["referencePointsWorld"], dtype=np.float64),
                        "projected": corr["projected_xy_512"][i].astype(np.float32),
                        "visible": (corr["mask_visible"][i].astype(bool) & corr["valid_view"][i, :, None].astype(bool)),
                        "camera_centres": corr["camera_centres_cm"][i].astype(np.float64) * 10.0,
                        "feature_indices": np.arange(feature_index * 5, (feature_index + 1) * 5)})
    return records, corr, train_dirs, val_dirs


def mesh_metrics(candidate: np.ndarray, target: np.ndarray, reference_ratio: float) -> dict[str, float]:
    p, t = np.asarray(candidate), np.asarray(target)
    distance = lambda q, a, b: float(np.linalg.norm(q[a] - q[b]))
    def tip_projection(q):
        anchors = q[[129, 358, 133, 362]]
        _, _, vt = np.linalg.svd(anchors - anchors.mean(axis=0), full_matrices=False)
        normal = vt[-1]
        if np.dot(normal, q[4] - anchors.mean(axis=0)) < 0:
            normal = -normal
        return float(np.dot(q[4] - q[168], normal))
    width, eye = distance(p, 129, 358), distance(p, 133, 362)
    target_width, target_eye = distance(t, 129, 358), distance(t, 133, 362)
    return {
        "correspondingVertexMeanMm": float(np.linalg.norm(p - t, axis=1).mean()),
        "alarWidthMaeMm": abs(width - target_width),
        "noseLengthMaeMm": abs(distance(p, 168, 4) - distance(t, 168, 4)),
        "nasalHeightMaeMm": abs(distance(p, 168, 2) - distance(t, 168, 2)),
        "tipProjectionMaeMm": abs(tip_projection(p) - tip_projection(t)),
        "widthOverInnerEye": width / max(eye, 1e-8),
        "ratioApePercent": abs(width / max(eye, 1e-8) / reference_ratio - 1) * 100.0,
    }


def metric_summary(rows: list[dict]) -> dict[str, float]:
    keys = ["correspondingVertexMeanMm", "alarWidthMaeMm", "noseLengthMaeMm",
            "nasalHeightMaeMm", "tipProjectionMaeMm", "ratioApePercent"]
    return {key: float(np.mean([r[key] for r in rows])) for key in keys}


def balanced_score(candidate_rows: list[dict], baseline_rows: list[dict]) -> float:
    candidate, baseline = metric_summary(candidate_rows), metric_summary(baseline_rows)
    return float(np.mean([candidate[k] / max(baseline[k], 1e-8) for k in candidate]))


def bootstrap(candidate: np.ndarray, baseline: np.ndarray, seed: int) -> dict:
    delta = np.asarray(candidate) - np.asarray(baseline)
    draws = np.random.default_rng(seed).choice(delta, (50_000, len(delta)), replace=True).mean(axis=1)
    return {"candidateMinusBaseline": float(delta.mean()),
            "ci95": [float(v) for v in np.quantile(draws, [.025, .975])],
            "candidateBetter": int((delta < 0).sum()), "candidateWorse": int((delta > 0).sum())}


@torch.inference_mode()
def predict_metrics(model, loader, device, records, record_indices):
    model.eval()
    result = {}
    cursor = 0
    for batch in loader:
        features, grid, visible, directions, positions, base, target, subject_ids = batch
        features, grid = features.to(device), grid.to(device)
        visible, directions, positions = visible.to(device), directions.to(device), positions.to(device)
        predicted_delta = model(features, grid, visible, directions, positions).cpu().numpy() * SCALE_MM
        base_np, target_np = base.numpy(), target.numpy()
        for j, subject in enumerate(subject_ids):
            rec = records[int(record_indices[cursor])]
            cursor += 1
            candidate = base_np[j] + predicted_delta[j]
            result[int(subject)] = {"candidate": candidate,
                                    "baseline": base_np[j],
                                    "candidateMetrics": mesh_metrics(candidate, target_np[j], rec["reference_ratio"]),
                                    "baselineMetrics": mesh_metrics(base_np[j], target_np[j], rec["reference_ratio"])}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--displacement-loss-weight", type=float, default=1e-4,
                        help="weight on squared normalized vertex displacement")
    parser.add_argument("--smoothness-loss-weight", type=float, default=0.,
                        help="weight on squared per-edge change in predicted displacement")
    parser.add_argument("--orientation-loss-weight", type=float, default=0.,
                        help="weight on a hinge penalty for triangle signed-area ratio below 0.1")
    parser.add_argument("--visibility-gate", action="store_true",
                        help="force zero residual for vertices invisible in every input view")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--mesh-dir", type=Path, default=MESH_DIR)
    args = parser.parse_args()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Projected vertex feature experiment requires CUDA")
    records, corr, train_dirs, val_dirs = load_records()
    fs_topology = json.loads(FS_PATH.read_text(encoding="utf-8"))
    faces_np = np.asarray(fs_topology["triangles"], dtype=np.int64).reshape(-1, 3)
    edges_np = np.unique(np.concatenate((faces_np[:, [0, 1]], faces_np[:, [1, 2]],
                                         faces_np[:, [2, 0]]), axis=0), axis=0)
    faces_t = torch.as_tensor(faces_np, dtype=torch.long, device=device)
    edges_t = torch.as_tensor(edges_np, dtype=torch.long, device=device)
    feature_map = np.load(FEATURES, mmap_mode="r")
    if feature_map.ndim != 4 or feature_map.shape[1:] != (768, 18, 18):
        raise ValueError(f"Unexpected DINO feature cache shape: {feature_map.shape}")
    train_indices = np.asarray([i for i, r in enumerate(records) if r["split"] == "train"], dtype=np.int64)
    val_indices = np.asarray([i for i, r in enumerate(records) if r["split"] == "validation"], dtype=np.int64)
    fit_indices = np.asarray([i for i in train_indices if records[i]["subject"] % 5 != 0], dtype=np.int64)
    early_indices = np.asarray([i for i in train_indices if records[i]["subject"] % 5 == 0], dtype=np.int64)
    train_loader = DataLoader(ProjectedSubjects(records, feature_map, fit_indices), batch_size=2,
                              shuffle=True, num_workers=0, pin_memory=True)
    early_loader = DataLoader(ProjectedSubjects(records, feature_map, early_indices), batch_size=2,
                              shuffle=False, num_workers=0, pin_memory=True)
    validation_loader = DataLoader(ProjectedSubjects(records, feature_map, val_indices), batch_size=2,
                                   shuffle=False, num_workers=0, pin_memory=True)
    model = VertexViewCorrector(visibility_gate=args.visibility_gate).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=.5, patience=3)
    best, best_epoch, stale = float("inf"), 0, 0
    history = []
    for epoch in range(1, 61):
        model.train()
        losses = []
        for batch in train_loader:
            features, grid, visible, directions, positions, base, target, _ = batch
            features, grid = features.to(device, non_blocking=True), grid.to(device, non_blocking=True)
            visible, directions, positions = visible.to(device), directions.to(device), positions.to(device)
            base, target = base.to(device), target.to(device)
            truth = (target - base) / SCALE_MM
            predicted = model(features, grid, visible, directions, positions)
            loss_fit = F.smooth_l1_loss(predicted, truth, beta=0.1)
            loss_displacement = predicted.square().mean()
            edge_delta = predicted[:, edges_t[:, 0]] - predicted[:, edges_t[:, 1]]
            loss_smoothness = edge_delta.square().sum(dim=-1).mean()
            current = base + predicted * SCALE_MM
            tri = current[:, faces_t]
            base_tri = base[:, faces_t]
            cross = torch.cross(tri[:, :, 1] - tri[:, :, 0],
                                tri[:, :, 2] - tri[:, :, 0], dim=-1)
            base_cross = torch.cross(base_tri[:, :, 1] - base_tri[:, :, 0],
                                     base_tri[:, :, 2] - base_tri[:, :, 0], dim=-1)
            area_ratio = (cross * base_cross).sum(dim=-1) / base_cross.square().sum(dim=-1).clamp(min=1e-8)
            loss_orientation = F.relu(.1 - area_ratio).square().mean()
            loss = (loss_fit + args.displacement_loss_weight * loss_displacement +
                    args.smoothness_loss_weight * loss_smoothness +
                    args.orientation_loss_weight * loss_orientation)
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            losses.append(float(loss.item()))
        early = predict_metrics(model, early_loader, device, records, early_indices)
        early_rows = [{"subject": sid, **entry["candidateMetrics"]} for sid, entry in early.items()]
        baseline_rows = [{"subject": sid, **entry["baselineMetrics"]} for sid, entry in early.items()]
        early_score = balanced_score(early_rows, baseline_rows)
        scheduler.step(early_score)
        history.append({"epoch": epoch, "trainLoss": float(np.mean(losses)), "earlyBalancedRelativeScore": early_score})
        print(f"epoch {epoch:02d}: loss {np.mean(losses):.5f}; early balanced score {early_score:.4f}", flush=True)
        if early_score < best - 1e-4:
            best, best_epoch, stale = early_score, epoch, 0
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            temp = args.checkpoint.with_suffix(args.checkpoint.suffix + ".tmp")
            torch.save(model.state_dict(), temp); os.replace(temp, args.checkpoint)
        else:
            stale += 1
        if stale >= 9:
            break
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    validation = predict_metrics(model, validation_loader, device, records, val_indices)
    val_ids = sorted(validation)
    candidate_rows = [{"subject": sid, **validation[sid]["candidateMetrics"]} for sid in val_ids]
    baseline_rows = [{"subject": sid, **validation[sid]["baselineMetrics"]} for sid in val_ids]

    # Dense scan surface scores use the established fixed sampling/alignment protocol.
    val_target_map = {r["subject"]: r for r in records if r["split"] == "validation"}
    fs_report = json.loads(BASE_REPORT.read_text(encoding="utf-8"))["rows"]
    report_map = {int(r["subject"]): r for r in fs_report}
    fs = json.loads(FS_PATH.read_text(encoding="utf-8"))
    faces = faces_np
    region_faces = np.load(alar.ASSETS, allow_pickle=False)["key_region_faces"].astype(np.int64)
    val_rows = [report_map[sid] for sid in val_ids]
    target_full = {int(r["subject"]): r for r in json.loads(TARGETS_PATH.read_text(encoding="utf-8"))["datasets"]["validation"]["rows"]}
    target_rows = {sid: target_full[sid] for sid in val_ids}
    surfaces = alar.load_surfaces(val_rows, target_rows, faces, region_faces)
    fs_positions = {int(r["subject"]): np.asarray(r["faceStudioPositionsMm"], dtype=np.float64).reshape(468, 3)
                    for r in val_rows}
    candidate_world, baseline_world = {}, {}
    for sid in val_ids:
        points = validation[sid]["candidate"]
        anchor_target = np.asarray(target_full[sid]["referencePointsWorld"], dtype=np.float64)
        rot, scale, trans = alar.similarity_transform(points[alar.ANCHORS], anchor_target)
        candidate_world[sid] = scale * points @ rot + trans
        baseline_world[sid] = fs_positions[sid]
    candidate_surface = alar.score_surfaces(val_rows, candidate_world, faces, surfaces)
    baseline_surface = alar.score_surfaces(val_rows, baseline_world, faces, surfaces)
    cand_whole = np.asarray([r["wholeSurface"]["mean_mm"] for r in candidate_surface])
    base_whole = np.asarray([r["wholeSurface"]["mean_mm"] for r in baseline_surface])
    cand_face = np.asarray([r["faceRegionSurface"]["mean_mm"] for r in candidate_surface])
    base_face = np.asarray([r["faceRegionSurface"]["mean_mm"] for r in baseline_surface])
    surface = {"candidateWholeMeanMm": float(cand_whole.mean()), "baselineWholeMeanMm": float(base_whole.mean()),
               "wholeCandidateMinusBaseline": bootstrap(cand_whole, base_whole, 202612241),
               "candidateFaceRegionMeanMm": float(cand_face.mean()), "baselineFaceRegionMeanMm": float(base_face.mean()),
               "faceCandidateMinusBaseline": bootstrap(cand_face, base_face, 202612242),
               "candidateRows": candidate_surface, "baselineRows": baseline_surface}

    args.mesh_dir.mkdir(parents=True, exist_ok=True)
    quality = {key: 0 for key in ("degenerate", "orientationFlips", "areaRatioBelow0_1", "areaRatioAbove10")}
    for sid in val_ids:
        candidate_cm = validation[sid]["candidate"] / 10.0
        q = alar.mesh_quality(validation[sid]["baseline"], candidate_cm * 10, faces)
        for key in quality: quality[key] += q[key]
        write_ply(args.mesh_dir / f"validation-{sid:03d}.ply", SimpleNamespace(vertices=candidate_cm, triangles=faces))
    metric_deltas = {}
    for key in candidate_rows[0]:
        if key == "subject": continue
        c = np.asarray([r[key] for r in candidate_rows]); b = np.asarray([r[key] for r in baseline_rows])
        metric_deltas[key] = {"candidateMean": float(c.mean()), "baselineMean": float(b.mean()),
                              "paired": bootstrap(c, b, 202612250 + len(metric_deltas))}
    result = {
        "method": "per-vertex image features sampled at PnP-projected Face Studio vertices, fused across visible views, and decoded to a 3D residual",
        "trainingSubjects": len(fit_indices), "earlyStopSubjects": len(early_indices), "validationSubjects": len(val_indices),
        "bestEpoch": best_epoch, "bestEarlyBalancedRelativeScore": best,
        "trainingLossWeights": {"displacement": args.displacement_loss_weight,
                                "edgeSmoothness": args.smoothness_loss_weight,
                                "triangleOrientation": args.orientation_loss_weight},
        "visibilityGate": args.visibility_gate,
        "selectionProtocol": "Subject-disjoint 80/20 training split; early-stop checkpoint selected by equal relative error across corresponding vertices, alar width, nose length, nasal height, tip projection and width/IOD ratio. The 11 validation scans were not used for selection.",
        "inputProvenance": "PnP is estimated from the Face Studio mesh, 2D MediaPipe landmarks detected on the input crop, and calibrated camera intrinsics; scan geometry is not used by the image-feature projection.",
        "validationMetrics": metric_deltas, "surfaceMetrics": surface, "meshQuality": quality,
        "validationPredictions": {str(sid): {"candidateMetrics": validation[sid]["candidateMetrics"],
                                               "baselineMetrics": validation[sid]["baselineMetrics"]} for sid in val_ids},
        "history": history,
        "limitations": ["Small 11-subject validation cohort.", "Calibrated camera intrinsics come from the controlled RealDenseFace capture; ordinary uncalibrated phone generalization is not tested.", "Scan-surface distances use the established four-anchor alignment for scoring.", "Projected PnP locations have occasional failed views; the feature model uses mask-supported views only."],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("validationPredictions", "history", "surfaceMetrics")}, indent=2))


if __name__ == "__main__":
    main()
