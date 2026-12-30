"""Pretrain a tiny RGB-only normal/depth student on identity-split HumanStereoPreview."""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path('/content/workspace')
DEST = Path('/content/nvme_cache/agent2_humanstereo_preview')
ART = ROOT / 'artifacts/agent2_colab_explorer'
WAVE = os.environ.get('AGENT2_WAVE', 'w67')
DEPTH_WEIGHT = float(os.environ.get('AGENT2_DEPTH_WEIGHT', '0.25'))
RESULT = ART / f'agent2_{WAVE}_tiny_geometry_student_result.json'
WEIGHTS = ART / f'agent2_{WAVE}_tiny_geometry_student_weights.npz'
PROGRESS = ART / f'agent2_{WAVE}_tiny_geometry_student_progress.json'
DRIVE_CHECKPOINT = Path(f'/content/drive/MyDrive/face-studio-colab/data/agent2_research/{WAVE}_student_checkpoint.pt')
PREFIXES = ('image_left', 'depth_map_phys_left', 'normal_map_left', 'mask_left')
SEED = 6700
EPOCHS = 10
DEVICE = torch.device('cuda')


def session_key(subject: str, name: str):
    for prefix in ('depth_map_phys_left_', 'normal_map_left_', 'image_left_', 'mask_left_'):
        if name.startswith(prefix):
            return f'{subject}|{name[len(prefix):].rsplit(".", 1)[0]}'
    return None


def load_npz_array(path: Path):
    with np.load(path, allow_pickle=False) as archive:
        if 'arr_0' not in archive.files:
            raise ValueError(f'{path.name} does not contain arr_0')
        return np.asarray(archive['arr_0'])


def crop_box(mask: np.ndarray):
    ys, xs = np.where(mask)
    if len(xs) < 64:
        raise ValueError('foreground mask is empty or too small')
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    side = max(x1 - x0, y1 - y0) * 1.15
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return (math.floor(cx - side / 2), math.floor(cy - side / 2),
            math.ceil(cx + side / 2), math.ceil(cy + side / 2))


def prepare_sample(paths: dict[str, Path]):
    with Image.open(paths['image_left']) as image:
        rgb = np.asarray(image.convert('RGB'))
    mask = load_npz_array(paths['mask_left']).astype(bool)
    depth = load_npz_array(paths['depth_map_phys_left']).astype(np.float32)
    normal = load_npz_array(paths['normal_map_left']).astype(np.float32)
    if rgb.shape[:2] != mask.shape or depth.shape != mask.shape or normal.shape != (*mask.shape, 3):
        raise ValueError('RGB/depth/normal/mask dimensions do not match')
    valid = mask & np.isfinite(depth) & np.isfinite(normal).all(axis=-1)
    if int(valid.sum()) < 256:
        raise ValueError('too few valid foreground pixels')
    center = float(np.median(depth[valid]))
    q25, q75 = np.quantile(depth[valid], (0.25, 0.75))
    scale = float((q75 - q25) / 1.349)
    if not np.isfinite(scale) or scale < 1e-5:
        scale = float(np.std(depth[valid]))
    if not np.isfinite(scale) or scale < 1e-5:
        raise ValueError('depth target has no usable scale')
    depth_norm = np.zeros_like(depth, dtype=np.float32)
    depth_norm[valid] = np.clip((depth[valid] - center) / scale, -4.0, 4.0)
    normal_norm = np.zeros_like(normal, dtype=np.float32)
    lengths = np.linalg.norm(normal, axis=-1)
    normal_valid = valid & (lengths > 1e-6)
    normal_norm[normal_valid] = normal[normal_valid] / lengths[normal_valid, None]
    valid &= normal_valid
    box = crop_box(valid)
    rgb_crop = Image.fromarray(rgb).crop(box).resize((64, 64), Image.Resampling.BILINEAR)
    mask_crop = Image.fromarray(valid.astype(np.uint8) * 255).crop(box).resize(
        (64, 64), Image.Resampling.NEAREST)
    x = np.asarray(rgb_crop, dtype=np.float32).transpose(2, 0, 1) / 255.0
    m = np.asarray(mask_crop, dtype=np.uint8)[None] > 0
    targets = []
    for channel in range(3):
        im = Image.fromarray(normal_norm[:, :, channel], mode='F').crop(box).resize(
            (64, 64), Image.Resampling.BILINEAR)
        targets.append(np.asarray(im, dtype=np.float32))
    d_im = Image.fromarray(depth_norm, mode='F').crop(box).resize(
        (64, 64), Image.Resampling.BILINEAR)
    d = np.asarray(d_im, dtype=np.float32)
    y = np.concatenate((np.stack(targets), d[None]), axis=0)
    n = np.linalg.norm(y[:3], axis=0, keepdims=True)
    y[:3] = np.divide(y[:3], np.maximum(n, 1e-6), where=np.ones_like(y[:3], dtype=bool))
    m &= np.isfinite(y).all(axis=0, keepdims=True)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    return x.astype(np.float32), y.astype(np.float32), m.astype(np.float32)


class TinyGeometryStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 3, stride=2, padding=1, groups=16, bias=False),
            nn.Conv2d(16, 24, 1), nn.BatchNorm2d(24), nn.ReLU(inplace=True),
            nn.Conv2d(24, 24, 3, stride=2, padding=1, groups=24, bias=False),
            nn.Conv2d(24, 32, 1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(32, 24, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(24, 16, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 4, 1),
        )

    def forward(self, image):
        z = self.encoder(image)
        z = F.interpolate(z, size=(64, 64), mode='bilinear', align_corners=False)
        return self.decoder(z)


def masked_loss(prediction, target, mask):
    pred_n = F.normalize(prediction[:, :3], dim=1, eps=1e-6)
    target_n = F.normalize(target[:, :3], dim=1, eps=1e-6)
    normal_loss = ((1.0 - (pred_n * target_n).sum(dim=1, keepdim=True).clamp(-1, 1)) * mask).sum()
    depth_loss = (F.smooth_l1_loss(prediction[:, 3:4], target[:, 3:4], reduction='none') * mask).sum()
    denom = mask.sum().clamp_min(1.0)
    return normal_loss / denom + DEPTH_WEIGHT * depth_loss / denom


def shuffled_targets(train_indices: np.ndarray, subjects: np.ndarray, seed: int):
    rng = np.random.default_rng(seed)
    by_subject = {s: train_indices[subjects[train_indices] == s]
                  for s in np.unique(subjects[train_indices])}
    train_subjects = np.asarray(list(by_subject), dtype=object)
    result = np.empty(len(train_indices), dtype=np.int64)
    for j, index in enumerate(train_indices):
        other = train_subjects[train_subjects != subjects[index]]
        chosen = other[int(rng.integers(len(other)))]
        result[j] = int(rng.choice(by_subject[chosen]))
    return result


def fit_arm(x, y, masks, train_indices, target_indices, seed, arm):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = TinyGeometryStudent().to(DEVICE)
    count = sum(parameter.numel() for parameter in model.parameters())
    if count > 100_000:
        raise RuntimeError(f'parameter cap failed: {count}')
    ds = TensorDataset(torch.from_numpy(x[train_indices]), torch.from_numpy(y[target_indices]),
                       torch.from_numpy(masks[train_indices]))
    loader = DataLoader(ds, batch_size=64, shuffle=True, num_workers=0, pin_memory=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    losses = []
    model.train()
    for epoch in range(EPOCHS):
        total = 0.0
        for xb, yb, mb in loader:
            xb, yb, mb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True), mb.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = masked_loss(model(xb), yb, mb)
            if not torch.isfinite(loss):
                raise RuntimeError(f'{arm} produced non-finite loss at epoch {epoch + 1}')
            loss.backward()
            opt.step()
            total += float(loss.detach().item())
        losses.append(total / max(len(loader), 1))
        checkpoint_path = DRIVE_CHECKPOINT.with_name(f'agent2_{WAVE}_{arm}_checkpoint.pt')
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'epoch': epoch + 1, 'seed': seed,
                    'model': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    'losses': losses}, checkpoint_path.with_suffix('.partial'))
        checkpoint_path.with_suffix('.partial').replace(checkpoint_path)
        progress = {'status': 'IN_PROGRESS', 'arm': arm, 'completedEpochs': epoch + 1,
                    'epochs': EPOCHS, 'losses': losses}
        PROGRESS.write_text(json.dumps(progress, indent=2) + '\n')
        print(f'{arm} epoch {epoch + 1}/{EPOCHS} masked loss={losses[-1]:.6f}', flush=True)
    return model, count, losses


@torch.no_grad()
def evaluate(model, x, y, masks, indices, subject_ids):
    model.eval()
    outputs = []
    for start in range(0, len(indices), 64):
        batch = indices[start:start + 64]
        pred = model(torch.from_numpy(x[batch]).to(DEVICE)).cpu().numpy()
        outputs.append(pred)
    pred = np.concatenate(outputs, axis=0)
    per_subject = {}
    for j, index in enumerate(indices):
        mask = masks[index, 0] > 0.5
        if not mask.any():
            continue
        pn = pred[j, :3]
        pn /= np.maximum(np.linalg.norm(pn, axis=0, keepdims=True), 1e-6)
        tn = y[index, :3]
        dot = np.clip(np.sum(pn * tn, axis=0), -1.0, 1.0)
        angle = float(np.mean(np.degrees(np.arccos(dot[mask]))))
        depth_rmse = float(np.sqrt(np.mean((pred[j, 3][mask] - y[index, 3][mask]) ** 2)))
        sid = str(subject_ids[index])
        per_subject.setdefault(sid, []).append((angle, depth_rmse))
    return {sid: np.mean(values, axis=0) for sid, values in per_subject.items()}


def bootstrap_delta(candidate, baseline, metric_index, seed):
    ids = sorted(set(candidate) & set(baseline))
    delta = np.asarray([candidate[sid][metric_index] - baseline[sid][metric_index] for sid in ids], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(10_000, len(ids)))
    ci = np.quantile(delta[draws].mean(axis=1), (0.025, 0.975))
    return {'meanCandidateMinusBaseline': float(delta.mean()), 'ci95': [float(ci[0]), float(ci[1])],
            'subjects': len(ids), 'bootstrapResamples': 10_000}


def main():
    started = time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W67 requires the Colab Pro NVIDIA L4 worker.')
    if not DEST.is_dir():
        raise RuntimeError(f'W66 ephemeral dataset is missing: {DEST}')
    ART.mkdir(parents=True, exist_ok=True)
    samples = {}
    for folder in DEST.iterdir():
        if not folder.is_dir() or folder.name in ('.cache', 'manifest'):
            continue
        for path in folder.iterdir():
            for prefix in PREFIXES:
                marker = prefix + '_'
                if path.is_file() and path.name.startswith(marker):
                    stem = path.name[len(marker):].rsplit('.', 1)[0]
                    key = f'{folder.name}|{stem}'
                    samples.setdefault(key, {})[prefix] = path
                    break
    rows = [(key, parts) for key, parts in sorted(samples.items())
            if all(prefix in parts for prefix in PREFIXES)]
    subject_names = sorted({key.split('|', 1)[0] for key, _ in rows})
    if len(subject_names) != 103 or len(rows) != 1438:
        raise RuntimeError(f'W67 data inventory mismatch: subjects={len(subject_names)} sessions={len(rows)}')
    x_rows, y_rows, m_rows, sids = [], [], [], []
    for index, (key, parts) in enumerate(rows):
        a, b, c = prepare_sample(parts)
        x_rows.append(a); y_rows.append(b); m_rows.append(c); sids.append(key.split('|', 1)[0])
        if (index + 1) % 100 == 0 or index + 1 == len(rows):
            print(f'prepared HumanStereo sessions {index + 1}/{len(rows)}', flush=True)
    x = np.stack(x_rows).astype(np.float32)
    y = np.stack(y_rows).astype(np.float32)
    masks = np.stack(m_rows).astype(np.float32)
    global subjects_global
    subjects_global = np.asarray(sids, dtype=str)
    rng = np.random.default_rng(SEED)
    shuffled_subjects = np.asarray(subject_names, dtype=object).copy()
    rng.shuffle(shuffled_subjects)
    val_names = set(map(str, shuffled_subjects[:max(1, int(round(0.20 * len(subject_names))))]))
    val_indices = np.flatnonzero(np.isin(subjects_global, list(val_names)))
    train_indices = np.flatnonzero(~np.isin(subjects_global, list(val_names)))
    train_subjects = set(subjects_global[train_indices].tolist())
    val_subjects = set(subjects_global[val_indices].tolist())
    if train_subjects & val_subjects or len(val_subjects) < 20:
        raise RuntimeError('W67 identity split integrity failed')

    weights = masks[train_indices]
    baseline = (y[train_indices] * weights).sum(axis=0) / np.maximum(weights.sum(axis=0), 1.0)
    norm = np.linalg.norm(baseline[:3], axis=0, keepdims=True)
    baseline[:3] /= np.maximum(norm, 1e-6)
    baseline_pred = np.broadcast_to(baseline, (len(val_indices), *baseline.shape)).copy()
    # Pixel-mean baseline is measured on exactly the same held-out sessions and masks.
    base_metrics = {}
    for j, index in enumerate(val_indices):
        mask = masks[index, 0] > 0.5
        pn = baseline_pred[j, :3]
        dot = np.clip(np.sum(pn * y[index, :3], axis=0), -1.0, 1.0)
        vals = (float(np.mean(np.degrees(np.arccos(dot[mask])))),
                float(np.sqrt(np.mean((baseline_pred[j, 3][mask] - y[index, 3][mask]) ** 2))))
        base_metrics.setdefault(str(subjects_global[index]), []).append(vals)
    baseline_by_subject = {sid: np.mean(values, axis=0) for sid, values in base_metrics.items()}

    aligned_model, parameter_count, aligned_losses = fit_arm(
        x, y, masks, train_indices, train_indices, SEED, 'aligned')
    aligned_by_subject = evaluate(aligned_model, x, y, masks, val_indices, subjects_global)
    aligned_state = {name: tensor.detach().cpu().numpy().copy()
                     for name, tensor in aligned_model.state_dict().items()}
    del aligned_model
    torch.cuda.empty_cache()

    permutation = shuffled_targets(train_indices, subjects_global, SEED + 1)
    shuffled_model, shuffled_parameters, shuffled_losses = fit_arm(
        x, y, masks, train_indices, permutation, SEED + 1, 'shuffled')
    shuffled_by_subject = evaluate(shuffled_model, x, y, masks, val_indices, subjects_global)
    del shuffled_model
    torch.cuda.empty_cache()
    if parameter_count != shuffled_parameters or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise RuntimeError('W67 architecture parity or finite-data gate failed')
    aligned_metrics = {
        'normalAngularErrorDeg': bootstrap_delta(aligned_by_subject, baseline_by_subject, 0, SEED + 10),
        'normalizedDepthRmse': bootstrap_delta(aligned_by_subject, baseline_by_subject, 1, SEED + 11),
    }
    shuffled_metrics = {
        'normalAngularErrorDeg': bootstrap_delta(shuffled_by_subject, baseline_by_subject, 0, SEED + 20),
        'normalizedDepthRmse': bootstrap_delta(shuffled_by_subject, baseline_by_subject, 1, SEED + 21),
    }
    normal_gate = aligned_metrics['normalAngularErrorDeg']['ci95'][1] < 0
    depth_gate = aligned_metrics['normalizedDepthRmse']['ci95'][1] < 0
    null_not_reproducing = all(shuffled_metrics[key]['ci95'][0] >= 0
                               for key in shuffled_metrics)
    status = 'pretraining_gate_passed' if normal_gate and depth_gate and null_not_reproducing else 'pretraining_gate_failed'
    with WEIGHTS.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, **aligned_state)
    WEIGHTS.with_suffix('.partial').replace(WEIGHTS)
    result = {
        'campaign': 'agent2_face_studio_3d_accuracy', 'experiment': f'agent2_{WAVE}_tiny_geometry_student',
        'status': status, 'dataset': 'asergiu/HumanStereoPreview', 'license': 'cc-by-nc-4.0',
        'subjects': 103, 'sessions': 1438, 'trainingSubjects': len(train_subjects),
        'validationSubjects': len(val_subjects), 'trainingSessions': len(train_indices),
        'validationSessions': len(val_indices), 'input': 'one RGB 64x64 crop per forward pass; shared weights for later five-view use',
        'trainingOnlyLabels': ['left physical depth map', 'left normal map', 'left foreground mask'],
        'calibrationUsed': False, 'meshSurfaceGroundTruth': False,
        'architecture': 'depthwise-separable 64x64 RGB encoder and compact upsampling decoder; 3 normal channels plus normalized-depth channel',
        'parameterCount': parameter_count, 'parameterLimit': 100000, 'epochsPerArm': EPOCHS,
        'depthLossWeight': DEPTH_WEIGHT,
        'seed': SEED, 'normalization': 'per-session robust in-mask depth median and IQR scale; unit normals',
        'alignedTrainingLoss': aligned_losses, 'shuffledTrainingLoss': shuffled_losses,
        'alignedStudentMinusTrainPixelMean': aligned_metrics,
        'shuffledTargetControlMinusTrainPixelMean': shuffled_metrics,
        'decisionGates': {'alignedNormalCiUpperBelowZero': normal_gate,
                          'alignedDepthCiUpperBelowZero': depth_gate,
                          'shuffledControlHasNoImprovement': null_not_reproducing},
        'finalWeights': str(WEIGHTS.relative_to(ROOT)), 'gpuName': torch.cuda.get_device_name(0),
        'runtimeSec': round(time.time() - started, 3),
        'claimBoundary': 'Synthetic held-out map prediction only. No RDF-232, RDF-11, external scan, mesh, browser-latency, or production improvement is claimed.'
    }
    RESULT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    PROGRESS.write_text(json.dumps({'status': 'COMPLETE', 'resultStatus': status,
                                    'completedEpochs': {'aligned': EPOCHS, 'shuffled': EPOCHS}}, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
