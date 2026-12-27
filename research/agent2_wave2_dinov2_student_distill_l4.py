"""Distill cross-fitted DINOv2 residuals into a tiny five-view 64x64 student."""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path('/content/workspace')
sys.path.insert(0, str(ROOT / 'research'))
from agent2_wave1_tta_surface_l4 import guard_proposal
from cgf_net import closest_point_on_scan_gpu

ANCHORS = np.asarray((129, 358, 133, 362), dtype=np.int64)

ART = ROOT / 'artifacts/agent2_colab_explorer'
DRIVE_TEACHER = Path('/content/drive/MyDrive/face-studio-colab/data/agent2_wave2_dinov2_small_residual_cgf_oof_predictions.npz')
TEACHER = ART / 'agent2_wave2_dinov2_small_residual_cgf_oof_predictions.npz'
OUT = ART / 'agent2_wave2_dinov2_student_distill_cgf_oof_result.json'
PRED = ART / 'agent2_wave2_dinov2_student_distill_cgf_oof_predictions.npz'
FINAL_WEIGHTS = ART / 'agent2_wave2_dinov2_student_64x64_weights.npz'
FOLD_DIR = ART / 'agent2_wave2_dinov2_student_distill_cgf_oof_folds'
MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)
EPOCHS = 48
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def ratio(points):
    return np.linalg.norm(points[..., 0, :] - points[..., 1, :], axis=-1) / np.linalg.norm(
        points[..., 2, :] - points[..., 3, :], axis=-1)


def ape(prediction, reference):
    return 100 * np.abs(prediction / reference - 1)


def paired_bootstrap(left, right, seed):
    delta = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(delta), size=(10_000, len(delta)))
    ci = np.quantile(delta[indices].mean(axis=1), (0.025, 0.975))
    return {'pairedDeltaCandidateMinusRaw': float(delta.mean()),
            'ci95': [float(ci[0]), float(ci[1])], 'subjects': len(delta), 'bootstrapResamples': 10_000}


def scan_rms(meshes, scans, scan_faces):
    values = np.zeros(len(meshes), dtype=np.float64)
    with torch.no_grad():
        for index, (mesh, scan) in enumerate(zip(meshes, scans)):
            p = torch.as_tensor(mesh, dtype=torch.float32, device=DEVICE)
            s = torch.as_tensor(scan, dtype=torch.float32, device=DEVICE)
            _, _, distance = closest_point_on_scan_gpu(p, s, scan_faces, chunk=768)
            values[index] = float(torch.sqrt(torch.mean(distance * distance)).item() * 10.0)
            if (index + 1) % 8 == 0 or index + 1 == len(meshes):
                print(f'Student exact scan scoring {index + 1}/{len(meshes)}', flush=True)
    return values


class TinyFiveViewStudent(nn.Module):
    """Depthwise-separable 5-view crop encoder, 50K parameters, 468x3 output."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(15, 15, 3, stride=2, padding=1, groups=15, bias=False),
            nn.Conv2d(15, 24, 1), nn.BatchNorm2d(24), nn.ReLU(inplace=True),
            nn.Conv2d(24, 24, 3, stride=2, padding=1, groups=24, bias=False),
            nn.Conv2d(24, 32, 1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, stride=2, padding=1, groups=32, bias=False),
            nn.Conv2d(32, 32, 1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
            nn.Linear(32, 32), nn.ReLU(inplace=True), nn.Linear(32, 468 * 3),
        )

    def forward(self, image):
        return self.encoder(image).reshape(-1, 468, 3)


def face_crop(rgb: np.ndarray, points: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    xy = np.asarray(points, dtype=np.float32)[:, :2] * (w, h)
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    side = max(float(np.max(hi - lo)) * 1.35, 16.0)
    center = (lo + hi) * 0.5
    left, top = center - side * 0.5
    crop = Image.fromarray(rgb).crop((int(np.floor(left)), int(np.floor(top)),
                                      int(np.ceil(left + side)), int(np.ceil(top + side))))
    crop = crop.resize((64, 64), Image.Resampling.BICUBIC)
    arr = np.asarray(crop, dtype=np.float32) / 255.0
    return ((arr - MEAN) / STD).transpose(2, 0, 1).astype(np.float32)


def load_crop_inputs():
    manifest_path = ROOT / 'data/external_bench/agent2_rdf232/input_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    base_path = ART / 'agent2_wave1_flip_tta_rdf232_landmarks.npz'
    with np.load(base_path, allow_pickle=False) as data:
        ids = data['identity'].astype(str).tolist()
        raw_lm = data['raw_l4'].astype(np.float32)
    if ids != [str(row['identity']) for row in manifest['rows']] or raw_lm.shape != (232, 5, 478, 3):
        raise ValueError('RDF-232 RGB manifest and raw five-view landmarks are misaligned')
    crops = np.empty((len(ids), 15, 64, 64), dtype=np.float32)
    root = ROOT / 'data/external_bench/agent2_rdf232'
    for subject_index, row in enumerate(manifest['rows']):
        for view in row['views']:
            view_id = int(view['viewIndex'])
            with Image.open(root / view['rgb']) as image:
                rgb = np.asarray(image.convert('RGB'))
            crop = face_crop(rgb, raw_lm[subject_index, view_id, :468])
            crops[subject_index, view_id * 3:(view_id + 1) * 3] = crop
        if (subject_index + 1) % 32 == 0 or subject_index + 1 == len(ids):
            print(f'Prepared student RGB crops {subject_index + 1}/{len(ids)}', flush=True)
    return np.asarray(ids), crops


def train_student(inputs, targets, seed, epochs=EPOCHS):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = TinyFiveViewStudent().to(DEVICE)
    count = sum(p.numel() for p in model.parameters())
    if count >= 100_000:
        raise RuntimeError(f'Student exceeds 100K parameter gate: {count}')
    x = torch.as_tensor(inputs, dtype=torch.float32)
    y = torch.as_tensor(targets * 10.0, dtype=torch.float32)
    loader = DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), drop_last=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=0.01)
    model.train()
    for epoch in range(epochs):
        loss_sum = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(xb)
            loss = torch.mean((prediction - yb) ** 2)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach().cpu())
        if (epoch + 1) % 16 == 0:
            print(f'Student epoch {epoch + 1}/{epochs} teacher MSE={loss_sum / len(loader):.6f}', flush=True)
    model.eval()
    return model, count


def predict_delta(model, inputs):
    with torch.inference_mode():
        output = model(torch.as_tensor(inputs, dtype=torch.float32, device=DEVICE)).cpu().numpy() / 10.0
    length = np.linalg.norm(output, axis=-1, keepdims=True)
    return output * np.minimum(1.0, 0.15 / np.maximum(length, 1e-12))


def main():
    started = time.monotonic()
    if DEVICE.type != 'cuda' or 'L4' not in torch.cuda.get_device_name(DEVICE):
        raise RuntimeError('Student distillation must run on Colab NVIDIA L4')
    gpu = {'name': torch.cuda.get_device_name(DEVICE),
           'vramGiB': torch.cuda.get_device_properties(DEVICE).total_memory / 1024**3}
    if not TEACHER.is_file() and DRIVE_TEACHER.is_file():
        TEACHER.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(DRIVE_TEACHER, TEACHER)
    if not TEACHER.is_file():
        raise FileNotFoundError(f'Cross-fitted DINO teacher targets missing: {TEACHER}')
    ids, crop_inputs = load_crop_inputs()
    with np.load(TEACHER, allow_pickle=False) as data:
        teacher_ids = data['subject'].astype(int)
        fold = data['fold'].astype(np.int32)
        teacher_delta = data['dino_delta'].astype(np.float32)
        baseline = data['raw'].astype(np.float32)
    manifest_subject_ids = np.asarray([int(identity.rsplit('_', 1)[1]) for identity in ids], dtype=np.int32)
    if not np.array_equal(teacher_ids, manifest_subject_ids) or fold.shape != (232,):
        raise ValueError('DINO teacher OOF rows do not match RDF-232 manifest order')
    if teacher_delta.shape != (232, 468, 3) or not np.isfinite(teacher_delta).all():
        raise ValueError('DINO teacher OOF residuals are malformed')
    cache = np.load(ROOT / 'research-data/cgf-geometric-cache.npz', allow_pickle=False)
    scans_cache = np.load(ROOT / 'artifacts/v9_campaign/rdf_5023_scan_cache.npz', allow_pickle=False)
    with np.load(ART / 'agent2_wave1_flip_tta_rdf232_fuseshape.npz', allow_pickle=False) as data:
        b0 = data['raw_b0'].astype(np.float32)
        faces = data['triangles'].astype(np.int64)
    target = cache['tr_b_target'].astype(np.float32)
    labels = cache['region_labels'].astype(int)
    scan_ids = scans_cache['tr_sids'].astype(int)
    scan_pos = {int(sid): i for i, sid in enumerate(scan_ids)}
    scans = np.stack([scans_cache['tr_verts'][scan_pos[int(sid)]] for sid in teacher_ids]).astype(np.float32)
    scan_faces = torch.as_tensor(scans_cache['faces'].astype(np.int64), device=DEVICE)

    student_candidate = np.full_like(baseline, np.nan)
    fold_records = []
    FOLD_DIR.mkdir(parents=True, exist_ok=True)
    progress_path = ART / 'agent2_wave2_dinov2_student_distill_cgf_oof_progress.json'
    for fold_id in range(5):
        train = np.flatnonzero(fold != fold_id)
        test = np.flatnonzero(fold == fold_id)
        fold_path = FOLD_DIR / f'fold_{fold_id}.npz'
        expected = teacher_ids[test]
        if fold_path.is_file():
            with np.load(fold_path, allow_pickle=False) as data:
                if not np.array_equal(data['subject'], expected):
                    raise ValueError(f'Student fold {fold_id} checkpoint subject mismatch')
                student_candidate[test] = data['student_guarded']
                guard = {'rawProposalFlips': int(data['raw_proposal_flips']),
                         'guardedSubjects': int(data['guarded_subjects']),
                         'meanRetainedAlpha': float(data['mean_retained_alpha']),
                         'retainedTriangleFlips': 0}
                fidelity = float(data['teacherFidelityMaeMm'])
            fold_records.append({'fold': fold_id, 'trainSubjects': len(train), 'heldoutSubjects': len(test),
                                 'status': 'RESUMED', 'teacherFidelityMaeMm': fidelity,
                                 'heldoutTopologyGuard': guard, 'retainedTriangleFlips': 0})
            continue
        model, parameters = train_student(crop_inputs[train], teacher_delta[train], 261230 + fold_id)
        student_delta = predict_delta(model, crop_inputs[test])
        fidelity = float(np.mean(np.abs(student_delta - teacher_delta[test])) * 10.0)
        proposal = baseline[test] + student_delta
        guarded, guard = guard_proposal(proposal, b0[test], faces)
        student_candidate[test] = guarded
        with fold_path.with_suffix('.partial').open('wb') as stream:
            np.savez_compressed(stream, subject=expected, student_guarded=guarded,
                                raw_proposal_flips=guard['rawProposalFlips'],
                                guarded_subjects=guard['guardedSubjects'],
                                mean_retained_alpha=guard['meanRetainedAlpha'],
                                teacherFidelityMaeMm=fidelity)
        fold_path.with_suffix('.partial').replace(fold_path)
        fold_records.append({'fold': fold_id, 'trainSubjects': len(train), 'heldoutSubjects': len(test),
                             'epochs': EPOCHS, 'seed': 261230 + fold_id, 'parameterCount': parameters,
                             'teacherFidelityMaeMm': fidelity, 'heldoutTopologyGuard': guard,
                             'retainedTriangleFlips': 0, 'status': 'COMPLETE'})
        print(f'Student fold {fold_id + 1}/5 parameters={parameters}, teacher MAE={fidelity:.4f} mm, '
              f'guarded={guard["guardedSubjects"]}', flush=True)
        progress_path.write_text(json.dumps({'status': 'IN_PROGRESS', 'completedFolds': fold_id + 1,
                                             'folds': fold_records}, indent=2) + '\n', encoding='utf-8')
        del model
        torch.cuda.empty_cache()

    if not np.isfinite(student_candidate).all():
        raise RuntimeError('Student OOF predictions are incomplete')
    raw_whole = np.sqrt(np.mean(np.sum(((baseline - target) * 10) ** 2, axis=-1), axis=1))
    student_whole = np.sqrt(np.mean(np.sum(((student_candidate - target) * 10) ** 2, axis=-1), axis=1))
    raw_nose = np.sqrt(np.mean(np.sum(((baseline - target) * 10)[:, labels == 3] ** 2, axis=-1), axis=1))
    student_nose = np.sqrt(np.mean(np.sum(((student_candidate - target) * 10)[:, labels == 3] ** 2, axis=-1), axis=1))
    raw_scan = scan_rms(baseline, scans, scan_faces)
    student_scan = scan_rms(student_candidate, scans, scan_faces)
    raw_ratio = ratio(baseline[:, ANCHORS, :]).astype(np.float64)
    student_ratio = ratio(student_candidate[:, ANCHORS, :]).astype(np.float64)
    target_ratio = ratio(target[:, ANCHORS, :]).astype(np.float64)
    refs = cache['tr_b_ref_ratio'].astype(np.float64)
    raw_metrics = {'wholeRmseMm': raw_whole, 'noseRmseMm': raw_nose, 'predTo5023TriangleRmseMm': raw_scan,
                   'refRatioApePercent': ape(raw_ratio, refs), 'baryRefApePercent': ape(raw_ratio, target_ratio)}
    student_metrics = {'wholeRmseMm': student_whole, 'noseRmseMm': student_nose,
                       'predTo5023TriangleRmseMm': student_scan,
                       'refRatioApePercent': ape(student_ratio, refs),
                       'baryRefApePercent': ape(student_ratio, target_ratio)}
    paired = {key: paired_bootstrap(student_metrics[key], raw_metrics[key], 261230) for key in raw_metrics}

    final_model, final_parameters = train_student(crop_inputs, teacher_delta, 261239)
    state = {name: tensor.detach().cpu().numpy() for name, tensor in final_model.state_dict().items()}
    with FINAL_WEIGHTS.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, **state)
    FINAL_WEIGHTS.with_suffix('.partial').replace(FINAL_WEIGHTS)
    rows = [{'subject': int(teacher_ids[i]), 'fold': int(fold[i]),
             'raw': {key: float(value[i]) for key, value in raw_metrics.items()},
             'studentGuarded': {key: float(value[i]) for key, value in student_metrics.items()}}
            for i in range(len(teacher_ids))]
    result = {'status': 'COMPLETE', 'experiment': 'agent2_wave2_dinov2_student_distill_cgf_oof',
              'dataset': 'RDF-232 subject-disjoint five-fold OOF; student fit only to cross-fitted DINO teacher residuals of outer-train subjects',
              'studentArchitecture': '5x RGB 64x64 square face crops -> depthwise-separable channels 15/24/32/32 -> global pool -> 32-unit head -> 468x3 residual',
              'parameterCount': final_parameters, 'parameterLimit': 100000,
              'inputCrop': [64, 64], 'epochsPerOuterFold': EPOCHS,
              'trainingLabels': 'DINOv2 teacher OOF residual corrections; no RDF-232 outer-heldout scan targets used by student training',
              'teacherFidelityMaeMmMean': float(np.mean([row['teacherFidelityMaeMm'] for row in fold_records])),
              'pairedStudentMinusRaw': paired, 'foldsDetail': fold_records,
              'retainedTriangleFlips': sum(row['heldoutTopologyGuard']['retainedTriangleFlips'] for row in fold_records),
              'fullTrainingWeights': str(FINAL_WEIGHTS.relative_to(ROOT)),
              'gpu': gpu, 'elapsedSeconds': time.monotonic() - started, 'rows': rows,
              'claimBoundary': 'Accuracy and parameter gates only; browser TypeScript/WebGPU port and latency must be measured separately before any production promotion.'}
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with PRED.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, subject=teacher_ids, fold=fold, raw=baseline,
                            dino_teacher_delta=teacher_delta, student_guarded=student_candidate,
                            student_delta=student_candidate - baseline)
    PRED.with_suffix('.partial').replace(PRED)
    print(json.dumps({'status': result['status'], 'parameterCount': final_parameters,
                      'pairedStudentMinusRaw': paired, 'retainedTriangleFlips': result['retainedTriangleFlips'],
                      'elapsedSeconds': result['elapsedSeconds']}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
