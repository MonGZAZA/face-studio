"""Nested RDF-232 OOF test of SH9 photometric cues and screened mesh smoothing."""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/content/workspace')
sys.path.insert(0, str(ROOT / 'research'))
ART = ROOT / 'artifacts/agent2_colab_explorer'
FEATURES = ART / 'agent2_wave3_shading_vertex_features.npz'
DRIVE_FEATURES = Path('/content/drive/MyDrive/face-studio-colab/data/agent2_wave3_shading_vertex_features.npz')
OUT = ART / 'agent2_wave3_shading_residual_cgf_oof_result.json'
PRED = ART / 'agent2_wave3_shading_residual_cgf_oof_predictions.npz'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
RIDGES = (0.01, 0.1, 1.0, 10.0, 100.0)
GAMMAS = (0.25, 0.5, 1.0)
SMOOTHING = (0.0, 0.015, 0.05)
ANCHORS = np.asarray((129, 358, 133, 362), dtype=np.int64)


def ratio(points):
    numerator = np.linalg.norm(points[..., 0, :] - points[..., 1, :], axis=-1)
    denominator = np.linalg.norm(points[..., 2, :] - points[..., 3, :], axis=-1)
    return numerator / np.maximum(denominator, 1e-12)


def ape(prediction, reference):
    return 100.0 * np.abs(prediction / np.maximum(reference, 1e-12) - 1.0)


def bootstrap(candidate, raw, seed):
    delta = np.asarray(candidate, dtype=np.float64) - np.asarray(raw, dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = delta[rng.integers(len(delta), size=(10_000, len(delta)))].mean(axis=1)
    ci = np.quantile(samples, (0.025, 0.975))
    return {'pairedDeltaCandidateMinusRaw': float(delta.mean()),
            'ci95': [float(ci[0]), float(ci[1])], 'subjects': len(delta), 'bootstrapResamples': 10_000}


def scan_rms(meshes, scans, scan_faces):
    from cgf_net import closest_point_on_scan_gpu
    values = np.zeros(len(meshes), dtype=np.float64)
    with torch.no_grad():
        for i, (mesh, scan) in enumerate(zip(meshes, scans)):
            p = torch.as_tensor(mesh, dtype=torch.float32, device=DEVICE)
            s = torch.as_tensor(scan, dtype=torch.float32, device=DEVICE)
            _, _, distance = closest_point_on_scan_gpu(p, s, scan_faces, chunk=768)
            values[i] = float(torch.sqrt(torch.mean(distance * distance)).item() * 10.0)
            if (i + 1) % 16 == 0 or i + 1 == len(meshes):
                print(f'SH9 exact scan scoring {i + 1}/{len(meshes)}', flush=True)
    return values


def screened_operator(faces, beta):
    adjacency = np.zeros((468, 468), dtype=np.float64)
    for a, b, c in faces:
        adjacency[a, b] = adjacency[b, a] = 1.0
        adjacency[b, c] = adjacency[c, b] = 1.0
        adjacency[c, a] = adjacency[a, c] = 1.0
    laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
    matrix = np.eye(468) + beta * laplacian
    return torch.as_tensor(np.linalg.inv(matrix), dtype=torch.float32, device=DEVICE)


def fit_residual(x_train, residual_train, labels, regions, ridge):
    x = torch.as_tensor(x_train, dtype=torch.float32, device=DEVICE)
    y = torch.as_tensor(residual_train, dtype=torch.float32, device=DEVICE)
    mean = x.mean(dim=(0, 1))
    scale = x.std(dim=(0, 1), unbiased=False).clamp_min(1e-5)
    xn = (x - mean) / scale
    models = []
    eye = torch.eye(x.shape[-1], dtype=torch.float32, device=DEVICE)
    label_t = torch.as_tensor(labels, dtype=torch.long, device=DEVICE)
    for region in regions:
        mask = label_t == int(region)
        xr = xn[:, mask].reshape(-1, x.shape[-1])
        yr = y[:, mask].reshape(-1, 3)
        gram = xr.T @ xr + float(ridge) * eye
        coef = torch.linalg.solve(gram, xr.T @ yr)
        models.append((int(region), coef))
    return mean, scale, models


def predict_residual(model, x_test, labels):
    mean, scale, region_models = model
    x = torch.as_tensor(x_test, dtype=torch.float32, device=DEVICE)
    xn = (x - mean) / scale
    output = torch.zeros((len(x), 468, 3), dtype=torch.float32, device=DEVICE)
    label_t = torch.as_tensor(labels, dtype=torch.long, device=DEVICE)
    for region, coef in region_models:
        mask = label_t == region
        output[:, mask] = xn[:, mask] @ coef
    return output


def guarded(raw, delta, faces, smoother):
    from agent2_wave1_tta_surface_l4 import guard_proposal
    smoothed = torch.einsum('ij,njk->nik', smoother, delta).cpu().numpy()
    lengths = np.linalg.norm(smoothed, axis=-1, keepdims=True)
    smoothed *= np.minimum(1.0, 0.15 / np.maximum(lengths, 1e-12))
    candidate, guard = guard_proposal(raw + smoothed, raw, faces)
    return candidate, guard


def main():
    started = time.monotonic()
    if DEVICE.type != 'cuda' or 'L4' not in torch.cuda.get_device_name(DEVICE):
        raise RuntimeError('Wave 3 SH9 OOF evaluation must run on Colab NVIDIA L4')
    gpu = {'name': torch.cuda.get_device_name(DEVICE),
           'vramGiB': torch.cuda.get_device_properties(DEVICE).total_memory / 1024**3}
    if not FEATURES.is_file() and DRIVE_FEATURES.is_file():
        FEATURES.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(DRIVE_FEATURES, FEATURES)
    if not FEATURES.is_file():
        raise FileNotFoundError(f'Staged Wave 3 feature cache missing: {FEATURES}')
    geom = np.load(ROOT / 'research-data/cgf-geometric-cache.npz', allow_pickle=False)
    scans_cache = np.load(ROOT / 'artifacts/v9_campaign/rdf_5023_scan_cache.npz', allow_pickle=False)
    with np.load(FEATURES, allow_pickle=False) as z:
        ids, features = z['tr_subject'].astype(int), z['tr_features'].astype(np.float32)
    with np.load(ART / 'agent2_wave1_rdf232_tta_cgf_oof_predictions.npz', allow_pickle=False) as z:
        baseline_ids, fold, raw = z['subject'].astype(int), z['fold'].astype(int), z['raw'].astype(np.float32)
    if not np.array_equal(ids, geom['tr_b_subject'].astype(int)) or not np.array_equal(ids, baseline_ids):
        raise ValueError('Wave 3 features, geometric targets and OOF baseline are misaligned')
    target = geom['tr_b_target'].astype(np.float32)
    refs = geom['tr_b_ref_ratio'].astype(np.float64)
    target_ratio = ratio(target[:, ANCHORS]).astype(np.float64)
    labels = geom['region_labels'].astype(int)
    regions = np.unique(labels)
    names = [str(x) for x in geom['region_names']]
    faces = np.load(ART / 'agent2_wave1_flip_tta_rdf232_fuseshape.npz', allow_pickle=False)['triangles'].astype(np.int64)
    scans_ids = scans_cache['tr_sids'].astype(int)
    scans_pos = {int(sid): i for i, sid in enumerate(scans_ids)}
    scans = np.stack([scans_cache['tr_verts'][scans_pos[int(sid)]] for sid in ids]).astype(np.float32)
    scan_faces = torch.as_tensor(scans_cache['faces'].astype(np.int64), device=DEVICE)
    smoothers = {beta: screened_operator(faces, beta) for beta in SMOOTHING}
    residual_target = target - raw

    candidate = np.full_like(raw, np.nan)
    chosen = []
    folds = []
    progress = ART / 'agent2_wave3_shading_residual_cgf_oof_progress.json'
    for outer in range(5):
        outer_train = np.flatnonzero(fold != outer)
        heldout = np.flatnonzero(fold == outer)
        rng = np.random.default_rng(261320 + outer)
        shuffled = rng.permutation(outer_train)
        inner_parts = np.array_split(shuffled, 4)
        best = (float('inf'), None)
        for ridge in RIDGES:
            fitted = []
            for inner in range(4):
                inner_val = inner_parts[inner]
                inner_train = np.concatenate([inner_parts[j] for j in range(4) if j != inner])
                model = fit_residual(features[inner_train], residual_target[inner_train], labels, regions, ridge)
                delta = predict_residual(model, features[inner_val], labels)
                for beta, smoother in smoothers.items():
                    for gamma in GAMMAS:
                        proposal_delta = delta * gamma
                        pred, guard = guarded(raw[inner_val], proposal_delta, faces, smoother)
                        whole = np.sqrt(np.mean(np.sum(((pred - target[inner_val]) * 10.0) ** 2, axis=-1), axis=1))
                        fitted.append((ridge, beta, gamma, float(np.mean(whole)), guard['retainedTriangleFlips']))
            for beta in SMOOTHING:
                for gamma in GAMMAS:
                    scores = [row[3] for row in fitted if row[1] == beta and row[2] == gamma]
                    if scores and float(np.mean(scores)) < best[0]:
                        best = (float(np.mean(scores)), (ridge, beta, gamma))
        ridge, beta, gamma = best[1]
        model = fit_residual(features[outer_train], residual_target[outer_train], labels, regions, ridge)
        delta = predict_residual(model, features[heldout], labels) * gamma
        candidate[heldout], guard = guarded(raw[heldout], delta, faces, smoothers[beta])
        chosen.append({'fold': outer, 'ridge': ridge, 'gamma': gamma, 'screenedPoissonBeta': beta,
                       'innerMeanWholeRmseMm': best[0], 'trainSubjects': len(outer_train),
                       'heldoutSubjects': len(heldout), 'guard': guard})
        folds.append(heldout)
        progress.write_text(json.dumps({'status': 'IN_PROGRESS', 'completedOuterFolds': outer + 1,
                                        'selection': chosen}, indent=2) + '\n', encoding='utf-8')
        print(f'SH9 outer {outer + 1}/5 selected ridge={ridge}, gamma={gamma}, beta={beta}; '
              f'inner whole RMSE={best[0]:.4f} mm; guard={guard}', flush=True)
    if not np.isfinite(candidate).all():
        raise RuntimeError('SH9 OOF candidate contains incomplete predictions')
    raw_whole = np.sqrt(np.mean(np.sum(((raw - target) * 10.0) ** 2, axis=-1), axis=1))
    cand_whole = np.sqrt(np.mean(np.sum(((candidate - target) * 10.0) ** 2, axis=-1), axis=1))
    raw_nose = np.sqrt(np.mean(np.sum(((raw - target) * 10.0)[:, labels == 3] ** 2, axis=-1), axis=1))
    cand_nose = np.sqrt(np.mean(np.sum(((candidate - target) * 10.0)[:, labels == 3] ** 2, axis=-1), axis=1))
    raw_scan = scan_rms(raw, scans, scan_faces)
    cand_scan = scan_rms(candidate, scans, scan_faces)
    raw_ratio = ratio(raw[:, ANCHORS]).astype(np.float64)
    cand_ratio = ratio(candidate[:, ANCHORS]).astype(np.float64)
    raw_metrics = {'wholeRmseMm': raw_whole, 'noseRmseMm': raw_nose, 'predTo5023TriangleRmseMm': raw_scan,
                   'refRatioApePercent': ape(raw_ratio, refs), 'baryRefApePercent': ape(raw_ratio, target_ratio)}
    cand_metrics = {'wholeRmseMm': cand_whole, 'noseRmseMm': cand_nose, 'predTo5023TriangleRmseMm': cand_scan,
                    'refRatioApePercent': ape(cand_ratio, refs), 'baryRefApePercent': ape(cand_ratio, target_ratio)}
    paired = {key: bootstrap(cand_metrics[key], raw_metrics[key], 261320) for key in raw_metrics}
    rows = [{'subject': int(ids[i]), 'fold': int(fold[i]), 'refRatio': float(refs[i]),
             'baryRef': float(target_ratio[i]), 'rawTgtRatio': float(raw_ratio[i]),
             'shadingTgtRatio': float(cand_ratio[i]),
             'raw': {k: float(v[i]) for k, v in raw_metrics.items()},
             'shadingGuarded': {k: float(v[i]) for k, v in cand_metrics.items()}}
            for i in range(len(ids))]
    result = {'status': 'COMPLETE', 'experiment': 'agent2_wave3_shading_residual_cgf_oof',
              'dataset': 'RDF-232 five-fold subject-group OOF; SH9/photo cue features and screened mesh Laplacian ridge selected in four inner subject folds',
              'subjects': len(ids), 'featureCount': int(features.shape[-1]), 'featureNames': [
                  'photoNormalDeltaX','photoNormalDeltaY','photoNormalDeltaZ','photoConsistency',
                  'albedo','rgbMeanR','rgbMeanG','rgbMeanB','validViewFraction','meanLightingSH9_0_to_8'],
              'foldSelection': chosen, 'pairedShadingMinusRaw': paired,
              'retainedTriangleFlips': sum(x['guard']['retainedTriangleFlips'] for x in chosen),
              'trainingUsesRdf11Targets': False, 'gpu': gpu,
              'elapsedSeconds': time.monotonic() - started, 'rows': rows,
              'claimBoundary': 'SH9 cue-driven ridge plus screened graph-Laplacian residual challenger; not a full dense Poisson normal integration.'}
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with PRED.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, subject=ids, fold=fold, raw=raw, candidate=candidate,
                            ref_ratio=refs, bary_ref=target_ratio)
    PRED.with_suffix('.partial').replace(PRED)
    print(json.dumps({'status': result['status'], 'pairedShadingMinusRaw': paired,
                      'retainedTriangleFlips': result['retainedTriangleFlips'],
                      'selected': chosen, 'elapsedSeconds': result['elapsedSeconds']}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
