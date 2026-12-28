"""W98: falsify subject-matched SH9 photo-residual signal with deranged controls."""
from __future__ import annotations

import json
import hashlib
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/content/workspace')
sys.path.insert(0, str(ROOT / 'research'))
ART = ROOT / 'artifacts/agent2_colab_explorer'
FEATURES = ART / 'agent2_wave3_shading_vertex_features.npz'
DRIVE_FEATURES = Path('/content/drive/MyDrive/face-studio-colab/data/agent2_wave3_shading_vertex_features.npz')
BASELINE = ART / 'agent2_wave1_rdf232_tta_cgf_oof_predictions.npz'
DRIVE_W3_PREDICTIONS = Path('/content/drive/MyDrive/face-studio-colab/data/agent2_wave3_shading_residual_cgf_oof_predictions.npz')
FACES_FILE = ART / 'agent2_wave1_flip_tta_rdf232_fuseshape.npz'
DRIVE_FUSE_PAYLOAD = Path('/content/drive/MyDrive/face-studio-colab/data/agent2_wave1_rdf232_fuseshape_payload.zip')
EXPECTED_FUSE_PAYLOAD_SHA256 = '631108cf4d9ea9321d4a948e51cbcb64a1fd8cd638a9e916cc226638ea214c3f'
GEOMETRY = ROOT / 'research-data/cgf-geometric-cache.npz'
SCANS = ROOT / 'artifacts/v9_campaign/rdf_5023_scan_cache.npz'
RESULT = ART / 'agent2_w98_photometric_feature_derangement_null_result.json'
PROGRESS = ART / 'agent2_w98_photometric_feature_derangement_null_progress.json'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NULL_REPS = 5
SEED = 20261298
ANCHORS = np.asarray((129, 358, 133, 362), dtype=np.int64)
FROZEN_FOLD_CONFIG = {
    0: {'ridge': .1, 'gamma': 1., 'beta': .05},
    1: {'ridge': .1, 'gamma': 1., 'beta': .05},
    2: {'ridge': .01, 'gamma': 1., 'beta': .05},
    3: {'ridge': .01, 'gamma': 1., 'beta': .05},
    4: {'ridge': .1, 'gamma': 1., 'beta': .05},
}


def save_progress(**values):
    PROGRESS.write_text(json.dumps({'experiment': 'agent2_w98_photometric_feature_derangement_null', **values}, indent=2) + '\n')


def derangement(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.arange(n)
    for _ in range(10000):
        p = rng.permutation(n)
        if not np.any(p == base):
            return p
    raise RuntimeError(f'Could not generate fixed-point-free permutation for n={n}, seed={seed}')


def metric_arrays(meshes, target, labels, ref_ratio, target_ratio):
    whole = np.sqrt(np.mean(np.sum(((meshes - target) * 10.0) ** 2, axis=-1), axis=1))
    nose = np.sqrt(np.mean(np.sum(((meshes - target) * 10.0)[:, labels == 3] ** 2, axis=-1), axis=1))
    t_ratio = ratio(meshes[:, ANCHORS])
    return {
        'wholeRmseMm': whole,
        'noseRmseMm': nose,
        'refRatioApePercent': ape(t_ratio, ref_ratio),
        'baryRefApePercent': ape(t_ratio, target_ratio),
        'tgtRatio': t_ratio,
    }


def count_flips(candidate, reference, faces):
    ref = np.cross(reference[faces[:, 1]] - reference[faces[:, 0]], reference[faces[:, 2]] - reference[faces[:, 0]])
    got = np.cross(candidate[faces[:, 1]] - candidate[faces[:, 0]], candidate[faces[:, 2]] - candidate[faces[:, 0]])
    return int(np.count_nonzero(np.einsum('ij,ij->i', ref, got) <= 0))


def guard_proposal(proposal, baseline, faces):
    safe = proposal.astype(np.float32, copy=True)
    raw = sum(count_flips(safe[i], baseline[i], faces) for i in range(len(safe)))
    alphas = np.ones(len(safe), dtype=np.float32)
    guarded = 0
    for i in range(len(safe)):
        if not count_flips(safe[i], baseline[i], faces):
            continue
        guarded += 1
        delta = safe[i] - baseline[i]
        lo, hi = 0.0, 1.0
        for _ in range(32):
            mid = (lo + hi) * .5
            if count_flips(baseline[i] + mid * delta, baseline[i], faces) == 0:
                lo = mid
            else:
                hi = mid
        safe[i] = baseline[i] + lo * delta
        alphas[i] = lo
    retained = sum(count_flips(safe[i], baseline[i], faces) for i in range(len(safe)))
    if retained:
        raise RuntimeError(f'W98 topology guard left {retained} flips')
    return safe, {'rawProposalFlips': raw, 'guardedSubjects': guarded,
                  'meanRetainedAlpha': float(alphas.mean()), 'retainedTriangleFlips': retained}


def smooth_and_guard(raw, delta, faces, smoother):
    smoothed = torch.einsum('ij,njk->nik', smoother, delta).cpu().numpy()
    lengths = np.linalg.norm(smoothed, axis=-1, keepdims=True)
    smoothed *= np.minimum(1.0, .15 / np.maximum(lengths, 1e-12))
    return guard_proposal(raw + smoothed, raw, faces)


def load_faces():
    if FACES_FILE.is_file():
        with np.load(FACES_FILE, allow_pickle=False) as z:
            faces = z['triangles'].astype(np.int64)
        source = str(FACES_FILE)
        source_hash = hashlib.sha256(FACES_FILE.read_bytes()).hexdigest()
    else:
        if not DRIVE_FUSE_PAYLOAD.is_file():
            raise FileNotFoundError(f'Neither frozen face array nor authorized Drive payload exists: {FACES_FILE}, {DRIVE_FUSE_PAYLOAD}')
        source_hash = hashlib.sha256(DRIVE_FUSE_PAYLOAD.read_bytes()).hexdigest()
        if source_hash != EXPECTED_FUSE_PAYLOAD_SHA256:
            raise RuntimeError(f'W1 fuseshape payload hash changed: {source_hash}')
        with zipfile.ZipFile(DRIVE_FUSE_PAYLOAD) as zf:
            canonical = zf.read('src/data/canonicalFace.ts').decode('utf-8')
        match = re.search(r'CANONICAL_TRIANGLES\s*=\s*new Uint16Array\(\[([^\]]+)\]\)', canonical)
        if not match:
            raise RuntimeError('Pinned W1 payload has no parseable canonical triangle array')
        faces = np.fromstring(match.group(1), sep=',', dtype=np.int64).reshape(-1, 3)
        source = str(DRIVE_FUSE_PAYLOAD) + '!src/data/canonicalFace.ts'
    if faces.shape != (898, 3) or faces.min() < 0 or faces.max() >= 468:
        raise ValueError(f'W98 expected the exact 468-vertex/898-triangle topology, got {faces.shape}')
    return faces, {'path': source, 'sha256': source_hash, 'shape': list(faces.shape)}


def ratio(points):
    a = np.linalg.norm(points[..., 0, :] - points[..., 1, :], axis=-1)
    b = np.linalg.norm(points[..., 2, :] - points[..., 3, :], axis=-1)
    return a / np.maximum(b, 1e-12)


def ape(x, y):
    return 100.0 * np.abs(x / np.maximum(y, 1e-12) - 1.0)


def bootstrap(candidate, control, seed):
    d = np.asarray(candidate, dtype=np.float64) - np.asarray(control, dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(axis=1)
    ci = np.quantile(samples, (.025, .975))
    return {'pairedDeltaCandidateMinusControl': float(d.mean()),
            'ci95': [float(ci[0]), float(ci[1])], 'subjects': len(d), 'bootstrapResamples': 10000}


def main():
    started = time.monotonic()
    if DEVICE.type != 'cuda' or 'L4' not in torch.cuda.get_device_name(DEVICE):
        raise RuntimeError('W98 requires Colab Pro NVIDIA L4')
    ART.mkdir(parents=True, exist_ok=True)
    save_progress(status='IN_PROGRESS', stage='preflight', foldsProcessed=0, nullReplicatesPerFold=NULL_REPS)
    if not FEATURES.is_file() and DRIVE_FEATURES.is_file():
        shutil.copy2(DRIVE_FEATURES, FEATURES)
    for p in (FEATURES, GEOMETRY, SCANS):
        if not p.is_file():
            raise FileNotFoundError(f'W98 required frozen input absent: {p}')
    baseline_source = BASELINE if BASELINE.is_file() else DRIVE_W3_PREDICTIONS
    if not baseline_source.is_file():
        raise FileNotFoundError(f'Neither standalone RDF-232 OOF baseline nor W3 prediction cache exists: {BASELINE}, {DRIVE_W3_PREDICTIONS}')
    baseline_hash = hashlib.sha256(baseline_source.read_bytes()).hexdigest()

    from agent2_wave3_shading_residual_oof_l4 import (
        fit_residual, predict_residual, screened_operator, scan_rms,
    )

    geom = np.load(GEOMETRY, allow_pickle=False)
    scan_cache = np.load(SCANS, allow_pickle=False)
    with np.load(FEATURES, allow_pickle=False) as z:
        ids = z['tr_subject'].astype(int)
        features = z['tr_features'].astype(np.float32)
    with np.load(baseline_source, allow_pickle=False) as z:
        baseline_ids, folds, raw = z['subject'].astype(int), z['fold'].astype(int), z['raw'].astype(np.float32)
    if not (np.array_equal(ids, baseline_ids) and np.array_equal(ids, geom['tr_b_subject'].astype(int))):
        raise ValueError('W98 feature, OOF baseline, and geometry subject arrays differ')
    if features.shape != (232, 468, 18) or raw.shape != (232, 468, 3) or set(np.unique(folds)) != set(range(5)):
        raise ValueError(f'W98 unexpected shapes/folds: features={features.shape}, raw={raw.shape}, folds={np.unique(folds)}')
    target = geom['tr_b_target'].astype(np.float32)
    refs = geom['tr_b_ref_ratio'].astype(np.float64)
    labels = geom['region_labels'].astype(int)
    regions = np.unique(labels)
    target_ratio = ratio(target[:, ANCHORS]).astype(np.float64)
    faces, topology_source = load_faces()
    scan_ids = scan_cache['tr_sids'].astype(int)
    scan_pos = {int(s): i for i, s in enumerate(scan_ids)}
    if set(scan_pos) != set(ids.tolist()):
        raise ValueError('Registered scan IDs do not exactly cover RDF-232')
    scans = np.stack([scan_cache['tr_verts'][scan_pos[int(s)]] for s in ids]).astype(np.float32)
    scan_faces = torch.as_tensor(scan_cache['faces'].astype(np.int64), device=DEVICE)
    smoother_cache = {}
    residual = target - raw
    matched = np.full_like(raw, np.nan)
    null_predictions = [np.full_like(raw, np.nan) for _ in range(NULL_REPS)]
    fold_audit, null_seed_audit = [], []
    flip_counts = {'matchedRawProposal': 0, 'matchedRetained': 0,
                   'nullRawProposal': 0, 'nullRetained': 0}

    for outer in range(5):
        tr = np.flatnonzero(folds != outer)
        te = np.flatnonzero(folds == outer)
        cfg = FROZEN_FOLD_CONFIG[outer]
        if cfg['beta'] not in smoother_cache:
            smoother_cache[cfg['beta']] = screened_operator(faces, cfg['beta'])
        smoother = smoother_cache[cfg['beta']]
        model = fit_residual(features[tr], residual[tr], labels, regions, cfg['ridge'])
        delta = predict_residual(model, features[te], labels) * cfg['gamma']
        matched[te], mg = smooth_and_guard(raw[te], delta, faces, smoother)
        flip_counts['matchedRawProposal'] += int(mg['rawProposalFlips'])
        flip_counts['matchedRetained'] += int(mg['retainedTriangleFlips'])

        seeds_this_fold = []
        for rep in range(NULL_REPS):
            train_seed = SEED + outer * 100 + rep * 2
            test_seed = train_seed + 1
            tr_perm = derangement(len(tr), train_seed)
            te_perm = derangement(len(te), test_seed)
            null_model = fit_residual(features[tr[tr_perm]], residual[tr], labels, regions, cfg['ridge'])
            null_delta = predict_residual(null_model, features[te[te_perm]], labels) * cfg['gamma']
            null_predictions[rep][te], ng = smooth_and_guard(raw[te], null_delta, faces, smoother)
            flip_counts['nullRawProposal'] += int(ng['rawProposalFlips'])
            flip_counts['nullRetained'] += int(ng['retainedTriangleFlips'])
            seeds_this_fold.append({'trainSeed': train_seed, 'testSeed': test_seed,
                                    'trainFixedPoints': int(np.sum(tr_perm == np.arange(len(tr)))),
                                    'testFixedPoints': int(np.sum(te_perm == np.arange(len(te))))})
        null_seed_audit.append({'fold': outer, 'replicates': seeds_this_fold})
        fold_audit.append({'fold': outer, 'trainSubjects': len(tr), 'heldoutSubjects': len(te), **cfg,
                           'matchedGuard': mg})
        save_progress(status='IN_PROGRESS', stage='fit_and_guard', foldsProcessed=outer + 1,
                      foldsExpected=5, nullReplicatesPerFold=NULL_REPS,
                      matchedRetainedFlips=flip_counts['matchedRetained'],
                      nullRetainedFlips=flip_counts['nullRetained'])
        print(f'W98 outer fold {outer+1}/5 complete; deranged nulls={NULL_REPS}; retained flips matched/null={flip_counts["matchedRetained"]}/{flip_counts["nullRetained"]}', flush=True)

    if not np.isfinite(matched).all() or any(not np.isfinite(x).all() for x in null_predictions):
        raise RuntimeError('W98 has incomplete or non-finite OOF predictions')

    raw_values = metric_arrays(raw, target, labels, refs, target_ratio)
    matched_values = metric_arrays(matched, target, labels, refs, target_ratio)
    raw_scan = scan_rms(raw, scans, scan_faces)
    matched_scan = scan_rms(matched, scans, scan_faces)
    null_metric_runs = []
    for rep, prediction in enumerate(null_predictions):
        vals = metric_arrays(prediction, target, labels, refs, target_ratio)
        vals['predTo5023TriangleRmseMm'] = scan_rms(prediction, scans, scan_faces)
        null_metric_runs.append(vals)
        save_progress(status='IN_PROGRESS', stage='surface_scoring', foldsProcessed=5,
                      nullReplicatesScored=rep + 1, nullReplicatesExpected=NULL_REPS,
                      matchedRetainedFlips=flip_counts['matchedRetained'],
                      nullRetainedFlips=flip_counts['nullRetained'])
    matched_values['predTo5023TriangleRmseMm'] = matched_scan
    keys = ('wholeRmseMm', 'noseRmseMm', 'predTo5023TriangleRmseMm', 'refRatioApePercent', 'baryRefApePercent')
    null_means = {k: np.mean(np.stack([x[k] for x in null_metric_runs]), axis=0) for k in keys}
    comparisons = {}
    for k_i, key in enumerate(keys):
        comparisons[key] = {
            'matchedMinusRaw': bootstrap(matched_values[key], raw_scan if key == 'predTo5023TriangleRmseMm' else raw_values[key], SEED + k_i),
            'matchedMinusMeanSubjectDerangedNull': bootstrap(matched_values[key], null_means[key], SEED + 10 + k_i),
            'meanSubjectDerangedNullMinusRaw': bootstrap(null_means[key], raw_scan if key == 'predTo5023TriangleRmseMm' else raw_values[key], SEED + 20 + k_i),
            'nullReplicateMean': float(np.mean(null_means[key])),
            'nullReplicateStdAcrossPerSubjectMeans': float(np.std([np.mean(x[key]) for x in null_metric_runs], ddof=1)),
        }
    scan_matched_raw_upper = comparisons['predTo5023TriangleRmseMm']['matchedMinusRaw']['ci95'][1]
    scan_matched_null_upper = comparisons['predTo5023TriangleRmseMm']['matchedMinusMeanSubjectDerangedNull']['ci95'][1]
    all_ratio_nonregress = all(comparisons[k]['matchedMinusRaw']['ci95'][0] <= 0 for k in ('refRatioApePercent', 'baryRefApePercent'))
    whole_nose_guardrail = all(comparisons[k]['matchedMinusRaw']['ci95'][1] <= .05 for k in ('wholeRmseMm', 'noseRmseMm'))
    signal_gate = (scan_matched_raw_upper < 0 and scan_matched_null_upper < 0 and
                   flip_counts['matchedRetained'] == 0 and flip_counts['nullRetained'] == 0 and
                   all_ratio_nonregress and whole_nose_guardrail)
    per_subject = []
    for i, sid in enumerate(ids):
        per_subject.append({'subject': int(sid), 'fold': int(folds[i]),
                            'rawScanRmsMm': float(raw_scan[i]),
                            'matchedScanRmsMm': float(matched_scan[i]),
                            'matchedMinusRawScanRmsMm': float(matched_scan[i] - raw_scan[i]),
                            'derangedNullScanRmsMmByReplicate': [float(x['predTo5023TriangleRmseMm'][i]) for x in null_metric_runs],
                            'meanDerangedNullScanRmsMm': float(null_means['predTo5023TriangleRmseMm'][i]),
                            'matchedMinusMeanNullScanRmsMm': float(matched_scan[i] - null_means['predTo5023TriangleRmseMm'][i]),
                            'matchedTgtRatio': float(matched_values['tgtRatio'][i]),
                            'rawTgtRatio': float(raw_values['tgtRatio'][i])})
    gpu = {'name': torch.cuda.get_device_name(DEVICE), 'vramGiB': torch.cuda.get_device_properties(DEVICE).total_memory / 1024**3}
    result = {'status': 'COMPLETE', 'experiment': 'agent2_w98_photometric_feature_derangement_null',
              'dataset': 'RDF-232 subject-disjoint five-fold OOF only; RDF-11 and external cohorts not read',
              'baselinePredictionSource': str(baseline_source), 'baselinePredictionSha256': baseline_hash,
              'topologySource': topology_source,
              'subjects': len(ids), 'folds': 5, 'nullReplicates': NULL_REPS, 'featuresPerVertex': int(features.shape[-1]),
              'frozenFoldConfigFromW3': FROZEN_FOLD_CONFIG, 'seed': SEED, 'gpu': gpu,
              'comparison': comparisons, 'flipCounts': flip_counts,
              'signalGatePassed': bool(signal_gate), 'ratioNonregressionGatePassed': bool(all_ratio_nonregress),
              'wholeNoseGuardrailPassed': bool(whole_nose_guardrail),
              'runtimeSec': round(time.monotonic() - started, 3), 'foldAudit': fold_audit,
              'nullPermutationAudit': null_seed_audit, 'perSubject': per_subject,
              'claimBoundary': 'Falsification of subject-matched SH9 cue/residual association on RDF-232 OOF. No locked RDF-11 rerun, external transfer, full photometric stereo claim, or production promotion.'}
    RESULT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    save_progress(status='COMPLETE', foldsProcessed=5, nullReplicatesScored=NULL_REPS,
                  matchedRetainedFlips=flip_counts['matchedRetained'], nullRetainedFlips=flip_counts['nullRetained'],
                  signalGatePassed=bool(signal_gate), result=str(RESULT))
    print(json.dumps({k: v for k, v in result.items() if k != 'perSubject' and k != 'nullPermutationAudit'}, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
