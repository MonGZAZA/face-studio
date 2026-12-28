"""Compare a subject-seeded random 5-of-30 selector with Wave5 policies."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer'
sys.path.insert(0, str(ROOT / 'research'))
sys.path.insert(0, str(ROOT / 'scripts/agent2_colab'))
import agent2_wave17_bilateral_iris_l4 as wave17
import agent2_wave24_temporal_sweep_eye_fallback_l4 as wave24

POLICIES = ('uniform', 'cond', 'random5')
METRICS = ('whole', 'nose', 'exactScanMm', 'refRatioApe', 'baryRefApe')
COHORTS = ('rdf232', 'rdf11')


def make_random_rows(infos, replicate=0):
    specs, manifest = [], {}
    detector = mp.tasks.vision.FaceLandmarker.create_from_options(mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT / 'public/models/face_landmarker.task')),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=1,
        output_face_blendshapes=True, output_facial_transformation_matrixes=False))
    try:
        for ci, short in enumerate(COHORTS):
            data_dir = ROOT / ('agent2_wave5_rdf232_data' if short == 'rdf232' else 'agent2_wave5_data')
            source_rows = json.loads((data_dir / 'manifest.json').read_text())['rows']
            source_by_sid = {int(x['subject']): x for x in source_rows}
            paths = json.loads((data_dir / 'trajectory_paths.json').read_text())
            for identity in infos[short]['identity']:
                sid = int(str(identity).rsplit('_', 1)[1])
                rng = np.random.default_rng(27270000 + int(replicate) * 1000000 + ci * 10000 + sid)
                # Shuffle all 30 frames and accept the first five detector-valid frames.
                # A random raw draw can contain no-face frames, which cannot enter fusion.
                attempted, rejected, accepted = [], [], []
                source = source_by_sid[sid]
                by_view = {int(x['view']): x for x in source['photos']}
                views, sizes, source_ids = [], [], []
                for t0 in rng.permutation(30):
                    t = int(t0)
                    attempted.append(t)
                    view_id = int(paths[str(sid)][t])
                    image_path = data_dir / 'captures' / str(sid) / f'{view_id}.png'
                    image = cv2.imread(str(image_path))
                    if image is None:
                        raise RuntimeError(f'missing trajectory image {short}/{sid}/{view_id}')
                    canvas = wave24.make_frame(image, t)
                    detection = detector.detect(mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)))
                    if not detection.face_landmarks or len(detection.face_landmarks[0]) < 478:
                        rejected.append(t)
                        continue
                    h, w = canvas.shape[:2]
                    lm = np.asarray([[p.x * w, p.y * h, p.z * w]
                                     for p in detection.face_landmarks[0]], np.float32)
                    views.append(lm[:478])
                    sizes.append([w, h])
                    source_ids.append(view_id)
                    accepted.append(t)
                    manifest[f'{short}/{sid}/t{t}'] = {'viewId': view_id, 'image': str(image_path)}
                    if len(accepted) == 5:
                        break
                policy = 'random5' if int(replicate) == 0 else f'random5_r{int(replicate)}'
                specs.append({'cohort': short, 'subject': str(identity), 'policy': policy,
                              'selectedFrameTimes': accepted, 'randomAttemptFrameTimes': attempted,
                              'rejectedNoFaceFrameTimes': rejected, 'sizes': sizes,
                              'views': np.asarray(views, dtype='<f4')})
                if len(source_ids) != 5:
                    raise RuntimeError(f'only {len(source_ids)} detector-valid random frames: {short}/{sid}')
            print(f'random 5-of-30 landmarks complete: {short}, {len(infos[short]["identity"])} subjects', flush=True)
    finally:
        detector.close()
    prefix = 'agent2_wave27_random5' if int(replicate) == 0 else f'agent2_wave28_random5_r{int(replicate)}'
    payload = OUT / f'{prefix}_inputs.f32'
    meta = OUT / f'{prefix}_inputs.json'
    chunks, rows, cursor = [], [], 0
    for item in specs:
        views = item.pop('views')
        block = views.tobytes()
        rows.append({**item, 'offsetBytes': cursor, 'nViews': len(views), 'landmarkCount': int(views.shape[1])})
        chunks.append(block)
        cursor += len(block)
    payload.write_bytes(b''.join(chunks))
    meta.write_text(json.dumps(rows, separators=(',', ':')))
    (OUT / f'{prefix}_source_manifest.json').write_text(json.dumps(manifest, indent=2))
    return payload, meta, rows


def collect_values(short, rows, safe, infos):
    return wave24.metrics_for(short, rows, safe, infos)


def summarize(short, rows, values):
    ids = sorted({row['subject'] for row in rows if row['cohort'] == short})
    by_policy = {p: {row['subject']: i for i, row in enumerate(rows)
                     if row['cohort'] == short and row['policy'] == p} for p in POLICIES}
    if any(set(by_policy[p]) != set(ids) for p in POLICIES):
        raise RuntimeError(f'incomplete selector output for {short}')
    report = {'subjects': len(ids), 'candidateMinusSamePolicyOff': {}, 'candidatePolicyMinusUniform': {},
              'offPolicyMinusUniform': {}, 'means': {}}
    for pi, policy in enumerate(POLICIES):
        report['candidateMinusSamePolicyOff'][policy] = {}
        report['means'][policy] = {'candidate': {}, 'off': {}}
        for mi, metric in enumerate(METRICS):
            candidate = [values[by_policy[policy][s]]['candidate'][metric] for s in ids]
            off = [values[by_policy[policy][s]]['off'][metric] for s in ids]
            report['candidateMinusSamePolicyOff'][policy][metric] = wave24.paired(
                candidate, off, 20262700 + pi * 10 + mi)
            report['means'][policy]['candidate'][metric] = float(np.mean(candidate))
            report['means'][policy]['off'][metric] = float(np.mean(off))
        for mode in ('candidate', 'off'):
            report['means'][policy][mode]['tgtRatio'] = float(np.mean([
                values[by_policy[policy][s]][mode]['tgtRatio'] for s in ids]))
    for pi, policy in enumerate(POLICIES[1:], 1):
        report['candidatePolicyMinusUniform'][policy] = {}
        report['offPolicyMinusUniform'][policy] = {}
        for mi, metric in enumerate(METRICS):
            for mode, key, seed0 in (('candidate', 'candidatePolicyMinusUniform', 20262800),
                                     ('off', 'offPolicyMinusUniform', 20262900)):
                report[key][policy][metric] = wave24.paired(
                    [values[by_policy[policy][s]][mode][metric] for s in ids],
                    [values[by_policy['uniform'][s]][mode][metric] for s in ids],
                    seed0 + pi * 10 + mi)
    return report


def main():
    started = time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Wave27 requires NVIDIA L4')
    infos = wave17.load_cohorts()
    cached_rows = json.loads((OUT / 'agent2_wave24_temporal_sweep_inputs.json').read_text())
    cached_path = OUT / 'agent2_wave24_temporal_sweep_fused.f32'
    expected = len(cached_rows) * 2 * 468 * 3 * 4
    if cached_path.stat().st_size != expected:
        raise RuntimeError(f'Wave24 cache bytes {cached_path.stat().st_size} != {expected}')
    cached = np.asarray(np.memmap(cached_path, mode='r', dtype='<f4',
                                  shape=(len(cached_rows), 2, 468, 3))).copy()
    random_out = OUT / 'stage/agent2_wave27_random5'
    random_out.mkdir(parents=True, exist_ok=True)
    wave24.OUT = random_out
    payload, meta, random_rows = make_random_rows(infos)
    random_pred, timing = wave24.run_fusion(payload, meta, random_rows)
    all_rows = cached_rows + random_rows
    all_pred = np.concatenate((cached, random_pred), axis=0)
    safe, topology = wave24.guard(all_pred, all_rows, infos)
    values = {}
    for short in COHORTS:
        values.update(collect_values(short, all_rows, safe, infos))
    report = {short: summarize(short, all_rows, values) for short in COHORTS}
    flips = sum(sum(v['retainedFlips'].values()) for v in topology.values())
    if flips:
        raise RuntimeError(f'Wave27 retained topology flips: {flips}')
    result = {
        'experiment': 'agent2_wave27_random_5of30_selector_comparison',
        'protocol': 'deterministic subject-seeded random permutation of each scripted 30-frame trajectory; accept the first five frames with successful MediaPipe detection, record no-face rejections; compare with cached Wave5 uniform and condition selections; fixed Wave18 larger-eye correction; same policy off/candidate views; 10000 paired subject bootstrap; RDF11 locked; 3DWF remains fixed-five evaluation-only and is not included in temporal selection',
        'selectorPolicies': list(POLICIES), 'metrics': list(METRICS), 'bootstrapResamples': 10000,
        'rdf232': report['rdf232'], 'lockedRdf11': report['rdf11'],
        'topology': topology, 'finalFlips': flips, 'fusionTimingMs': timing,
        'gpuName': torch.cuda.get_device_name(0), 'runtimeSec': time.time() - started,
        'selectedRandomRows': random_rows,
        'sourceManifest': 'agent2_wave27_random5_source_manifest.json',
        'scopeCaveat': 'synthetic resampling of fixed source photos with scripted scale, blur and eye-line occlusion; not captured phone video',
        'researchOnly': True
    }
    output = OUT / 'agent2_wave27_random_5of30_selector_result.json'
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
