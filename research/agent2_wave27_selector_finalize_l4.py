"""Finalize Wave27 policy contrasts from cached random and Wave24 predictions."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer'
sys.path.insert(0, str(ROOT / 'research'))
sys.path.insert(0, str(ROOT / 'scripts/agent2_colab'))
import agent2_wave17_bilateral_iris_l4 as wave17
import agent2_wave24_temporal_sweep_eye_fallback_l4 as wave24

METRICS = ('whole', 'nose', 'exactScanMm', 'refRatioApe', 'baryRefApe')


def main():
    start = time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Wave27 finalization requires NVIDIA L4')
    infos = wave17.load_cohorts()
    rows24 = json.loads((OUT / 'agent2_wave24_temporal_sweep_inputs.json').read_text())
    rows_random = json.loads((OUT / 'agent2_wave27_random5_inputs.json').read_text())
    rows = rows24 + rows_random
    p24 = OUT / 'agent2_wave24_temporal_sweep_fused.f32'
    prandom = OUT / 'stage/agent2_wave27_random5/agent2_wave24_temporal_sweep_fused.f32'
    a = np.memmap(p24, mode='r', dtype='<f4', shape=(len(rows24), 2, 468, 3))
    b = np.memmap(prandom, mode='r', dtype='<f4', shape=(len(rows_random), 2, 468, 3))
    pred = np.concatenate((np.asarray(a).copy(), np.asarray(b).copy()), axis=0)
    safe, topology = wave24.guard(pred, rows, infos)
    all_values = {}
    for short in ('rdf232', 'rdf11'):
        all_values.update(wave24.metrics_for(short, rows, safe, infos))
    policy_rows = {c: {p: {r['subject']: i for i, r in enumerate(rows)
                           if r['cohort'] == c and r['policy'] == p}
                       for p in ('uniform', 'cond', 'random5')}
                   for c in ('rdf232', 'rdf11')}
    direct = {}
    for ci, cohort in enumerate(('rdf232', 'rdf11')):
        subjects = sorted(policy_rows[cohort]['cond'])
        direct[cohort] = {'conditionMinusRandom5Candidate': {},
                          'conditionMinusRandom5Off': {}}
        for mi, metric in enumerate(METRICS):
            for mode, name, seed in (('candidate', 'conditionMinusRandom5Candidate', 20263000),
                                     ('off', 'conditionMinusRandom5Off', 20263100)):
                direct[cohort][name][metric] = wave24.paired(
                    [all_values[policy_rows[cohort]['cond'][s]][mode][metric] for s in subjects],
                    [all_values[policy_rows[cohort]['random5'][s]][mode][metric] for s in subjects],
                    seed + ci * 100 + mi)
    old = json.loads((OUT / 'agent2_wave27_random_5of30_selector_result.json').read_text())
    rows_valid = [r for r in rows_random if r['nViews'] == 5]
    rejected = sum(len(r.get('rejectedNoFaceFrameTimes', [])) for r in rows_random)
    attempts = sum(len(r.get('randomAttemptFrameTimes', [])) for r in rows_random)
    result = {k: v for k, v in old.items() if k not in ('selectedRandomRows',)}
    result.update({
        'candidatePolicyPairwiseContrasts': direct,
        'randomSelectionDiagnostics': {
            'subjectsWithFiveValidViews': len(rows_valid),
            'totalSubjects': len(rows_random),
            'totalRandomFrameAttempts': attempts,
            'rejectedNoFaceFrames': rejected,
            'selectedFrameTimesBySubject': {f"{r['cohort']}/{r['subject']}": r['selectedFrameTimes'] for r in rows_random},
            'selectionRowsFile': 'agent2_wave27_random5_inputs.json',
            'sourceManifestFile': 'agent2_wave27_random5_source_manifest.json'
        },
        'topology': topology,
        'finalFlips': sum(sum(v['retainedFlips'].values()) for v in topology.values()),
        'runtimeFinalizeSec': time.time() - start,
        'finalizerGpuName': torch.cuda.get_device_name(0)
    })
    if result['finalFlips']:
        raise RuntimeError(f'Wave27 retained topology flips: {result["finalFlips"]}')
    output = OUT / 'agent2_wave27_random_5of30_selector_result.json'
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
