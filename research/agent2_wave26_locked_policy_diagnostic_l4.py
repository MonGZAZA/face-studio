"""Decompose Wave25's locked RDF11 mismatch across temporal policies."""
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
import agent2_wave17_bilateral_iris_l4 as wave17
import agent2_wave24_temporal_sweep_eye_fallback_l4 as wave24

POLICIES = ('uniform', 'det', 'cond')
METRICS = ('whole', 'nose', 'exactScanMm', 'refRatioApe', 'baryRefApe')


def mean_pair(a, b, seed):
    return wave24.paired(a, b, seed)


def cohort_report(short, rows, values):
    indices = [i for i, row in enumerate(rows) if row['cohort'] == short]
    subjects = sorted({rows[i]['subject'] for i in indices})
    by_policy = {p: {rows[i]['subject']: i for i in indices if rows[i]['policy'] == p} for p in POLICIES}
    if any(set(by_policy[p]) != set(subjects) for p in POLICIES):
        raise RuntimeError(f'incomplete policy rows for {short}')
    report = {'subjects': len(subjects), 'perPolicy': {}, 'candidatePolicyMinusUniform': {},
              'offPolicyMinusUniform': {}}
    for pi, policy in enumerate(POLICIES):
        entries = [values[by_policy[policy][s]] for s in subjects]
        one = {'candidateMinusSamePolicyOff': {}, 'meanCandidate': {}, 'meanOff': {}}
        for mi, metric in enumerate(METRICS):
            c = [x['candidate'][metric] for x in entries]
            o = [x['off'][metric] for x in entries]
            one['candidateMinusSamePolicyOff'][metric] = mean_pair(c, o, 20262610 + pi * 10 + mi)
            one['meanCandidate'][metric] = float(np.mean(c))
            one['meanOff'][metric] = float(np.mean(o))
        one['meanCandidate']['tgtRatio'] = float(np.mean([x['candidate']['tgtRatio'] for x in entries]))
        one['meanOff']['tgtRatio'] = float(np.mean([x['off']['tgtRatio'] for x in entries]))
        report['perPolicy'][policy] = one
    for pi, policy in enumerate(POLICIES[1:], 1):
        ccomp, ocomp = {}, {}
        for mi, metric in enumerate(METRICS):
            ccomp[metric] = mean_pair(
                [values[by_policy[policy][s]]['candidate'][metric] for s in subjects],
                [values[by_policy['uniform'][s]]['candidate'][metric] for s in subjects],
                20262710 + pi * 10 + mi)
            ocomp[metric] = mean_pair(
                [values[by_policy[policy][s]]['off'][metric] for s in subjects],
                [values[by_policy['uniform'][s]]['off'][metric] for s in subjects],
                20262810 + pi * 10 + mi)
        report['candidatePolicyMinusUniform'][policy] = ccomp
        report['offPolicyMinusUniform'][policy] = ocomp
    return report


def main():
    started = time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Wave26 requires NVIDIA L4')
    infos = wave17.load_cohorts()
    rows_path = OUT / 'agent2_wave24_temporal_sweep_inputs.json'
    pred_path = OUT / 'agent2_wave24_temporal_sweep_fused.f32'
    rows = json.loads(rows_path.read_text())
    expected = len(rows) * 2 * 468 * 3 * 4
    if pred_path.stat().st_size != expected:
        raise RuntimeError(f'cached Wave24 prediction bytes {pred_path.stat().st_size} != {expected}')
    pred = np.memmap(pred_path, mode='r', dtype='<f4', shape=(len(rows), 2, 468, 3))
    safe, topology = wave24.guard(pred, rows, infos)
    rdf = {}
    for short in ('rdf232', 'rdf11'):
        values = wave24.metrics_for(short, rows, safe, infos)
        rdf[short] = cohort_report(short, rows, values)
    flips = sum(sum(v['retainedFlips'].values()) for v in topology.values())
    if flips != 0:
        raise RuntimeError(f'Wave26 retained topology flips: {flips}')
    result = {
        'experiment': 'agent2_wave26_locked_policy_effect_decomposition',
        'protocol': 're-score cached Wave24 off/candidate meshes for uniform, determinant, and condition policies on RDF232 and locked RDF11; B0-relative topology guard; paired subject bootstrap with 10000 resamples; report correction effect within policy separately from policy effect for candidate and off meshes',
        'policies': list(POLICIES), 'metrics': list(METRICS), 'bootstrapResamples': 10000,
        'rdf232': rdf['rdf232'], 'lockedRdf11': rdf['rdf11'], 'topology': topology,
        'finalFlips': flips, 'gpuName': torch.cuda.get_device_name(0),
        'runtimeSec': time.time() - started, 'researchOnly': True,
        'sourceCaveat': 'synthetic temporal resampling of fixed source photos; not captured phone video'
    }
    path = OUT / 'agent2_wave26_locked_policy_diagnostic_result.json'
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
