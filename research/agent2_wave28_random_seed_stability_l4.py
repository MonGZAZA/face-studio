"""Test condition-vs-random selector stability across independent random seeds."""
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
import agent2_wave27_random_5of30_selector_l4 as wave27

COHORTS = ('rdf232', 'rdf11')
METRICS = ('whole', 'nose', 'exactScanMm', 'refRatioApe', 'baryRefApe')
RANDOM_POLICIES = ('random5', 'random5_r1', 'random5_r2')


def pair(a, b, seed):
    return wave24.paired(a, b, seed)


def main():
    started = time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Wave28 requires NVIDIA L4')
    infos = wave17.load_cohorts()
    base_rows = json.loads((OUT / 'agent2_wave24_temporal_sweep_inputs.json').read_text())
    base_path = OUT / 'agent2_wave24_temporal_sweep_fused.f32'
    base = np.asarray(np.memmap(base_path, mode='r', dtype='<f4',
                                shape=(len(base_rows), 2, 468, 3))).copy()
    random_rows_all = [json.loads((OUT / 'agent2_wave27_random5_inputs.json').read_text())]
    random_pred_all = [np.asarray(np.memmap(
        OUT / 'stage/agent2_wave27_random5/agent2_wave24_temporal_sweep_fused.f32', mode='r', dtype='<f4',
        shape=(len(random_rows_all[0]), 2, 468, 3))).copy()]
    timings, rejections = {}, {}
    for replicate in (1, 2):
        run_dir = OUT / f'stage/agent2_wave28_random5_r{replicate}'
        run_dir.mkdir(parents=True, exist_ok=True)
        wave24.OUT = run_dir
        payload, meta, rows = wave27.make_random_rows(infos, replicate=replicate)
        pred, timing = wave24.run_fusion(payload, meta, rows)
        random_rows_all.append(rows)
        random_pred_all.append(pred)
        timings[f'random5_r{replicate}'] = timing
        rejections[f'random5_r{replicate}'] = sum(len(r.get('rejectedNoFaceFrameTimes', [])) for r in rows)
        print(f'completed random replicate {replicate}: {len(rows)} rows', flush=True)
    rows = base_rows + [r for group in random_rows_all for r in group]
    pred = np.concatenate([base] + random_pred_all, axis=0)
    safe, topology = wave24.guard(pred, rows, infos)
    values = {}
    for cohort in COHORTS:
        values.update(wave24.metrics_for(cohort, rows, safe, infos))

    report = {}
    for ci, cohort in enumerate(COHORTS):
        subjects = sorted({r['subject'] for r in rows if r['cohort'] == cohort})
        ix = {p: {r['subject']: j for j, r in enumerate(rows)
                  if r['cohort'] == cohort and r['policy'] == p}
              for p in ('uniform', 'cond', *RANDOM_POLICIES)}
        if any(set(ix[p]) != set(subjects) for p in ix):
            raise RuntimeError(f'incomplete cohort/policy coverage: {cohort}')
        report[cohort] = {'subjects': len(subjects), 'candidateMinusSamePolicyOff': {},
                          'meanCandidate': {}, 'meanOff': {}, 'candidatePolicyContrasts': {},
                          'offPolicyContrasts': {}, 'perRandomSeedConditionMinusRandom': {}}
        for pi, policy in enumerate(('uniform', 'cond', *RANDOM_POLICIES)):
            report[cohort]['candidateMinusSamePolicyOff'][policy] = {}
            report[cohort]['meanCandidate'][policy] = {}
            report[cohort]['meanOff'][policy] = {}
            for mi, metric in enumerate(METRICS):
                c = [values[ix[policy][s]]['candidate'][metric] for s in subjects]
                o = [values[ix[policy][s]]['off'][metric] for s in subjects]
                report[cohort]['candidateMinusSamePolicyOff'][policy][metric] = pair(
                    c, o, 20262800 + ci * 1000 + pi * 20 + mi)
                report[cohort]['meanCandidate'][policy][metric] = float(np.mean(c))
                report[cohort]['meanOff'][policy][metric] = float(np.mean(o))
            for mode, dest in (('candidate', report[cohort]['meanCandidate']),
                               ('off', report[cohort]['meanOff'])):
                dest[policy]['tgtRatio'] = float(np.mean([values[ix[policy][s]][mode]['tgtRatio'] for s in subjects]))

        def policy_values(policy, mode, metric):
            return np.asarray([np.mean([values[ix[p][s]][mode][metric] for p in RANDOM_POLICIES], dtype=np.float64)
                               for s in subjects]) if policy == 'random5Average' else np.asarray(
                [values[ix[policy][s]][mode][metric] for s in subjects], dtype=np.float64)

        contrasts = (('conditionMinusRandom5Average', 'cond', 'random5Average'),
                     ('random5AverageMinusUniform', 'random5Average', 'uniform'),
                     ('conditionMinusUniform', 'cond', 'uniform'))
        for mode, store in (('candidate', 'candidatePolicyContrasts'), ('off', 'offPolicyContrasts')):
            for name, pa, pb in contrasts:
                report[cohort][store][name] = {}
                for mi, metric in enumerate(METRICS):
                    report[cohort][store][name][metric] = pair(
                        policy_values(pa, mode, metric), policy_values(pb, mode, metric),
                        20262900 + ci * 1000 + (0 if mode == 'candidate' else 300) + contrasts.index((name, pa, pb)) * 20 + mi)
        for replicate, policy in enumerate(RANDOM_POLICIES):
            report[cohort]['perRandomSeedConditionMinusRandom'][policy] = {}
            for mi, metric in enumerate(METRICS):
                report[cohort]['perRandomSeedConditionMinusRandom'][policy][metric] = pair(
                    [values[ix['cond'][s]]['candidate'][metric] for s in subjects],
                    [values[ix[policy][s]]['candidate'][metric] for s in subjects],
                    20263200 + ci * 1000 + replicate * 20 + mi)

    flips = sum(sum(v['retainedFlips'].values()) for v in topology.values())
    if flips:
        raise RuntimeError(f'Wave28 retained topology flips: {flips}')
    result = {
        'experiment': 'agent2_wave28_random_seed_stability',
        'protocol': 'Wave27 subject-seeded random five valid frames plus two additional independent random permutations per subject from the same 30-frame synthetic trajectory; average random metric over three seeds within subject before paired bootstrap; compare with fixed Wave5 uniform and condition selectors; correction fixed to Wave18; RDF232 group evidence and locked RDF11 evaluation; all scans and guarded predictions scored on L4',
        'randomReplicates': list(RANDOM_POLICIES), 'metrics': list(METRICS), 'bootstrapResamples': 10000,
        'rdf232': report['rdf232'], 'lockedRdf11': report['rdf11'],
        'randomFrameRejectionsByNewSeed': rejections, 'fusionTimingByNewSeedMs': timings,
        'topology': topology, 'finalFlips': flips, 'gpuName': torch.cuda.get_device_name(0),
        'runtimeSec': time.time() - started,
        'scopeCaveat': 'synthetic resampling of fixed source photos with scripted scale, blur, and eye-line occlusion; not captured phone video',
        'researchOnly': True
    }
    path = OUT / 'agent2_wave28_random_seed_stability_result.json'
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
