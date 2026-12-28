"""Subject-disjoint selection of a Wave24 temporal view policy; research only."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer'
sys.path.insert(0, str(ROOT / 'research'))
import agent2_wave17_bilateral_iris_l4 as wave17
import agent2_wave24_temporal_sweep_eye_fallback_l4 as wave24

POLICIES = ('uniform', 'det', 'cond')
METRICS = ('whole', 'nose', 'exactScanMm', 'refRatioApe', 'baryRefApe')


def main():
    started = time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Wave25 requires the Colab NVIDIA L4')
    infos = wave17.load_cohorts()
    rows_path = OUT / 'agent2_wave24_temporal_sweep_inputs.json'
    pred_path = OUT / 'agent2_wave24_temporal_sweep_fused.f32'
    rows = json.loads(rows_path.read_text())
    expected = len(rows) * 2 * 468 * 3 * 4
    if pred_path.stat().st_size != expected:
        raise RuntimeError(f'cached fused prediction bytes {pred_path.stat().st_size} != {expected}')
    pred = np.memmap(pred_path, mode='r', dtype='<f4', shape=(len(rows), 2, 468, 3))
    safe, topology = wave24.guard(pred, rows, infos)
    values = wave24.metrics_for('rdf232', rows, safe, infos)
    ix = np.asarray([i for i, row in enumerate(rows) if row['cohort'] == 'rdf232'])
    subjects = np.asarray([rows[i]['subject'] for i in ix])
    unique_subjects = sorted(set(subjects.tolist()))
    if len(unique_subjects) != 232 or len(ix) != 232 * len(POLICIES):
        raise RuntimeError(f'unexpected RDF232 policy rows: {len(unique_subjects)} subjects, {len(ix)} rows')
    policy_rows = {p: {rows[i]['subject']: i for i in ix if rows[i]['policy'] == p} for p in POLICIES}
    folds = list(GroupKFold(n_splits=5).split(np.arange(len(unique_subjects)), groups=np.asarray(unique_subjects)))
    assignments = {}
    fold_records = []
    oof_policy = {}
    for fold, (train_pos, test_pos) in enumerate(folds, 1):
        train_subjects = [unique_subjects[i] for i in train_pos]
        test_subjects = [unique_subjects[i] for i in test_pos]
        candidate_summaries = {}
        eligible = []
        for pi, policy in enumerate(POLICIES):
            train = {m: wave24.paired(
                [values[policy_rows[policy][s]]['candidate'][m] for s in train_subjects],
                [values[policy_rows[policy][s]]['off'][m] for s in train_subjects],
                20262500 + fold * 100 + pi * 10 + mi)
                for mi, m in enumerate(('whole', 'nose', 'exactScanMm'))}
            score = float(np.mean([values[policy_rows[policy][s]]['candidate']['whole'] for s in train_subjects]))
            passes = all(train[m]['ci95'][1] < 0 for m in train)
            candidate_summaries[policy] = {'trainMeanCandidateWholeMm': score,
                                           'candidateMinusSamePolicyOff': train,
                                           'passesAllThreeTrainCIGates': passes}
            if passes:
                eligible.append(policy)
        # Uniform is the declared deterministic fallback if no policy clears all gates.
        selected = min(eligible, key=lambda p: candidate_summaries[p]['trainMeanCandidateWholeMm']) if eligible else 'uniform'
        for subject in test_subjects:
            oof_policy[subject] = selected
            assignments[subject] = fold
        fold_records.append({'fold': fold, 'trainSubjects': len(train_subjects), 'testSubjects': len(test_subjects),
                             'eligiblePolicies': eligible, 'selectedPolicy': selected,
                             'training': candidate_summaries})

    oof = {}
    for metric in METRICS:
        cand, off = [], []
        for subject in unique_subjects:
            policy = oof_policy[subject]
            row_values = values[policy_rows[policy][subject]]
            cand.append(row_values['candidate'][metric])
            off.append(row_values['off'][metric])
        oof[metric] = wave24.paired(cand, off, 20262600 + METRICS.index(metric))
    oof['meanCandidateTgtRatio'] = float(np.mean([
        values[policy_rows[oof_policy[s]][s]]['candidate']['tgtRatio'] for s in unique_subjects]))
    oof['meanOffTgtRatio'] = float(np.mean([
        values[policy_rows[oof_policy[s]][s]]['off']['tgtRatio'] for s in unique_subjects]))
    oof['policyCounts'] = {p: sum(v == p for v in oof_policy.values()) for p in POLICIES}

    counts = oof['policyCounts']
    frozen = max(POLICIES, key=lambda p: (counts[p], -POLICIES.index(p)))
    locked_values = wave24.metrics_for('rdf11', rows, safe, infos)
    locked_subjects = sorted({rows[i]['subject'] for i in locked_values})
    locked_rows = {rows[i]['subject']: i for i in locked_values if rows[i]['policy'] == frozen}
    locked = {m: wave24.paired(
        [locked_values[locked_rows[s]]['candidate'][m] for s in locked_subjects],
        [locked_values[locked_rows[s]]['off'][m] for s in locked_subjects],
        20262700 + mi) for mi, m in enumerate(METRICS)}
    locked['selectedPolicy'] = frozen
    locked['selectedFromRdf232NestedFoldsOnly'] = True
    locked['subjects'] = len(locked_subjects)
    locked['meanCandidateTgtRatio'] = float(np.mean([locked_values[locked_rows[s]]['candidate']['tgtRatio'] for s in locked_subjects]))
    locked['meanOffTgtRatio'] = float(np.mean([locked_values[locked_rows[s]]['off']['tgtRatio'] for s in locked_subjects]))

    prior = json.loads((OUT / 'agent2_wave24_temporal_sweep_eye_fallback_result.json').read_text())
    result = {
        'experiment': 'agent2_wave25_nested_temporal_policy_selection',
        'protocol': 'five-fold GroupKFold on RDF232 subjects; policy eligibility requires 10000-resample paired 95% upper CI below zero for whole, nose, and exact scan; among eligible policies choose lowest training candidate whole RMSE, otherwise uniform fallback; per-subject OOF policy metrics; modal policy frozen from outer folds and evaluated once on locked RDF11; external 3DWF remains fixed-five evaluation-only copied from Wave24',
        'policies': list(POLICIES), 'metrics': list(METRICS), 'bootstrapResamples': 10000,
        'rdf232Subjects': len(unique_subjects), 'folds': fold_records,
        'rdf232OutOfFold': oof, 'lockedRdf11': locked,
        'external3dwfFixedFiveWave24': prior['external3dwfFixedFiveView'],
        'external3dwfEvidenceSource': 'agent2_wave24_temporal_sweep_eye_fallback_result.json; not used in policy selection',
        'topology': topology, 'finalFlips': sum(sum(v['retainedFlips'].values()) for v in topology.values()),
        'gpuName': torch.cuda.get_device_name(0), 'runtimeSec': time.time() - started,
        'scopeCaveat': prior.get('scopeCaveat', prior.get('sourceCaveat')),
        'researchOnly': True
    }
    if result['finalFlips'] != 0:
        raise RuntimeError(f'Wave25 retained flips: {result["finalFlips"]}')
    output = OUT / 'agent2_wave25_nested_policy_selection_result.json'
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
