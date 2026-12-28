"""Nested calibration of iris-distance fallback strength on temporal views."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer'
sys.path.insert(0, str(ROOT / 'research'))
sys.path.insert(0, str(ROOT / 'scripts/agent2_colab'))
import agent2_wave17_bilateral_iris_l4 as wave17
import agent2_wave24_temporal_sweep_eye_fallback_l4 as wave24

BETAS = (0.0, 0.25, 0.5, 0.75, 1.0)
POLICIES = ('uniform', 'det', 'cond', 'random5', 'random5_r1', 'random5_r2')
COHORTS = ('rdf232', 'rdf11')
METRICS = ('whole', 'nose', 'exactScanMm', 'refRatioApe', 'baryRefApe')
GATE_METRICS = ('whole', 'nose', 'exactScanMm')


def assemble_inputs():
    sources = [
        (OUT / 'agent2_wave24_temporal_sweep_inputs.f32', OUT / 'agent2_wave24_temporal_sweep_inputs.json'),
        (OUT / 'agent2_wave27_random5_inputs.f32', OUT / 'agent2_wave27_random5_inputs.json'),
        (OUT / 'agent2_wave28_random5_r1_inputs.f32', OUT / 'agent2_wave28_random5_r1_inputs.json'),
        (OUT / 'agent2_wave28_random5_r2_inputs.f32', OUT / 'agent2_wave28_random5_r2_inputs.json')]
    rows, blocks, cursor = [], [], 0
    for payload_path, meta_path in sources:
        payload = payload_path.read_bytes()
        for row in json.loads(meta_path.read_text()):
            if row['cohort'] not in COHORTS:
                continue
            old_start = row['offsetBytes']
            nbytes = row['nViews'] * row['landmarkCount'] * 3 * 4
            block = payload[old_start:old_start + nbytes]
            if len(block) != nbytes:
                raise RuntimeError(f'invalid landmark payload slice for {row["cohort"]}/{row["subject"]}')
            rows.append({**row, 'offsetBytes': cursor})
            blocks.append(block)
            cursor += len(block)
    input_path = OUT / 'agent2_wave29_temporal_fallback_inputs.f32'
    meta_path = OUT / 'agent2_wave29_temporal_fallback_inputs.json'
    input_path.write_bytes(b''.join(blocks))
    meta_path.write_text(json.dumps(rows, separators=(',', ':')))
    expected = sum(r['nViews'] * r['landmarkCount'] * 3 * 4 for r in rows)
    if input_path.stat().st_size != expected:
        raise RuntimeError('Wave29 assembled input byte count mismatch')
    return input_path, meta_path, rows


def run_grid(input_path, meta_path, rows):
    runner = OUT / 'agent2_wave29_fallback_shrinkage_runner.mjs'
    output = OUT / 'agent2_wave29_fallback_shrinkage_fused.f32'
    runner.write_text(r'''import{createServer}from'vite';import{readFile,writeFile}from'node:fs/promises';import{performance}from'node:perf_hooks';const rows=JSON.parse(await readFile(process.argv[2],'utf8')),src=await readFile(process.argv[3]);const betas=[0,.25,.5,.75,1],server=await createServer({configFile:false,root:process.cwd(),server:{middlewareMode:true},appType:'custom',logLevel:'error'});try{const{fuseShape,distanceFromIris}=await server.ssrLoadModule('/src/reconstruct/fusion.ts');const{thaiProfilePrior,THIN_PRIOR_DEPTH}=await server.ssrLoadModule('/src/reconstruct/populationPrior.ts');const opts={priorShape:thaiProfilePrior(),priorDepth:THIN_PRIOR_DEPTH},blocks=[],timings=[];let total=0;for(const r of rows){const views=[];let off=r.offsetBytes;for(let v=0;v<r.nViews;v++){const n=r.landmarkCount*3,buf=src.subarray(off,off+n*4);off+=n*4;views.push({landmarks:new Float32Array(buf.buffer,buf.byteOffset,n).slice(),width:r.sizes[v][0],height:r.sizes[v][1],weight:1})}const meshViews=views.map(x=>({...x,landmarks:x.landmarks.slice(0,1404)}));const base=fuseShape(meshViews,{perspective:false,...opts}).positions;const info=views.map(x=>{const current=distanceFromIris(x.landmarks,x.width,x.height);if(current===null)return{current:null,fallback:null};const dias=[];for(const c of [468,473]){const dist=(a,b)=>Math.hypot((x.landmarks[a*3]-x.landmarks[b*3])*x.width,(x.landmarks[a*3+1]-x.landmarks[b*3+1])*x.height);const d=Math.max(dist(c+1,c+3),dist(c+2,c+4));if(Number.isFinite(d)&&d>1)dias.push(d)}if(!dias.length)return{current,fallback:current};const mean=dias.reduce((a,b)=>a+b,0)/dias.length,eyes=dias.map(d=>current*mean/d),ap=[Math.abs(x.landmarks[478]-x.landmarks[436]),Math.abs(x.landmarks[1159]-x.landmarks[1123])],eye=ap[1]>ap[0]?1:0;return{current,fallback:eyes[eye]}});const preds=[Float32Array.from(base)],ms=[];for(const beta of betas){const t=performance.now(),lifted=views.map((x,j)=>{const q=info[j],distance=q.current===null?null:(1-beta)*q.current+beta*q.fallback;return distance===null?x:{...x,distanceCm:2*distance}}),mesh=fuseShape(lifted,{perspective:true,...opts}).positions;ms.push(performance.now()-t);preds.push(Float32Array.from(mesh))}timings.push({cohort:r.cohort,subject:r.subject,policy:r.policy,ms});for(const p of preds){blocks.push(Buffer.from(p.buffer));total+=468*3*4}}await writeFile(process.argv[4],Buffer.concat(blocks,total));await writeFile(process.argv[5],JSON.stringify({rows:rows.length,betas,timings}))}finally{await server.close()}''')
    timing_path = OUT / 'agent2_wave29_fallback_shrinkage_timing.json'
    subprocess.run(['node', str(runner), str(meta_path), str(input_path), str(output), str(timing_path)],
                   cwd=ROOT, check=True)
    expected = len(rows) * (1 + len(BETAS)) * 468 * 3 * 4
    if output.stat().st_size != expected:
        raise RuntimeError(f'Wave29 grid output bytes {output.stat().st_size} != {expected}')
    pred = np.memmap(output, mode='r', dtype='<f4',
                     shape=(len(rows), 1 + len(BETAS), 468, 3))
    return np.asarray(pred).copy(), json.loads(timing_path.read_text())


def main():
    started = time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Wave29 requires NVIDIA L4')
    infos = wave17.load_cohorts()
    input_path, meta_path, rows = assemble_inputs()
    pred, timing = run_grid(input_path, meta_path, rows)

    # Audit parity against Wave24/Wave27/Wave28 cached off and beta=1 outputs.
    sources = {
        'uniform': (OUT / 'agent2_wave24_temporal_sweep_inputs.json', OUT / 'agent2_wave24_temporal_sweep_fused.f32'),
        'det': (OUT / 'agent2_wave24_temporal_sweep_inputs.json', OUT / 'agent2_wave24_temporal_sweep_fused.f32'),
        'cond': (OUT / 'agent2_wave24_temporal_sweep_inputs.json', OUT / 'agent2_wave24_temporal_sweep_fused.f32'),
        'random5': (OUT / 'agent2_wave27_random5_inputs.json', OUT / 'stage/agent2_wave27_random5/agent2_wave24_temporal_sweep_fused.f32'),
        'random5_r1': (OUT / 'agent2_wave28_random5_r1_inputs.json', OUT / 'stage/agent2_wave28_random5_r1/agent2_wave24_temporal_sweep_fused.f32'),
        'random5_r2': (OUT / 'agent2_wave28_random5_r2_inputs.json', OUT / 'stage/agent2_wave28_random5_r2/agent2_wave24_temporal_sweep_fused.f32')}
    parity = {}
    for policy, (source_meta, source_pred) in sources.items():
        old_rows = [r for r in json.loads(source_meta.read_text()) if r['cohort'] in COHORTS and r['policy'] == policy]
        if policy in ('uniform', 'det', 'cond'):
            old_rows = [r for r in json.loads(source_meta.read_text()) if r['cohort'] in COHORTS and r['policy'] == policy]
        old = np.memmap(source_pred, mode='r', dtype='<f4', shape=(
            len(json.loads(source_meta.read_text())), 2, 468, 3))
        old_index = {r['subject']: i for i, r in enumerate(json.loads(source_meta.read_text()))
                     if r['cohort'] in COHORTS and r['policy'] == policy}
        new_index = {r['subject']: i for i, r in enumerate(rows) if r['policy'] == policy}
        diffs = []
        for subject in old_index:
            ni, oi = new_index[subject], old_index[subject]
            diffs.extend((float(np.max(np.abs(pred[ni, 0] - old[oi, 0]))),
                          float(np.max(np.abs(pred[ni, -1] - old[oi, 1])))))
        parity[policy] = max(diffs) if diffs else None
        if parity[policy] is not None and parity[policy] > 1e-3:
            raise RuntimeError(f'Wave29 replay parity failed for {policy}: {parity[policy]}')

    # Guard off and each beta separately; all policy/seed rows are subject matched.
    safe = np.empty_like(pred)
    topology = {}
    for bi in range(1 + len(BETAS)):
        pair_pred = pred[:, [0, bi], :, :]
        guarded, audit = wave24.guard(pair_pred, rows, infos)
        safe[:, bi] = guarded[:, 1]
        if bi == 0:
            safe[:, 0] = guarded[:, 0]
        topology[str('off' if bi == 0 else BETAS[bi - 1])] = audit
    flips = sum(sum(v['retainedFlips'].values()) for audit in topology.values() for v in audit.values())
    if flips:
        raise RuntimeError(f'Wave29 retained topology flips: {flips}')

    # Per-beta metric table, indexed by policy/cohort/subject/global input row.
    metrics = {b: {} for b in BETAS}
    for bi, beta in enumerate(BETAS, start=1):
        pair_safe = np.stack((safe[:, 0], safe[:, bi]), axis=1)
        for cohort in COHORTS:
            metrics[beta].update(wave24.metrics_for(cohort, rows, pair_safe, infos))

    results = {'rdf232': {}, 'lockedRdf11': {}}
    for cohort, dest in (('rdf232', 'rdf232'), ('rdf11', 'lockedRdf11')):
        subjects = sorted({r['subject'] for r in rows if r['cohort'] == cohort})
        groups = {p: {r['subject']: i for i, r in enumerate(rows)
                      if r['cohort'] == cohort and r['policy'] == p} for p in POLICIES}
        if any(set(groups[p]) != set(subjects) for p in POLICIES):
            raise RuntimeError(f'Wave29 policy coverage mismatch for {cohort}')
        cohort_result = {'subjects': len(subjects), 'perPolicy': {}}
        for pi, policy in enumerate(POLICIES):
            per_beta = {}
            for bi, beta in enumerate(BETAS):
                vals = metrics[beta]
                row_ids = [groups[policy][s] for s in subjects]
                per_beta[str(beta)] = {'meanCandidateTgtRatio': float(np.mean([
                    vals[i]['candidate']['tgtRatio'] for i in row_ids]))}
                for mi, metric in enumerate(METRICS):
                    per_beta[str(beta)][metric] = wave24.paired(
                        [vals[i]['candidate'][metric] for i in row_ids],
                        [vals[i]['off'][metric] for i in row_ids],
                        20262900 + (0 if cohort == 'rdf232' else 5000) + pi * 100 + bi * 10 + mi)
            item = {'betaCandidateMinusMatchedOff': per_beta}
            if cohort == 'rdf232':
                identities = np.asarray(subjects)
                fold_data = list(GroupKFold(n_splits=5).split(np.arange(len(subjects)), groups=identities))
                oof_beta, fold_rows = {}, []
                for fold, (train_idx, test_idx) in enumerate(fold_data, 1):
                    train_subjects = [subjects[i] for i in train_idx]
                    test_subjects = [subjects[i] for i in test_idx]
                    eligible, beta_train = [], {}
                    for bi, beta in enumerate(BETAS):
                        vals = metrics[beta]
                        ix = [groups[policy][s] for s in train_subjects]
                        gate = {m: wave24.paired(
                            [vals[i]['candidate'][m] for i in ix], [vals[i]['off'][m] for i in ix],
                            20263300 + pi * 1000 + fold * 100 + bi * 10 + METRICS.index(m))
                            for m in GATE_METRICS}
                        score = float(np.mean([vals[i]['candidate']['whole'] for i in ix]))
                        passes = all(gate[m]['ci95'][1] < 0 for m in GATE_METRICS)
                        beta_train[str(beta)] = {'candidateMinusOff': gate,
                                                 'trainMeanCandidateWholeMm': score,
                                                 'passesAllThreeGates': passes}
                        if passes:
                            eligible.append(beta)
                    selected = min(eligible, key=lambda b: beta_train[str(b)]['trainMeanCandidateWholeMm']) if eligible else None
                    chosen = str(selected) if selected is not None else 'off'
                    for subject in test_subjects:
                        oof_beta[subject] = chosen
                    fold_rows.append({'fold': fold, 'eligibleBetas': eligible, 'selectedBeta': chosen,
                                      'training': beta_train})
                selected_metrics = {}
                for mi, metric in enumerate(METRICS):
                    cv, ov = [], []
                    for subject in subjects:
                        row_id = groups[policy][subject]
                        selected = oof_beta[subject]
                        if selected == 'off':
                            cv.append(metrics[0.0][row_id]['off'][metric])
                        else:
                            cv.append(metrics[float(selected)][row_id]['candidate'][metric])
                        ov.append(metrics[0.0][row_id]['off'][metric])
                    selected_metrics[metric] = wave24.paired(cv, ov, 20263400 + pi * 100 + mi)
                counts = {str(beta): sum(v == str(beta) for v in oof_beta.values()) for beta in BETAS}
                counts['off'] = sum(v == 'off' for v in oof_beta.values())
                modal_order = [*map(str, BETAS), 'off']
                modal = max(modal_order, key=lambda x: (counts[x], -modal_order.index(x)))
                item.update({'folds': fold_rows, 'oofSelectedPolicy': selected_metrics,
                             'oofBetaCounts': counts, 'modalBetaFrozenForRdf11': modal})
            else:
                # RDF-11 only receives the mode chosen inside RDF-232 for this policy.
                train_item = results['rdf232']['perPolicy'][policy]
                selected = train_item['modalBetaFrozenForRdf11']
                item['frozenRdf232Beta'] = selected
                if selected == 'off':
                    item['lockedFrozenCandidateMinusOff'] = {m: wave24.paired(
                        [metrics[0.0][groups[policy][s]]['off'][m] for s in subjects],
                        [metrics[0.0][groups[policy][s]]['off'][m] for s in subjects],
                        20263500 + pi * 100 + mi) for mi, m in enumerate(METRICS)}
                else:
                    vals = metrics[float(selected)]
                    item['lockedFrozenCandidateMinusOff'] = {m: wave24.paired(
                        [vals[groups[policy][s]]['candidate'][m] for s in subjects],
                        [vals[groups[policy][s]]['off'][m] for s in subjects],
                        20263500 + pi * 100 + mi) for mi, m in enumerate(METRICS)}
            cohort_result['perPolicy'][policy] = item
        results[dest] = cohort_result

    external = json.loads((OUT / 'agent2_wave24_temporal_sweep_eye_fallback_result.json').read_text())['external3dwfFixedFiveView']
    result = {'experiment': 'agent2_wave29_nested_temporal_fallback_shrinkage',
              'protocol': 'evaluate Wave18 interpolation beta in {0,.25,.5,.75,1} for iris distance from bilateral current estimate toward larger-aperture-eye estimate; five subject GroupKFold folds independently select beta for each frozen temporal policy using train-only paired whole/nose/exact-scan upper-CI<0 gates; fallback is perspective-off when no beta passes; modal beta frozen per policy and evaluated once on RDF11; three independent random-frame draws averaged only for Wave28 comparator, but each random seed is calibrated separately; B0-relative topology guard and 10000 paired subject bootstrap',
              'betas': list(BETAS), 'policies': list(POLICIES), 'metrics': list(METRICS),
              'bootstrapResamples': 10000, **results, 'external3dwfFixedFiveWave24': external,
              'external3dwfUsedForSelection': False, 'fusionReplayMaxAbsParityByPolicy': parity,
              'topology': topology, 'finalFlips': flips, 'gpuName': torch.cuda.get_device_name(0),
              'fusionTiming': timing, 'runtimeSec': time.time() - started,
              'scopeCaveat': 'synthetic resampling of fixed source photos; not captured phone video',
              'researchOnly': True}
    path = OUT / 'agent2_wave29_nested_fallback_shrinkage_result.json'
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
