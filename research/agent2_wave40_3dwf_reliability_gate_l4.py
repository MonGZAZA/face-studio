"""Frozen RDF-232 reliability gate evaluated zero-shot on evaluation-only 3DWF."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer'
sys.path.insert(0, str(ROOT / 'research'))
sys.path.insert(0, str(ROOT / 'scripts/agent2_colab'))
import agent2_wave17_bilateral_iris_l4 as wave17
import agent2_wave24_temporal_sweep_eye_fallback_l4 as wave24
import agent2_wave39_oof_reliability_gate_l4 as wave39
import score_3dwf_l4 as scorer


def paired(a: np.ndarray, b: np.ndarray, seed: int) -> dict:
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(delta), size=(10_000, len(delta)))
    ci = np.quantile(delta[draws].mean(axis=1), (.025, .975))
    return {'meanCandidateMinusBaseline': float(delta.mean()), 'ci95': [float(v) for v in ci],
            'subjects': len(delta), 'bootstrapResamples': 10_000}


def main() -> None:
    started = time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Wave40 requires Colab NVIDIA L4')

    # Rebuild the frozen condition-policy gate from RDF-232 only.
    rows = json.loads((OUT / 'agent2_wave29_temporal_fallback_inputs.json').read_text())
    payload = np.memmap(OUT / 'agent2_wave29_temporal_fallback_inputs.f32', mode='r', dtype='<f4')
    pred = np.memmap(OUT / 'agent2_wave29_fallback_shrinkage_fused.f32', mode='r', dtype='<f4',
                     shape=(len(rows), 6, 468, 3))
    infos = wave17.load_cohorts()
    pair = np.stack((pred[:, 0], pred[:, -1]), axis=1).copy()
    safe, topology = wave24.guard(pair, rows, infos)
    if sum(sum(v['retainedFlips'].values()) for v in topology.values()) != 0:
        raise RuntimeError('RDF topology guard retained flips')
    metrics = wave24.metrics_for('rdf232', rows, safe, infos)
    index = {r['subject']: i for i, r in enumerate(rows)
             if r['cohort'] == 'rdf232' and r['policy'] == 'cond'}
    subjects = sorted(index)
    train_ix = np.asarray([index[s] for s in subjects])
    target = np.asarray([[metrics[i]['candidate'][m] - metrics[i]['off'][m]
                          for m in wave39.METRICS] for i in train_ix])
    features = np.asarray([wave39.row_features(rows[i], payload, safe[i]) for i in train_ix])
    alpha = wave39.fit_alpha(features, target, np.asarray(subjects))
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(features, target)

    # Build and replay 3DWF fixed-five inputs without using any target labels.
    ext = infos['3dwf']
    ext_rows, blocks, cursor = [], [], 0
    for i, sid in enumerate(ext['identity']):
        view = np.asarray(ext['raw'][i], dtype='<f4')
        blocks.append(view.tobytes())
        ext_rows.append({'cohort': '3dwf', 'subject': str(sid), 'policy': 'fixed5',
                         'offsetBytes': cursor, 'nViews': len(view), 'landmarkCount': view.shape[1],
                         'sizes': np.asarray(ext['sizes'][i], int).tolist()})
        cursor += view.nbytes
    ext_bytes = b''.join(blocks)
    ext_payload = np.frombuffer(ext_bytes, dtype='<f4')
    metadata = OUT / 'agent2_wave40_3dwf_rows.json'
    input_path = OUT / 'agent2_wave40_3dwf_inputs.f32'
    output_path = OUT / 'agent2_wave40_pairs.f32'
    metadata.write_text(json.dumps(ext_rows), encoding='utf-8')
    input_path.write_bytes(ext_bytes)
    runner = OUT / 'agent2_wave40_fuse.mjs'
    runner.write_text("""import{createServer}from'vite';import{readFile,writeFile}from'node:fs/promises';const rows=JSON.parse(await readFile(process.argv[2],'utf8')),src=await readFile(process.argv[3]),s=await createServer({configFile:false,root:process.cwd(),server:{middlewareMode:true},appType:'custom',logLevel:'error'});try{const{fuseShape,distanceFromIris}=await s.ssrLoadModule('/src/reconstruct/fusion.ts');const all=[];for(const r of rows){const views=[];for(let v=0;v<r.nViews;v++){const n=r.landmarkCount*3,o=r.offsetBytes+v*n*4;views.push({landmarks:new Float32Array(src.buffer,src.byteOffset+o,n).slice(),width:r.sizes[v][0],height:r.sizes[v][1],weight:1})}const off=fuseShape(views,{perspective:false}).positions;const lifted=views.map(x=>{const cur=distanceFromIris(x.landmarks,x.width,x.height);if(cur===null)return x;const ds=[];for(const c of [468,473]){const d=(a,b)=>Math.hypot((x.landmarks[a*3]-x.landmarks[b*3])*x.width,(x.landmarks[a*3+1]-x.landmarks[b*3+1])*x.height);ds.push(Math.max(d(c+1,c+3),d(c+2,c+4)))}const mean=(ds[0]+ds[1])/2,per=ds.map(d=>cur*mean/d),ap=[Math.abs(x.landmarks[478]-x.landmarks[436]),Math.abs(x.landmarks[1159]-x.landmarks[1123])],eye=ap[1]>ap[0]?1:0;return{...x,distanceCm:2*per[eye]}});const cand=fuseShape(lifted,{perspective:true}).positions;all.push(Buffer.from(Float32Array.from(off).buffer),Buffer.from(Float32Array.from(cand).buffer))}await writeFile(process.argv[4],Buffer.concat(all))}finally{await s.close()}""", encoding='utf-8')
    subprocess.run(['node', str(runner), str(metadata), str(input_path), str(output_path)], cwd=ROOT, check=True)
    predictions = np.memmap(output_path, mode='r', dtype='<f4', shape=(len(ext_rows), 2, 468, 3))
    predictions = np.asarray(predictions).copy()
    ext_features = np.asarray([wave39.row_features(row, ext_payload, predictions[i])
                               for i, row in enumerate(ext_rows)])
    selected = np.mean(model.predict(ext_features), axis=1) < 0.0
    guarded, topo = wave24.guard(predictions, ext_rows, infos)
    if any(topo['3dwf']['retainedFlips'].values()):
        raise RuntimeError('3DWF final mesh has topology flips')

    baseline, candidate = ext['b0'], guarded[:, 1]
    gated = np.where(selected[:, None, None], candidate, guarded[:, 0])
    summary, detail = scorer.summarize_surface(
        {'B0': baseline, 'alwaysOn': candidate, 'gate': gated}, ext['manifest']['rows'], ext['faces'])
    scores = {name: np.asarray([row['models'][name]['meanSymmetricChamferPercentIod'] for row in detail])
              for name in ('B0', 'alwaysOn', 'gate')}
    result = {
        'experiment': 'agent2_wave40_frozen_rdf232_gate_3dwf_transfer',
        'protocol': 'fit condition-policy scaler and Ridge on RDF-232 only with inner subject-group alpha selection; freeze before zero-shot 3DWF evaluation; paired subject bootstrap',
        'trainingSubjects': len(subjects), 'lockedExternalSubjects': len(ext_rows),
        'frozenRidgeAlpha': alpha, 'candidateSelectedCount': int(selected.sum()),
        'candidateSelectedFraction': float(selected.mean()), 'surfaceSummary': summary,
        'gateVsB0': paired(scores['gate'], scores['B0'], 204040),
        'gateVsAlwaysOn': paired(scores['gate'], scores['alwaysOn'], 204041),
        'topology': topo['3dwf'], 'gpuName': torch.cuda.get_device_name(0),
        'runtimeSec': round(time.time() - started, 3), 'evaluationOnly': True, 'researchOnly': True,
        'scopeCaveat': '3DWF scores and subjects do not fit the gate. Metric is auxiliary symmetric Chamfer percent IOD, not exact registered 5023-vertex scan distance or clinical validation.'}
    (OUT / 'agent2_wave40_3dwf_reliability_gate_result.json').write_text(
        json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
