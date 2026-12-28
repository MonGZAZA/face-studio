"""Condition-number view selection with Wave 18's eye fallback on Colab L4."""
from __future__ import annotations

import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer'
sys.path.insert(0, str(ROOT / 'research'))
import agent2_wave14_viewcount_quality_l4 as wave14

NBOOT = 10000


def select_condition_subset(views: np.ndarray, k: int) -> tuple[tuple[int, ...], float]:
    rays = []
    for lm in views:
        span = max(abs(float(lm[263, 0] - lm[33, 0])), 1e-5)
        yaw = np.clip((float(lm[1, 0]) - (float(lm[33, 0]) + float(lm[263, 0])) * .5) / span * 105., -75., 75.)
        rad = np.deg2rad(yaw)
        rays.append(np.asarray([np.sin(rad), 0., np.cos(rad)], np.float64))
    scored = []
    for combo in itertools.combinations(range(len(views)), k):
        info = np.eye(3, dtype=np.float64) * .12
        for i in combo:
            ray = rays[i]
            info += np.eye(3) - np.outer(ray, ray)
        eig = np.linalg.eigvalsh(info)
        cond = float(eig[-1] / max(eig[0], 1e-9))
        scored.append((cond, combo))
    cond, combo = min(scored, key=lambda x: (x[0], x[1]))
    return combo, cond


def paired(candidate, baseline, seed):
    d = np.asarray(candidate, np.float64) - np.asarray(baseline, np.float64)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(d), (NBOOT, len(d)))
    ci = np.quantile(d[ix].mean(axis=1), (.025, .975))
    return {'meanCandidateMinusBaseline': float(d.mean()), 'ci95': [float(x) for x in ci],
            'subjects': len(d), 'bootstrapResamples': NBOOT}


def stage_selected(info):
    specs = []
    for short, cohort in info.items():
        if short not in ('rdf232', 'rdf11', '3dwf'):
            continue
        for i, sid in enumerate(cohort['identity']):
            if short == '3dwf':
                views, sizes = cohort['raw'][i], cohort['sizes'][i]
            else:
                views, sizes = cohort['raw'][i], cohort['sizes'][i]
            for k in (3, 4):
                combo, cond = select_condition_subset(views, k)
                tag = f'condition_k{k}'
                wave14.append_record(specs, short, str(sid), tag, 'condition_selector', k, None,
                                     views[list(combo)].copy(), sizes[list(combo)])
                specs[-1]['selectedViewIndices'] = list(combo)
                specs[-1]['conditionNumber'] = cond
    payload = OUT / 'agent2_wave20_condition_selector_inputs.f32'
    meta = OUT / 'agent2_wave20_condition_selector_inputs.json'
    chunks, rows, cursor = [], [], 0
    for item in specs:
        block = item.pop('landmarks')
        rows.append({**item, 'offsetBytes': cursor})
        chunks.append(block)
        cursor += len(block)
    payload.write_bytes(b''.join(chunks))
    meta.write_text(json.dumps(rows, separators=(',', ':')))
    return payload, meta, rows


def run_fusion(payload, meta, rows):
    runner = OUT / 'agent2_wave20_condition_selector_runner.mjs'
    out = OUT / 'agent2_wave20_condition_selector_fused.f32'
    timing_path = OUT / 'agent2_wave20_condition_selector_timing.json'
    runner.write_text(r'''import{createServer}from'vite';import{readFile,writeFile}from'node:fs/promises';import{performance}from'node:perf_hooks';const rows=JSON.parse(await readFile(process.argv[2],'utf8')),src=await readFile(process.argv[3]);const server=await createServer({configFile:false,root:process.cwd(),server:{middlewareMode:true},appType:'custom',logLevel:'error'});try{const{fuseShape,distanceFromIris}=await server.ssrLoadModule('/src/reconstruct/fusion.ts');const blocks=[],times=[];let total=0;for(const r of rows){const views=[];for(let v=0;v<r.viewCount;v++){const n=478*3,off=r.offsetBytes+v*n*4;views.push({landmarks:new Float32Array(src.buffer,src.byteOffset+off,n).slice(),width:r.sizes[v][0],height:r.sizes[v][1],weight:1})}const t=performance.now();const off=fuseShape(views,{perspective:false}).positions;const lifted=views.map(x=>{const current=distanceFromIris(x.landmarks,x.width,x.height);if(current===null)return x;const dias=[];for(const c of [468,473]){const dist=(a,b)=>Math.hypot((x.landmarks[a*3]-x.landmarks[b*3])*x.width,(x.landmarks[a*3+1]-x.landmarks[b*3+1])*x.height);const d=Math.max(dist(c+1,c+3),dist(c+2,c+4));if(Number.isFinite(d)&&d>1)dias.push(d)}if(!dias.length)return x;const mean=dias.reduce((a,b)=>a+b,0)/dias.length;const eyeDistance=dias.map(d=>current*mean/d);const aperture=[Math.abs(x.landmarks[478]-x.landmarks[436]),Math.abs(x.landmarks[1159]-x.landmarks[1123])];const selected=aperture[1]>aperture[0]?1:0;return{...x,distanceCm:2*eyeDistance[selected]}});const candidate=fuseShape(lifted,{perspective:true}).positions;times.push(performance.now()-t);for(const p of [off,candidate]){blocks.push(Buffer.from(Float32Array.from(p).buffer));total+=468*3*4}}await writeFile(process.argv[4],Buffer.concat(blocks,total));times.sort((a,b)=>a-b);await writeFile(process.argv[5],JSON.stringify({rows:rows.length,p50Ms:times[Math.floor(times.length*.5)],p95Ms:times[Math.floor(times.length*.95)],maxMs:times.at(-1)}))}finally{await server.close()}''')
    subprocess.run(['node', str(runner), str(meta), str(payload), str(out), str(timing_path)], cwd=ROOT, check=True)
    expected = len(rows) * 2 * 468 * 3 * 4
    if out.stat().st_size != expected:
        raise RuntimeError(f'fused output size {out.stat().st_size} != {expected}')
    pred = np.memmap(out, mode='r', dtype='<f4', shape=(len(rows), 2, 468, 3))
    return np.asarray(pred).copy(), json.loads(timing_path.read_text())


def summarize_rdf(short, rows, safe, info):
    indexes = [i for i, r in enumerate(rows) if r['cohort'] == short]
    metrics = wave14.metric_vectors(short, indexes, rows, safe, info)
    scans = wave14.score_scan(short, indexes, rows, safe, info)
    out = {}
    for k in (3, 4):
        js = [i for i in indexes if rows[i]['viewCount'] == k]
        by_subject = {}
        for i in js:
            by_subject[rows[i]['subject']] = i
        ordered = sorted(by_subject)
        report = {}
        for off_key, half_key, name in (
            ('wholeOff', 'wholeHalf', 'whole'), ('noseOff', 'noseHalf', 'nose'),
            ('refOff', 'refHalf', 'refRatioApe'), ('baryOff', 'baryHalf', 'baryRefApe')):
            report[name] = paired([metrics[by_subject[s]][half_key] for s in ordered],
                                  [metrics[by_subject[s]][off_key] for s in ordered],
                                  20262000 + k * 20 + len(report))
        report['exactScanMm'] = paired([scans[by_subject[s]]['half'] for s in ordered],
                                       [scans[by_subject[s]]['off'] for s in ordered],
                                       20262100 + k)
        report['meanCandidateTgtRatio'] = float(np.mean([metrics[by_subject[s]]['halfRatio'] for s in ordered]))
        report['meanBaselineTgtRatio'] = float(np.mean([metrics[by_subject[s]]['offRatio'] for s in ordered]))
        report['meanConditionNumber'] = float(np.mean([rows[by_subject[s]]['conditionNumber'] for s in ordered]))
        report['selectedViewIndices'] = {s: rows[by_subject[s]]['selectedViewIndices'] for s in ordered}
        out[f'views{k}'] = report
    return out


def main():
    start = time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Wave 20 requires Colab NVIDIA L4')
    info = wave14.load_sources()[1]
    payload, meta, rows = stage_selected(info)
    fused, timing = run_fusion(payload, meta, rows)
    safe, topology = wave14.guard_predictions(fused, rows, info)
    rdf232 = summarize_rdf('rdf232', rows, safe, info['rdf232'])
    rdf11 = summarize_rdf('rdf11', rows, safe, info['rdf11'])
    ext_ix = [i for i, r in enumerate(rows) if r['cohort'] == '3dwf']
    external = wave14.summarize_external(ext_ix, rows, safe, info['3dwf'])
    result = {'experiment':'agent2_wave20_condition_number_view_selection_with_wave18_eye_fallback',
      'protocol':'five uncalibrated RGB landmark views; choose 3 or 4 views by minimum condition number of regularized ray information matrix derived only from landmarks; fixed selector and Wave18 beta=1 larger-eyelid-aperture eye distance; off and candidate fused from identical selected views; subject bootstrap 10000; RDF11 and 3DWF evaluation-only; cached B0 topology guard',
      'selector':'argmin over all k-subsets of cond(.12*I + sum(I-r*rT)); yaw proxy from nose and eye-corner landmarks; no target labels, camera IDs, or calibration',
      'rows':len(rows),'meanConditionNumberByViewCount':{f'views{k}':float(np.mean([r['conditionNumber'] for r in rows if r['viewCount']==k])) for k in (3,4)},
      'rdf232':rdf232,'lockedRdf11':rdf11,'external3dwf':external,'topology':topology,
      'timing':timing,'gpuName':torch.cuda.get_device_name(0),'runtimeSec':time.time()-start}
    path=OUT/'agent2_wave20_condition_selector_result.json'
    path.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    main()

