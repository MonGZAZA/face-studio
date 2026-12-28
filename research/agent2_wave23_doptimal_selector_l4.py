"""Compare D-optimal, quality-weighted, geometric, random, and full-five policies."""
from __future__ import annotations

import itertools
import hashlib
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


def select_quality_subset(views: np.ndarray, k: int) -> tuple[tuple[int, ...], float]:
    rays, qualities = [], []
    for lm in views:
        span = max(abs(float(lm[263, 0] - lm[33, 0])), 1e-5)
        yaw = np.clip((float(lm[1, 0]) - (float(lm[33, 0]) + float(lm[263, 0])) * .5) / span * 105., -75., 75.)
        rad = np.deg2rad(yaw)
        rays.append(np.asarray([np.sin(rad), 0., np.cos(rad)], np.float64))
        a = (abs(float(lm[159, 1] - lm[145, 1])), abs(float(lm[386, 1] - lm[374, 1])))
        openness = min(1., max(a) / .035)
        agreement = min(a) / max(max(a), 1e-6)
        qualities.append(float(np.clip(.2 + .8 * openness * (.5 + .5 * agreement), .05, 1.)))
    scored = []
    for combo in itertools.combinations(range(len(views)), k):
        info = np.eye(3, dtype=np.float64) * .12
        for i in combo:
            info += qualities[i] * (np.eye(3) - np.outer(rays[i], rays[i]))
        sign, logdet = np.linalg.slogdet(info)
        objective = (logdet if sign > 0 else -1e9) + sum(np.log(max(qualities[i], .03)) for i in combo)
        eig = np.linalg.eigvalsh(info)
        cond = float(eig[-1] / max(eig[0], 1e-9))
        scored.append((-float(objective), combo, cond))
    _, combo, cond = min(scored, key=lambda x: (x[0], x[1]))
    return combo, cond


def select_doptimal_subset(views: np.ndarray, k: int) -> tuple[tuple[int, ...], float]:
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
            info += np.eye(3) - np.outer(rays[i], rays[i])
        sign, logdet = np.linalg.slogdet(info)
        eig = np.linalg.eigvalsh(info)
        cond = float(eig[-1] / max(eig[0], 1e-9))
        scored.append((-(logdet if sign > 0 else -1e9), combo, cond))
    _, combo, cond = min(scored, key=lambda x: (x[0], x[1]))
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
            views, sizes = cohort['raw'][i], cohort['sizes'][i]
            for k in (3, 4):
                combo, cond = select_condition_subset(views, k)
                quality_combo, quality_cond = select_quality_subset(views, k)
                dopt_combo, dopt_cond = select_doptimal_subset(views, k)
                combos = list(itertools.combinations(range(len(views)), k))
                seed = int.from_bytes(hashlib.sha256(f'{short}:{sid}:{k}:wave23'.encode()).digest()[:8], 'little')
                random_combo = combos[int(np.random.default_rng(seed).integers(0, len(combos)))]
                for tag, selected, kind in ((f'condition_k{k}', combo, 'condition_selector'),
                                            (f'quality_k{k}', quality_combo, 'quality_condition_selector'),
                                            (f'doptimal_k{k}', dopt_combo, 'doptimal_selector'),
                                            (f'random_k{k}', random_combo, 'random_selector')):
                    wave14.append_record(specs, short, str(sid), tag, kind, k, None,
                                         views[list(selected)].copy(), sizes[list(selected)])
                    specs[-1]['selectedViewIndices'] = list(selected)
                    specs[-1]['conditionNumber'] = (quality_cond if tag.startswith('quality_') else
                        dopt_cond if tag.startswith('doptimal_') else select_condition_subset(views[list(selected)], k)[1])
            selected = tuple(range(len(views)))
            wave14.append_record(specs, short, str(sid), 'full_k5', 'full_reference', len(views), None,
                                 views.copy(), sizes.copy())
            specs[-1]['selectedViewIndices'] = list(selected)
            specs[-1]['conditionNumber'] = select_condition_subset(views, len(views))[1]
    payload = OUT / 'agent2_wave23_quality_condition_inputs.f32'
    meta = OUT / 'agent2_wave23_quality_condition_inputs.json'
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
    runner = OUT / 'agent2_wave23_doptimal_runner.mjs'
    out = OUT / 'agent2_wave23_doptimal_fused.f32'
    timing_path = OUT / 'agent2_wave23_doptimal_timing.json'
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
    metric_keys = (('wholeOff','wholeHalf','whole'), ('noseOff','noseHalf','nose'),
                   ('refOff','refHalf','refRatioApe'), ('baryOff','baryHalf','baryRefApe'))
    for k in (3, 4):
        policy_rows = {}
        for tag in (f'condition_k{k}', f'quality_k{k}', f'doptimal_k{k}', f'random_k{k}', 'full_k5'):
            by_subject = {rows[i]['subject']: i for i in indexes if rows[i]['tag'] == tag}
            ordered = sorted(by_subject)
            report = {'meanConditionNumber': float(np.mean([rows[by_subject[s]]['conditionNumber'] for s in ordered])),
                      'selectedViewIndices': {s: rows[by_subject[s]]['selectedViewIndices'] for s in ordered}}
            for off_key, half_key, name in metric_keys:
                report[name] = paired([metrics[by_subject[s]][half_key] for s in ordered],
                                      [metrics[by_subject[s]][off_key] for s in ordered],
                                      20262100 + k * 100 + len(report))
            report['exactScanMm'] = paired([scans[by_subject[s]]['half'] for s in ordered],
                                           [scans[by_subject[s]]['off'] for s in ordered], 20262200 + k)
            report['meanCandidateTgtRatio'] = float(np.mean([metrics[by_subject[s]]['halfRatio'] for s in ordered]))
            report['meanBaselineTgtRatio'] = float(np.mean([metrics[by_subject[s]]['offRatio'] for s in ordered]))
            policy_rows[tag] = (by_subject, ordered, report)
        condition, quality, dopt = (policy_rows[f'condition_k{k}'], policy_rows[f'quality_k{k}'],
                                    policy_rows[f'doptimal_k{k}'])
        random, full = policy_rows[f'random_k{k}'], policy_rows['full_k5']
        for label, first, other in (('conditionMinusRandom', condition, random),
                                    ('qualityMinusRandom', quality, random),
                                    ('qualityMinusCondition', quality, condition),
                                    ('qualityMinusFull5', quality, full),
                                    ('doptimalMinusRandom', dopt, random),
                                    ('doptimalMinusCondition', dopt, condition),
                                    ('doptimalMinusQuality', dopt, quality),
                                    ('doptimalMinusFull5', dopt, full)):
            compare = {}
            for key, _, metric_name in metric_keys:
                half_key = key.replace('Off','Half')
                compare[metric_name] = paired([metrics[first[0][s]][half_key] for s in first[1]],
                    [metrics[other[0][s]][half_key] for s in first[1]], 20262300 + k * 10 + len(compare))
            compare['candidateTgtRatio'] = paired([metrics[first[0][s]]['halfRatio'] for s in first[1]],
                [metrics[other[0][s]]['halfRatio'] for s in first[1]], 20262400 + k)
            compare['exactScanMm'] = paired([scans[first[0][s]]['half'] for s in first[1]],
                [scans[other[0][s]]['half'] for s in first[1]], 20262500 + k)
            first[2][label] = compare
        out[f'views{k}'] = {tag: item[2] for tag, item in policy_rows.items()}
    return out


def summarize_external_direct(rows, safe, info):
    ix = [i for i, r in enumerate(rows) if r['cohort'] == '3dwf']
    models = {'B0': info['b0']}
    methods = ('condition_k3','quality_k3','doptimal_k3','random_k3','condition_k4','quality_k4','doptimal_k4','random_k4','full_k5')
    for tag in methods:
        js = [i for i in ix if rows[i]['tag'] == tag]
        js.sort(key=lambda j: info['identity'].tolist().index(rows[j]['subject']))
        if len(js) != len(info['identity']):
            raise RuntimeError(f'3DWF {tag} count {len(js)} does not match subjects')
        models[tag] = safe[js, 1]
    summary, subjects = wave14.external_score.summarize_surface(models, info['manifest']['rows'], info['faces'])
    by_id = {str(r['identity']): r['models'] for r in subjects}
    out = {}
    for k in (3,4):
        cond, quality, dopt, rand = f'condition_k{k}', f'quality_k{k}', f'doptimal_k{k}', f'random_k{k}'
        out[f'views{k}'] = {
            'conditionVsB0': summary[cond], 'qualityVsB0': summary[quality], 'doptimalVsB0': summary[dopt], 'randomVsB0': summary[rand], 'full5VsB0': summary['full_k5'],
            'conditionMinusRandom': paired([by_id[str(s)][cond]['meanSymmetricChamferPercentIod'] for s in info['identity']],
                [by_id[str(s)][rand]['meanSymmetricChamferPercentIod'] for s in info['identity']], 20262600+k),
            'qualityMinusRandom': paired([by_id[str(s)][quality]['meanSymmetricChamferPercentIod'] for s in info['identity']],
                [by_id[str(s)][rand]['meanSymmetricChamferPercentIod'] for s in info['identity']], 20262650+k),
            'qualityMinusCondition': paired([by_id[str(s)][quality]['meanSymmetricChamferPercentIod'] for s in info['identity']],
                [by_id[str(s)][cond]['meanSymmetricChamferPercentIod'] for s in info['identity']], 20262675+k),
            'qualityMinusFull5': paired([by_id[str(s)][quality]['meanSymmetricChamferPercentIod'] for s in info['identity']],
                [by_id[str(s)]['full_k5']['meanSymmetricChamferPercentIod'] for s in info['identity']], 20262690+k),
            'doptimalMinusRandom': paired([by_id[str(s)][dopt]['meanSymmetricChamferPercentIod'] for s in info['identity']],
                [by_id[str(s)][rand]['meanSymmetricChamferPercentIod'] for s in info['identity']], 20262710+k),
            'doptimalMinusCondition': paired([by_id[str(s)][dopt]['meanSymmetricChamferPercentIod'] for s in info['identity']],
                [by_id[str(s)][cond]['meanSymmetricChamferPercentIod'] for s in info['identity']], 20262720+k),
            'doptimalMinusQuality': paired([by_id[str(s)][dopt]['meanSymmetricChamferPercentIod'] for s in info['identity']],
                [by_id[str(s)][quality]['meanSymmetricChamferPercentIod'] for s in info['identity']], 20262730+k),
            'doptimalMinusFull5': paired([by_id[str(s)][dopt]['meanSymmetricChamferPercentIod'] for s in info['identity']],
                [by_id[str(s)]['full_k5']['meanSymmetricChamferPercentIod'] for s in info['identity']], 20262740+k),
            'conditionMinusFull5': paired([by_id[str(s)][cond]['meanSymmetricChamferPercentIod'] for s in info['identity']],
                [by_id[str(s)]['full_k5']['meanSymmetricChamferPercentIod'] for s in info['identity']], 20262700+k)}
    return out


def main():
    start = time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Wave 23 requires Colab NVIDIA L4')
    info = wave14.load_sources()[1]
    payload, meta, rows = stage_selected(info)
    fused, timing = run_fusion(payload, meta, rows)
    safe, topology = wave14.guard_predictions(fused, rows, info)
    rdf232 = summarize_rdf('rdf232', rows, safe, info['rdf232'])
    rdf11 = summarize_rdf('rdf11', rows, safe, info['rdf11'])
    ext_ix = [i for i, r in enumerate(rows) if r['cohort'] == '3dwf']
    external = summarize_external_direct(rows, safe, info['3dwf'])
    result = {'experiment':'agent2_wave23_doptimal_selector_with_wave18_fallback',
      'protocol':'five uncalibrated RGB landmark views; compare unweighted D-optimal, quality-weighted D-optimal, geometry condition, deterministic random same-size subsets, and full-five; fixed Wave18 beta=1 larger-aperture-eye correction; no target labels/camera IDs/calibration in selection; matched off/candidate; RDF11 and 3DWF evaluation-only; 10000 paired subject bootstrap; B0 topology guard',
      'qualityProxy':'q=clip(.2+.8*min(1,max(eyeApertures)/.035)*(.5+.5*min/max),.05,1); information uses q*(I-r*rT); maximize logdet plus sum(log(q)); exploratory uncalibrated landmark proxy, not a trained detector confidence',
      'selector':'unweighted D-optimal argmax over subsets of logdet(.12*I + sum(I-r*rT)); compared with quality-weighted D-optimal, geometric condition, deterministic random, full-five',
      'rows':len(rows),'meanConditionNumberByPolicy':{tag:float(np.mean([r['conditionNumber'] for r in rows if r['tag']==tag])) for tag in ('condition_k3','quality_k3','doptimal_k3','random_k3','condition_k4','quality_k4','doptimal_k4','random_k4','full_k5')},
      'rdf232':rdf232,'lockedRdf11':rdf11,'external3dwf':external,'topology':topology,
      'timing':timing,'gpuName':torch.cuda.get_device_name(0),'runtimeSec':time.time()-start}
    path=OUT/'agent2_wave23_doptimal_selector_result.json'
    path.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    main()




