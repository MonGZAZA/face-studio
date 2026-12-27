"""Evaluate fixed one-pass perspective correction across view counts and input quality."""
from __future__ import annotations

import hashlib
import itertools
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
from cgf_net import closest_point_on_scan_gpu, local_jacobian_topology_guard
import score_3dwf_l4 as external_score

NBOOT = 10000
ANCHORS = np.asarray((129, 358, 133, 362), np.int64)


def ratio(p):
    return np.linalg.norm(p[..., 0, :] - p[..., 1, :], axis=-1) / np.linalg.norm(p[..., 2, :] - p[..., 3, :], axis=-1)


def paired_delta(candidate, baseline, seed):
    d = np.asarray(candidate, np.float64) - np.asarray(baseline, np.float64)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(d), size=(NBOOT, len(d)))
    ci = np.quantile(d[ix].mean(axis=1), (.025, .975))
    return {'meanCandidateMinusBaseline': float(d.mean()), 'ci95': [float(x) for x in ci],
            'subjects': int(len(d)), 'bootstrapResamples': NBOOT}


def stable_seed(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'little')


def load_sources():
    specs = []
    geo = np.load(ROOT / 'research-data/cgf-geometric-cache.npz', allow_pickle=False)
    scan = np.load(ROOT / 'artifacts/v9_campaign/rdf_5023_scan_cache.npz', allow_pickle=False)
    cohort_info = {}
    for key, short, id_key, data_name, fuse_name, target_key, subjects_key, refs_key, scan_key, scan_ids_key in (
        ('RDF-232', 'rdf232', 'tr_b_subject', 'agent2_wave1_flip_tta_rdf232_landmarks.npz',
         'agent2_wave1_flip_tta_rdf232_fuseshape.npz', 'tr_b_target', 'tr_b_subject', 'tr_b_ref_ratio', 'tr_verts', 'tr_sids'),
        ('RDF-11', 'rdf11', 'va_b_subject', 'agent2_wave1_flip_tta_rdf11_landmarks.npz',
         'agent2_wave1_flip_tta_rdf11_fuseshape.npz', 'va_b_target', 'va_b_subject', 'va_b_ref_ratio', 'va_verts', 'va_sids')):
        data = np.load(OUT / data_name, allow_pickle=False)
        fuse_cache = np.load(OUT / fuse_name, allow_pickle=False)
        subject_ids = geo[subjects_key].astype(int)
        b0map = {int(str(s).rsplit('_', 1)[1]): fuse_cache['raw_b0'][i] for i, s in enumerate(fuse_cache['identity'])}
        lmmap = {str(s): i for i, s in enumerate(data['identity'].astype(str))}
        ordered_identity = np.asarray([f'{short}_{int(s):03d}' for s in subject_ids])
        landmark_order = [lmmap[s] for s in ordered_identity]
        cohort_info[short] = {'name': key, 'subjectIds': subject_ids, 'target': geo[target_key],
            'refs': geo[refs_key], 'b0': np.stack([b0map[int(s)] for s in subject_ids]),
            'faces': fuse_cache['triangles'], 'region': geo['region_labels'], 'adj': geo['adj_1ring'],
            'scanVerts': scan[scan_key], 'scanFaces': scan['faces'],
            'scanMap': {int(s): i for i, s in enumerate(scan[scan_ids_key].astype(int))}, 'scanCacheKey': scan_key,
            'landmarkRows': lmmap, 'raw': data['raw_l4'][landmark_order], 'sizes': data['view_sizes'][landmark_order], 'identity': ordered_identity}

    data = np.load(OUT / 'agent2_wave1_flip_tta_3dwf_landmarks.npz', allow_pickle=False)
    cache = np.load(OUT / 'agent2_wave1_flip_tta_3dwf_fuseshape.npz', allow_pickle=False)
    if not np.array_equal(data['identity'].astype(str), cache['identity'].astype(str)):
        raise RuntimeError('3DWF landmark and fusion identities do not align')
    manifest = json.loads((external_score.DATA / 'five_view_auxiliary_manifest.json').read_text())
    if manifest.get('evaluationOnly') is not True:
        raise RuntimeError('3DWF must remain evaluation-only')
    ids = data['identity'].astype(str)
    cohort_info['3dwf'] = {'name': '3DWF', 'identity': ids, 'raw': data['raw_l4'], 'sizes': data['view_sizes'],
        'b0': cache['raw_b0'], 'faces': cache['triangles'], 'adj': geo['adj_1ring'],
        'manifest': manifest, 'surfaceCache': cache}

    subsets = [(k, combo) for k in (2, 3, 4, 5) for combo in itertools.combinations(range(5), k)]
    for short, info in cohort_info.items():
        raw, sizes = info['raw'], info['sizes']
        for i, sid in enumerate(info['identity']):
            for combo_index, (k, combo) in enumerate(subsets):
                views = raw[i, list(combo)].copy()
                append_record(specs, short, str(sid), f'views{k}_c{combo_index:02d}',
                              'view_count', k, None, views, sizes[i, list(combo)])
            for sigma in (.5, 1., 2.):
                views = raw[i].copy()
                rng = np.random.default_rng(stable_seed(f'agent2_wave14:{short}:{sid}:{sigma}'))
                for v in range(5):
                    w, h = map(int, sizes[i, v])
                    views[v, :, 0] += (rng.standard_normal(views.shape[1]) * sigma / w).astype(np.float32)
                    views[v, :, 1] += (rng.standard_normal(views.shape[1]) * sigma / h).astype(np.float32)
                tag = f'noise{str(sigma).replace(".", "p")}px'
                append_record(specs, short, str(sid), tag, 'quality_noise', 5, sigma, views, sizes[i])
    return specs, cohort_info


def append_record(specs, cohort, sid, tag, kind, k, sigma, landmarks, sizes):
    if landmarks.shape[0] != len(sizes) or landmarks.shape[1:] != (478, 3):
        raise RuntimeError(f'landmark payload shape mismatch for {cohort}/{sid}/{tag}: {landmarks.shape}')
    specs.append({'cohort': cohort, 'subject': sid, 'tag': tag, 'kind': kind, 'viewCount': int(k),
                  'noiseSigmaPx': sigma, 'sizes': np.asarray(sizes, np.int32).tolist(),
                  'landmarks': np.asarray(landmarks, dtype='<f4').tobytes()})


def stage_payload(specs):
    payload = OUT / 'agent2_wave14_views_quality_inputs.f32'
    meta = OUT / 'agent2_wave14_views_quality_inputs.json'
    cursor = 0
    chunks, rows = [], []
    for item in specs:
        b = item.pop('landmarks')
        rows.append({**item, 'offsetBytes': cursor})
        chunks.append(b)
        cursor += len(b)
    payload.write_bytes(b''.join(chunks))
    meta.write_text(json.dumps(rows, separators=(',', ':')))
    return payload, meta, rows


def run_fusion(payload, meta, rows):
    runner = OUT / 'agent2_wave14_views_quality_runner.mjs'
    out = OUT / 'agent2_wave14_views_quality_fused.f32'
    runner.write_text(r'''import{createServer}from'vite';import{readFile,writeFile}from'node:fs/promises';import{performance}from'node:perf_hooks';const rows=JSON.parse(await readFile(process.argv[2],'utf8')),src=await readFile(process.argv[3]);const server=await createServer({configFile:false,root:process.cwd(),server:{middlewareMode:true},appType:'custom',logLevel:'error'});try{const{fuseShape,distanceFromIris}=await server.ssrLoadModule('/src/reconstruct/fusion.ts');const blocks=[];let total=0;const times=[];for(const r of rows){const views=[];for(let v=0;v<r.viewCount;v++){const n=478*3,off=r.offsetBytes+v*n*4;views.push({landmarks:new Float32Array(src.buffer,src.byteOffset+off,n).slice(),width:r.sizes[v][0],height:r.sizes[v][1],weight:1})}const t=performance.now();const b0=fuseShape(views,{perspective:false}).positions;const halfViews=views.map(x=>{const d=distanceFromIris(x.landmarks,x.width,x.height);return d===null?x:{...x,distanceCm:2*d}});const half=fuseShape(halfViews,{perspective:true}).positions;times.push(performance.now()-t);blocks.push(Buffer.from(Float32Array.from(b0).buffer),Buffer.from(Float32Array.from(half).buffer));total+=2*468*3*4}await writeFile(process.argv[4],Buffer.concat(blocks,total));await writeFile(process.argv[5],JSON.stringify({rows:rows.length,p50Ms:times.sort((a,b)=>a-b)[Math.floor(times.length*.5)],p95Ms:times.sort((a,b)=>a-b)[Math.floor(times.length*.95)]}))}finally{await server.close()}''')
    import subprocess
    subprocess.run(['node', str(runner), str(meta), str(payload), str(out), str(OUT / 'agent2_wave14_views_quality_timing.json')], cwd=ROOT, check=True)
    expected = len(rows) * 2 * 468 * 3 * 4
    if out.stat().st_size != expected:
        raise RuntimeError(f'fused binary has {out.stat().st_size} bytes, expected {expected}')
    arr = np.memmap(out, mode='r', dtype='<f4', shape=(len(rows), 2, 468, 3))
    return np.asarray(arr).copy()


def guard_predictions(fused, rows, cohort_info):
    dev = torch.device('cuda')
    guarded = np.empty_like(fused)
    stats = {}
    for short, info in cohort_info.items():
        indexes = [i for i, r in enumerate(rows) if r['cohort'] == short]
        id_to_i = {str(s): i for i, s in enumerate(info['identity'])}
        b0 = info['b0']
        faces = torch.as_tensor(info['faces'], device=dev, dtype=torch.long)
        adj = torch.as_tensor(info['adj'], device=dev, dtype=torch.float32)
        pre = {'off': 0, 'half': 0}
        retained = {'off': 0, 'half': 0}
        retention = {'off': [], 'half': []}
        for start in range(0, len(indexes), 16):
            batch = indexes[start:start + 16]
            base_np = np.stack([b0[id_to_i[rows[j]['subject']]] for j in batch])
            base = torch.as_tensor(base_np, device=dev, dtype=torch.float32)
            for m, name in enumerate(('off', 'half')):
                cand_np = fused[batch, m]
                cand = torch.as_tensor(cand_np, device=dev, dtype=torch.float32)
                n0 = torch.cross(base[:, faces[:, 1]] - base[:, faces[:, 0]], base[:, faces[:, 2]] - base[:, faces[:, 0]], dim=-1)
                n1 = torch.cross(cand[:, faces[:, 1]] - cand[:, faces[:, 0]], cand[:, faces[:, 2]] - cand[:, faces[:, 0]], dim=-1)
                pre[name] += int(((n0 * n1).sum(-1) <= 0).sum().item())
                safe, ret, flips = local_jacobian_topology_guard(base, cand - base, faces, adj, min_ratio=.10, steps=12)
                retained[name] += int(flips.sum().item())
                retention[name].extend(ret.detach().cpu().tolist())
                guarded[batch, m] = safe.detach().cpu().numpy()
        if retained['off'] or retained['half']:
            raise RuntimeError(f'{short} topology guard retained flips: {retained}')
        stats[short] = {'preGuardFlips': pre, 'retainedFlips': retained,
                        'meanDisplacementRetention': {k: float(np.mean(v)) for k, v in retention.items()}}
    return guarded, stats


def metric_vectors(short, indexes, rows, guarded, info):
    id_to_i = {str(s): i for i, s in enumerate(info['identity'])}
    region = info.get('region')
    target = info.get('target')
    refs = info.get('refs')
    out = {}
    for j in indexes:
        r = rows[j]
        si = id_to_i[r['subject']]
        off, half = guarded[j]
        result = {'off': off, 'half': half}
        if target is not None:
            trg = target[si]
            anchors = ratio(np.stack([off[ANCHORS], half[ANCHORS]]))
            target_ratio = ratio(trg[ANCHORS])
            result.update({
                'wholeOff': float(np.sqrt(np.mean(np.sum(((off - trg) * 10) ** 2, axis=-1)))),
                'wholeHalf': float(np.sqrt(np.mean(np.sum(((half - trg) * 10) ** 2, axis=-1)))),
                'noseOff': float(np.sqrt(np.mean(np.sum(((off[region == 3] - trg[region == 3]) * 10) ** 2, axis=-1)))),
                'noseHalf': float(np.sqrt(np.mean(np.sum(((half[region == 3] - trg[region == 3]) * 10) ** 2, axis=-1)))),
                'refOff': float(100 * abs(anchors[0] / refs[si] - 1)),
                'refHalf': float(100 * abs(anchors[1] / refs[si] - 1)),
                'baryOff': float(100 * abs(anchors[0] / target_ratio - 1)),
                'baryHalf': float(100 * abs(anchors[1] / target_ratio - 1)),
                'offRatio': float(anchors[0]), 'halfRatio': float(anchors[1]), 'tgtRatio': float(target_ratio)})
        out[j] = result
    return out


def score_scan(short, indexes, rows, guarded, info):
    dev = torch.device('cuda')
    sf = torch.as_tensor(info['scanFaces'], device=dev, dtype=torch.long)
    res = {}
    for j in indexes:
        r = rows[j]
        sid = int(r['subject'].rsplit('_', 1)[1])
        si = info['scanMap'][sid]
        scan = torch.as_tensor(info['scanVerts'][si], device=dev, dtype=torch.float32)
        vals = {}
        for m, model in enumerate(('off', 'half')):
            p = torch.as_tensor(guarded[j, m], device=dev, dtype=torch.float32)
            _, _, d = closest_point_on_scan_gpu(p, scan, sf, chunk=768)
            vals[model] = float(torch.sqrt(torch.mean(d * d)).item() * 10)
        res[j] = vals
    return res


def summarize_rdf(short, rows, guarded, info):
    indexes = [i for i, r in enumerate(rows) if r['cohort'] == short]
    metrics = metric_vectors(short, indexes, rows, guarded, info)
    scan_indexes = [i for i in indexes if rows[i]['kind'] == 'quality_noise' or rows[i]['viewCount'] == 5]
    scan_metrics = score_scan(short, scan_indexes, rows, guarded, info)
    groups = {}
    for i in indexes:
        r = rows[i]
        group = f"views_{r['viewCount']}" if r['kind'] == 'view_count' else f"jitter_{r['noiseSigmaPx']:g}px"
        groups.setdefault(group, {}).setdefault(r['subject'], []).append(i)
    report = {}
    seed = 20261400 if short == 'rdf232' else 20261450
    metric_pairs = [('wholeOff', 'wholeHalf'), ('noseOff', 'noseHalf'), ('refOff', 'refHalf'), ('baryOff', 'baryHalf')]
    for group, by_subject in groups.items():
        # Average subset variants within each identity before resampling subjects.
        g = {'subjects': len(by_subject), 'variantCountPerSubject': len(next(iter(by_subject.values())))}
        for a, b in metric_pairs:
            off = [np.mean([metrics[i][a] for i in by_subject[s]]) for s in sorted(by_subject)]
            half = [np.mean([metrics[i][b] for i in by_subject[s]]) for s in sorted(by_subject)]
            g[a.replace('Off', '') + 'Delta'] = paired_delta(half, off, seed + len(report) * 10 + len(g))
        scan_subjects = [s for s in sorted(by_subject) if any(i in scan_metrics for i in by_subject[s])]
        if scan_subjects:
            off, half = [], []
            for s in scan_subjects:
                ids = [i for i in by_subject[s] if i in scan_metrics]
                off.append(float(np.mean([scan_metrics[i]['off'] for i in ids])))
                half.append(float(np.mean([scan_metrics[i]['half'] for i in ids])))
            g['scanDeltaMm'] = paired_delta(half, off, seed + len(report) * 10 + 9)
            g['scanSubjects'] = len(scan_subjects)
        report[group] = g
    return {'cohort': info['name'], 'groups': report}


def summarize_external(indexes, rows, guarded, info):
    labels = sorted({rows[i]['tag'] for i in indexes})
    # score_3dwf_l4 uses the exact cached production B0 as its paired baseline.
    models = {'B0': info['b0']}
    label_method = {}
    for tag in labels:
        js = [i for i in indexes if rows[i]['tag'] == tag]
        if len(js) != len(info['identity']):
            raise RuntimeError(f'3DWF missing rows for {tag}: {len(js)}')
        js.sort(key=lambda j: info['identity'].tolist().index(rows[j]['subject']))
        for m, method in enumerate(('off', 'half')):
            name = f'{method}_{tag}'
            models[name] = guarded[js, m]
            label_method[name] = (method, tag)
    summary, subjects = external_score.summarize_surface(models, info['manifest']['rows'], info['faces'])
    names = [str(s['identity']) for s in subjects]
    report = {}
    for tag in labels:
        offname, halfname = f'off_{tag}', f'half_{tag}'
        off, half = [], []
        for sid in info['identity']:
            row = subjects[names.index(str(sid))]['models']
            off.append(row[offname]['meanSymmetricChamferPercentIod'])
            half.append(row[halfname]['meanSymmetricChamferPercentIod'])
        report[tag] = paired_delta(half, off, 20261480 + len(report))
        report[tag]['offMeanPercentIod'] = float(np.mean(off))
        report[tag]['halfMeanPercentIod'] = float(np.mean(half))
    return {'cohort': '3DWF evaluation-only', 'groups': report}


def main():
    start = time.time()
    specs, info = load_sources()
    payload, meta, rows = stage_payload(specs)
    fused = run_fusion(payload, meta, rows)
    guarded, topology = guard_predictions(fused, rows, info)
    rdf = [summarize_rdf(s, rows, guarded, info[s]) for s in ('rdf232', 'rdf11')]
    ext_indexes = [i for i, r in enumerate(rows) if r['cohort'] == '3dwf']
    ext = summarize_external(ext_indexes, rows, guarded, info['3dwf'])
    timing = json.loads((OUT / 'agent2_wave14_views_quality_timing.json').read_text())
    result = {'experiment': 'agent2_wave14_singlepass_viewcount_and_quality_robustness',
        'protocol': 'fixed one-pass half-strength iris-distance perspective correction; exact default-prior fuseShape; no fit/tuning on RDF-11 or 3DWF; all view subsets of sizes 2,3,4,5; synthetic independent isotropic x/y landmark jitter at 0.5,1,2 pixel SD on five-view inputs; same perturbed inputs for off/candidate; cached production B0 topology guard for both; 10000 paired subject bootstrap',
        'qualityNoiseCaveat': 'Pixel-domain landmark jitter is a controlled input-quality stress proxy, not rendered blur, real video, or a calibrated detector error model.',
        'viewCountSubsetCounts': {str(k): sum(1 for r in rows if r['cohort'] == 'rdf232' and r['kind'] == 'view_count' and r['viewCount'] == k) // 232 for k in (2,3,4,5)},
        'recordCount': len(rows), 'jsTimingMs': timing, 'topologyByCohort': topology,
        'rdfResults': rdf, 'external3dwf': ext, 'runtimeSec': time.time() - start, 'gpuName': torch.cuda.get_device_name(0)}
    path = OUT / 'agent2_wave14_viewcount_quality_result.json'
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
