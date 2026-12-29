"""W145: fixed W143 weights against ten within-subject permutation nulls."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer'
FUSED = OUT / 'agent2_w124_soft_ratio_anchor_fuse_output.json'
RESULT = OUT / 'agent2_w145_multi_null_weight_sensitivity_result.json'
PROGRESS = OUT / 'agent2_w145_multi_null_weight_sensitivity_progress.json'
INPUT = OUT / 'agent2_w145_multi_null_weight_sensitivity_input.json'
FUSE_OUT = OUT / 'agent2_w145_multi_null_weight_sensitivity_fused.json'
RUNNER = OUT / 'agent2_w145_multi_null_weight_sensitivity_runner.mjs'
ANCHORS = np.asarray([33, 133, 362, 263, 168, 6, 70, 300], dtype=np.int64)
SEEDS = tuple(range(20261451, 20261461))
NULLS = tuple(f'permutedNull{i:02d}' for i in range(1, 11))
METHODS = ('raw', 'distinctWeighted', *NULLS)
KEYS = ('wholeMm', 'noseMm', 'scanRmsMm', 'refRatioApePct', 'baryRefApePct', 'tgtRatio')


def align(points: np.ndarray, reference: np.ndarray) -> np.ndarray:
    source, target = points[ANCHORS, :2].astype(np.float64), reference[ANCHORS, :2].astype(np.float64)
    sm, tm = source.mean(axis=0), target.mean(axis=0)
    xs, ys = source - sm, target - tm
    u, singular, vt = np.linalg.svd(xs.T @ ys)
    correction = np.eye(2)
    correction[-1, -1] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ correction @ vt
    scale = float(np.sum(singular * np.diag(correction)) / max(float(np.sum(xs * xs)), 1e-12))
    return ((points[:, :2].astype(np.float64) - sm) @ (scale * rotation) + tm).astype(np.float32)


def boot(candidate: np.ndarray, baseline: np.ndarray, seed: int) -> dict:
    delta = np.asarray(candidate, np.float64) - np.asarray(baseline, np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(10_000, len(delta)))
    ci = np.quantile(delta[idx].mean(axis=1), (0.025, 0.975))
    return {'meanCandidateMinusBaseline': float(delta.mean()), 'ci95': [float(ci[0]), float(ci[1])],
            'subjects': int(len(delta)), 'bootstrapResamples': 10_000}


def ratio(mesh: np.ndarray) -> float:
    return float(np.linalg.norm(mesh[129] - mesh[358]) / max(float(np.linalg.norm(mesh[133] - mesh[362])), 1e-9))


def main() -> None:
    started = time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W145 requires the Colab Pro NVIDIA L4 worker')
    rows = json.loads(FUSED.read_text())
    if len(rows) != 232:
        raise RuntimeError(f'expected 232 RDF-232 rows, got {len(rows)}')

    prepared, all_weights = [], []
    for row_index, row in enumerate(rows):
        views = row['raw']
        if len(views) != 5:
            raise RuntimeError(f"subject {row['subject']}: expected five views")
        points = [np.asarray(v['landmarks'], np.float32).reshape(468, 3) for v in views]
        if not all(np.isfinite(p).all() for p in points):
            raise RuntimeError(f"subject {row['subject']}: non-finite landmarks")
        residuals = []
        for i, ref in enumerate(points):
            aligned = [align(other, ref) for j, other in enumerate(points) if j != i]
            consensus = np.median(np.stack(aligned), axis=0)
            eye = float(np.linalg.norm(ref[33, :2] - ref[263, :2]))
            if not np.isfinite(eye) or eye <= 1e-6:
                raise RuntimeError(f"subject {row['subject']} view {i}: invalid interocular scale")
            residuals.append(float(np.median(np.linalg.norm(ref[:, :2] - consensus[:, :2], axis=1)) / eye))
        residuals = np.asarray(residuals, np.float64)
        scale = float(np.median(residuals))
        if not np.isfinite(scale) or scale <= 1e-10:
            raise RuntimeError(f"subject {row['subject']}: invalid residual scale")
        weights = np.exp(residuals / scale)
        weights /= weights.mean()
        weights = np.clip(weights, 0.5, 2.0)
        arms = {}
        common = lambda i: {'landmarks': views[i]['landmarks'], 'width': views[i]['width'], 'height': views[i]['height']}
        arms['distinctWeighted'] = [{**common(i), 'weight': float(weights[i])} for i in range(5)]
        seen = set()
        for seed, name in zip(SEEDS, NULLS):
            rng = np.random.default_rng(seed + row_index)
            perm = rng.permutation(5)
            while np.array_equal(perm, np.arange(5)) or tuple(perm) in seen:
                perm = rng.permutation(5)
            seen.add(tuple(perm))
            arms[name] = [{**common(i), 'weight': float(weights[perm[i]])} for i in range(5)]
        prepared.append({'subject': int(row['subject']), 'raw': views, **arms})
        all_weights.append(weights.tolist())

    INPUT.write_text(json.dumps(prepared, separators=(',', ':')))
    RUNNER.write_text(r'''import{createServer}from'vite';import{readFile,writeFile}from'node:fs/promises';const rows=JSON.parse(await readFile(process.argv[2],'utf8'));const methods=process.argv[4].split(',');const s=await createServer({configFile:false,root:process.cwd(),server:{middlewareMode:true},appType:'custom',logLevel:'error'});try{const{fuseShape}=await s.ssrLoadModule('/src/reconstruct/fusion.ts');const{thaiProfilePrior,THIN_PRIOR_DEPTH}=await s.ssrLoadModule('/src/reconstruct/populationPrior.ts');for(const r of rows)for(const k of methods){const v=r[k].map(x=>({...x,landmarks:Float32Array.from(x.landmarks.flat())}));r[k+'Mesh']=Array.from(fuseShape(v,{perspective:false,priorShape:thaiProfilePrior(),priorDepth:THIN_PRIOR_DEPTH}).positions)}await writeFile(process.argv[3],JSON.stringify(rows))}finally{await s.close()}''', encoding='utf-8')
    method_arg = ','.join(METHODS[1:])
    subprocess.run(['node', str(RUNNER), str(INPUT), str(FUSE_OUT), method_arg, method_arg], cwd=ROOT, check=True)
    fused = json.loads(FUSE_OUT.read_text())
    if len(fused) != 232 or any(any(f'{m}Mesh' not in r for m in METHODS[1:]) for r in fused):
        raise RuntimeError('fusion output missing subjects or arms')

    geo = np.load(Path('/content/nvme_cache/cgf-geometric-cache.npz'), allow_pickle=False)
    scan = np.load(Path('/content/nvme_cache/rdf_5023_scan_cache.npz'), allow_pickle=False)
    subjects = np.asarray([int(r['subject']) for r in fused], dtype=np.int64)
    if geo['tr_b_subject'].astype(int).tolist() != subjects.tolist():
        raise RuntimeError('W145 RDF-232 subject order mismatch')
    device = torch.device('cuda')
    import sys
    sys.path.insert(0, str(ROOT / 'research'))
    from cgf_net import closest_point_on_scan_gpu, local_jacobian_topology_guard

    pred = np.empty((232, len(METHODS), 468, 3), np.float32)
    for i, (source, result) in enumerate(zip(rows, fused)):
        pred[i, 0] = np.asarray(source['rawMesh'], np.float32).reshape(468, 3)
        for j, method in enumerate(METHODS[1:], 1):
            pred[i, j] = np.asarray(result[f'{method}Mesh'], np.float32).reshape(468, 3)
    base = np.repeat(geo['tr_b_m_full'].astype(np.float32)[:, None], len(METHODS), axis=1).reshape(-1, 468, 3)
    faces = torch.as_tensor(geo['triangles'].astype(np.int64), device=device, dtype=torch.long)
    adj = torch.as_tensor(geo['adj_1ring'].astype(np.float32), device=device)
    safe_t, retention_t, flips_t = local_jacobian_topology_guard(
        torch.as_tensor(base, device=device), torch.as_tensor(pred.reshape(-1, 468, 3) - base, device=device),
        faces, adj, min_ratio=0.10, steps=12)
    flips = int(flips_t.sum().item())
    safe = safe_t.cpu().numpy().reshape(232, len(METHODS), 468, 3)
    retention = retention_t.cpu().numpy().reshape(232, len(METHODS))
    target, labels = geo['tr_b_target'].astype(np.float32), geo['region_labels']
    region_names = [x.decode() if isinstance(x, bytes) else str(x) for x in geo['region_names']]
    nose = labels == next(i for i, name in enumerate(region_names) if 'nose' in name.lower())
    ref = geo['tr_b_ref_ratio'].astype(np.float64)
    bary = np.asarray([ratio(x) for x in target], np.float64)
    scan_faces = torch.as_tensor(scan['faces'].astype(np.int64), device=device, dtype=torch.long)
    scan_map = {int(sid): i for i, sid in enumerate(scan['tr_sids'])}
    metrics = {m: {k: np.zeros(232, np.float64) for k in KEYS} for m in METHODS}
    for i, sid in enumerate(subjects):
        scan_vertices = torch.as_tensor(scan['tr_verts'][scan_map[int(sid)]].astype(np.float32), device=device)
        for j, method in enumerate(METHODS):
            mesh = safe[i, j]
            metrics[method]['wholeMm'][i] = float(np.sqrt(np.mean((mesh-target[i])**2))*10)
            metrics[method]['noseMm'][i] = float(np.sqrt(np.mean((mesh[nose]-target[i,nose])**2))*10)
            _, _, dist = closest_point_on_scan_gpu(torch.as_tensor(mesh, device=device), scan_vertices, scan_faces, chunk=768)
            metrics[method]['scanRmsMm'][i] = float(torch.sqrt(torch.mean(dist*dist)).item()*10)
            value = ratio(mesh)
            metrics[method]['tgtRatio'][i] = value
            metrics[method]['refRatioApePct'][i] = float(100*abs(value/ref[i]-1))
            metrics[method]['baryRefApePct'][i] = float(100*abs(value/bary[i]-1))
        if (i+1) % 20 == 0 or i == 231:
            PROGRESS.write_text(json.dumps({'status':'IN_PROGRESS','subjectsProcessed':i+1,'subjectsExpected':232,
                                            'arms':len(METHODS),'retainedTriangleFlips':flips})+'\n')
            print(f'W145 exact scan scoring {i+1}/232 ({len(METHODS)} arms)', flush=True)

    null_mean = {k: np.mean(np.stack([metrics[m][k] for m in NULLS]), axis=0) for k in KEYS}
    comparisons = {'distinctWeightedMinusRaw': {k: boot(metrics['distinctWeighted'][k], metrics['raw'][k], 20261500+i) for i,k in enumerate(KEYS)},
                   'distinctWeightedMinusSubjectMeanOfTenNulls': {k: boot(metrics['distinctWeighted'][k], null_mean[k], 20261520+i) for i,k in enumerate(KEYS)}}
    per_seed = {m: {k: boot(metrics['distinctWeighted'][k], metrics[m][k], 20261600+10*j+i) for i,k in enumerate(KEYS)}
                for j,m in enumerate(NULLS)}
    raw, null = comparisons['distinctWeightedMinusRaw'], comparisons['distinctWeightedMinusSubjectMeanOfTenNulls']
    gates = {'scanGainOverUniform': raw['scanRmsMm']['ci95'][1] < 0,
             'scanGainOverMeanPermutationNull': null['scanRmsMm']['ci95'][1] < 0,
             'wholeNoninferiorWithin0p05mm': raw['wholeMm']['ci95'][1] <= .05,
             'noseNoninferiorWithin0p05mm': raw['noseMm']['ci95'][1] <= .05,
             'refRatioNoRegression': raw['refRatioApePct']['ci95'][1] <= 0,
             'baryRefNoRegression': raw['baryRefApePct']['ci95'][1] <= 0,
             'allFiveViewsFiniteForEverySubject': True, 'zeroRetainedTriangleFlips': flips == 0}
    gates['allPass'] = all(gates.values())
    out = {'campaign':'agent2_face_studio_3d_accuracy','experiment':'agent2_w145_multi_null_weight_sensitivity',
           'status':'research_gate_passed' if gates['allPass'] else 'research_gate_failed','gpu':torch.cuda.get_device_name(0),
           'runtimeSec':round(time.time()-started,3),'subjects':232,'viewsPerSubject':5,'nullSeeds':list(SEEDS),
           'weightSummary':{'min':float(np.min(all_weights)),'median':float(np.median(all_weights)),
                            'max':float(np.max(all_weights)),'mean':float(np.mean(all_weights))},
           'pairedComparisons':comparisons,'perPermutationComparisons':per_seed,'decisionGates':gates,
           'absoluteMetrics':{m:{k:float(v.mean()) for k,v in metrics[m].items()} for m in METHODS},
           'topology':{'meshesChecked':232*len(METHODS),'retainedTriangleFlips':flips,
                       'meanDisplacementRetention':{m:float(retention[:,j].mean()) for j,m in enumerate(METHODS)}},
           'claimBoundary':'RDF-232 fixed input-derived development ablation; RDF-11 and external cohorts closed.'}
    RESULT.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    PROGRESS.write_text(json.dumps({'status':'COMPLETE','subjectsProcessed':232,'resultStatus':out['status'],
                                    'retainedTriangleFlips':flips})+'\n')
    print(json.dumps(out,indent=2,allow_nan=False),flush=True)


if __name__ == '__main__':
    main()
