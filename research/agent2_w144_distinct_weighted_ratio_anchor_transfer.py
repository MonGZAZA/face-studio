"""W144: distinct weights plus frozen post-fusion ratio-anchor transfer."""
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
RESULT = OUT / 'agent2_w144_distinct_weighted_ratio_anchor_transfer_result.json'
PROGRESS = OUT / 'agent2_w144_distinct_weighted_ratio_anchor_transfer_progress.json'
INPUT = OUT / 'agent2_w144_weighted_fusion_input.json'
FUSE_OUT = OUT / 'agent2_w144_weighted_fusion_output.json'
RUNNER = OUT / 'agent2_w144_weighted_fusion_runner.mjs'
ANCHORS = np.asarray([33, 133, 362, 263, 168, 6, 70, 300], dtype=np.int64)
RATIO_ANCHORS = np.asarray([129, 358, 133, 362], dtype=np.int64)
SEED = 2026143
METHODS = ('raw', 'distinctWeighted', 'permutedWeightNull',
           'anchoredDistinctWeighted', 'anchoredPermutedWeightNull')


def align(points: np.ndarray, reference: np.ndarray) -> np.ndarray:
    source = points[ANCHORS, :2].astype(np.float64)
    target = reference[ANCHORS, :2].astype(np.float64)
    sm, tm = source.mean(axis=0), target.mean(axis=0)
    xs, ys = source - sm, target - tm
    u, singular, vt = np.linalg.svd(xs.T @ ys)
    correction = np.eye(2)
    correction[-1, -1] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ correction @ vt
    scale = float(np.sum(singular * np.diag(correction)) / max(float(np.sum(xs * xs)), 1e-12))
    return ((points[:, :2].astype(np.float64) - sm) @ (scale * rotation) + tm).astype(np.float32)


def boot(candidate: np.ndarray, baseline: np.ndarray, seed: int) -> dict:
    delta = np.asarray(candidate, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(10_000, len(delta)))
    ci = np.quantile(delta[idx].mean(axis=1), (0.025, 0.975))
    return {'meanCandidateMinusBaseline': float(delta.mean()), 'ci95': [float(ci[0]), float(ci[1])],
            'subjects': int(len(delta)), 'bootstrapResamples': 10_000}


def ratio(mesh: np.ndarray) -> float:
    numerator = np.linalg.norm(mesh[129] - mesh[358])
    denominator = np.linalg.norm(mesh[133] - mesh[362])
    return float(numerator / max(float(denominator), 1e-9))


def main() -> None:
    started = time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W144 requires the Colab Pro NVIDIA L4 worker')
    if not FUSED.is_file():
        raise FileNotFoundError(str(FUSED))
    rows = json.loads(FUSED.read_text())
    if len(rows) != 232:
        raise RuntimeError(f'expected 232 RDF-232 rows, got {len(rows)}')

    weighted_rows = []
    all_weights = []
    for row_index, row in enumerate(rows):
        views = row['raw']
        if len(views) != 5:
            raise RuntimeError(f"subject {row['subject']}: expected five views")
        points = [np.asarray(v['landmarks'], dtype=np.float32).reshape(468, 3) for v in views]
        if not all(np.isfinite(p).all() for p in points):
            raise RuntimeError(f"subject {row['subject']}: non-finite landmarks")
        residuals = []
        for i, ref in enumerate(points):
            aligned = [align(other, ref) for j, other in enumerate(points) if j != i]
            consensus = np.median(np.stack(aligned, axis=0), axis=0)
            dist = np.linalg.norm(ref[:, :2] - consensus, axis=1)
            eye = float(np.linalg.norm(ref[33, :2] - ref[263, :2]))
            if not np.isfinite(eye) or eye <= 1e-6:
                raise RuntimeError(f"subject {row['subject']} view {i}: invalid interocular scale")
            residuals.append(float(np.median(dist) / eye))
        residuals = np.asarray(residuals, dtype=np.float64)
        scale = float(np.median(residuals))
        if not np.isfinite(scale) or scale <= 1e-10:
            raise RuntimeError(f"subject {row['subject']}: invalid residual scale")
        weights = np.exp(residuals / scale)
        weights /= weights.mean()
        weights = np.clip(weights, 0.5, 2.0)
        rng = np.random.default_rng(SEED + row_index)
        perm = rng.permutation(5)
        while np.array_equal(perm, np.arange(5)):
            perm = rng.permutation(5)
        weighted = []
        null = []
        for i, view in enumerate(views):
            common = {'landmarks': view['landmarks'], 'width': view['width'], 'height': view['height']}
            weighted.append({**common, 'weight': float(weights[i])})
            null.append({**common, 'weight': float(weights[perm[i]])})
        weighted_rows.append({'subject': int(row['subject']), 'raw': views,
                              'distinctWeighted': weighted, 'permutedWeightNull': null})
        all_weights.append(weights.tolist())

    INPUT.write_text(json.dumps(weighted_rows, separators=(',', ':')))
    RUNNER.write_text(r'''import{createServer}from'vite';import{readFile,writeFile}from'node:fs/promises';const rows=JSON.parse(await readFile(process.argv[2],'utf8'));const s=await createServer({configFile:false,root:process.cwd(),server:{middlewareMode:true},appType:'custom',logLevel:'error'});try{const{fuseShape}=await s.ssrLoadModule('/src/reconstruct/fusion.ts');const{thaiProfilePrior,THIN_PRIOR_DEPTH}=await s.ssrLoadModule('/src/reconstruct/populationPrior.ts');for(const r of rows)for(const k of ['distinctWeighted','permutedWeightNull']){const v=r[k].map(x=>({...x,landmarks:Float32Array.from(x.landmarks.flat())}));r[k+'Mesh']=Array.from(fuseShape(v,{perspective:false,priorShape:thaiProfilePrior(),priorDepth:THIN_PRIOR_DEPTH}).positions)}await writeFile(process.argv[3],JSON.stringify(rows))}finally{await s.close()}''', encoding='utf-8')
    subprocess.run(['node', str(RUNNER), str(INPUT), str(FUSE_OUT)], cwd=ROOT, check=True)
    fused = json.loads(FUSE_OUT.read_text())
    if len(fused) != 232 or any(any(f'{m}Mesh' not in r for m in ('distinctWeighted', 'permutedWeightNull')) for r in fused):
        raise RuntimeError('weighted fusion output missing subjects or arms')

    geo = np.load(Path('/content/nvme_cache/cgf-geometric-cache.npz'), allow_pickle=False)
    scan = np.load(Path('/content/nvme_cache/rdf_5023_scan_cache.npz'), allow_pickle=False)
    subjects = np.asarray([int(r['subject']) for r in fused], dtype=np.int64)
    if geo['tr_b_subject'].astype(int).tolist() != subjects.tolist():
        raise RuntimeError('W144 RDF-232 subject order mismatch')
    device = torch.device('cuda')
    sys_path = str(ROOT / 'research')
    import sys
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    from cgf_net import closest_point_on_scan_gpu, local_jacobian_topology_guard

    pred = np.empty((232, len(METHODS), 468, 3), dtype=np.float32)
    for i, (source, result) in enumerate(zip(rows, fused)):
        raw = np.asarray(source['rawMesh'], dtype=np.float32).reshape(468, 3)
        weighted = np.asarray(result['distinctWeightedMesh'], dtype=np.float32).reshape(468, 3)
        permuted = np.asarray(result['permutedWeightNullMesh'], dtype=np.float32).reshape(468, 3)
        anchored_weighted = weighted.copy()
        anchored_permuted = permuted.copy()
        anchored_weighted[RATIO_ANCHORS] = raw[RATIO_ANCHORS]
        anchored_permuted[RATIO_ANCHORS] = raw[RATIO_ANCHORS]
        pred[i] = np.stack((raw, weighted, permuted, anchored_weighted, anchored_permuted))
    if not np.isfinite(pred).all():
        raise RuntimeError('W144 contains a non-finite fused mesh')
    base = np.repeat(geo['tr_b_m_full'].astype(np.float32)[:, None], len(METHODS), axis=1).reshape(-1, 468, 3)
    faces = torch.as_tensor(geo['triangles'].astype(np.int64), device=device, dtype=torch.long)
    adj = torch.as_tensor(geo['adj_1ring'].astype(np.float32), device=device)
    safe_t, retention_t, flips_t = local_jacobian_topology_guard(
        torch.as_tensor(base, device=device), torch.as_tensor(pred.reshape(-1, 468, 3) - base, device=device),
        faces, adj, min_ratio=0.10, steps=12)
    flips = int(flips_t.sum().item())
    safe = safe_t.cpu().numpy().reshape(232, len(METHODS), 468, 3)
    retention = retention_t.cpu().numpy().reshape(232, len(METHODS))

    target = geo['tr_b_target'].astype(np.float32)
    region_labels = geo['region_labels']
    region_names = [x.decode() if isinstance(x, bytes) else str(x) for x in geo['region_names']]
    nose = region_labels == next(i for i, name in enumerate(region_names) if 'nose' in name.lower())
    ref = geo['tr_b_ref_ratio'].astype(np.float64)
    bary = np.asarray([ratio(x) for x in target], dtype=np.float64)
    scan_faces = torch.as_tensor(scan['faces'].astype(np.int64), device=device, dtype=torch.long)
    scan_map = {int(sid): i for i, sid in enumerate(scan['tr_sids'])}
    keys = ('wholeMm', 'noseMm', 'scanRmsMm', 'refRatioApePct', 'baryRefApePct', 'tgtRatio')
    metrics = {m: {k: np.zeros(232, dtype=np.float64) for k in keys} for m in METHODS}
    for i, sid in enumerate(subjects):
        scan_vertices = torch.as_tensor(scan['tr_verts'][scan_map[int(sid)]].astype(np.float32), device=device)
        for j, method in enumerate(METHODS):
            mesh = safe[i, j]
            metrics[method]['wholeMm'][i] = float(np.sqrt(np.mean((mesh - target[i]) ** 2)) * 10)
            metrics[method]['noseMm'][i] = float(np.sqrt(np.mean((mesh[nose] - target[i, nose]) ** 2)) * 10)
            _, _, distance = closest_point_on_scan_gpu(torch.as_tensor(mesh, device=device), scan_vertices, scan_faces, chunk=768)
            metrics[method]['scanRmsMm'][i] = float(torch.sqrt(torch.mean(distance * distance)).item() * 10)
            value = ratio(mesh)
            metrics[method]['tgtRatio'][i] = value
            metrics[method]['refRatioApePct'][i] = float(100 * abs(value / ref[i] - 1))
            metrics[method]['baryRefApePct'][i] = float(100 * abs(value / bary[i] - 1))
        if (i + 1) % 40 == 0 or i == 231:
            PROGRESS.write_text(json.dumps({'status': 'IN_PROGRESS', 'subjectsProcessed': i + 1,
                                            'subjectsExpected': 232, 'retainedTriangleFlips': flips}) + '\n')
            print(f'W144 exact scan scoring {i + 1}/232', flush=True)

    comparisons = {}
    contrast_baselines = ('raw', 'distinctWeighted', 'anchoredPermutedWeightNull')
    for bindex, baseline in enumerate(contrast_baselines):
        comparisons[f'anchoredDistinctWeightedMinus{baseline}'] = {
            key: boot(metrics['anchoredDistinctWeighted'][key], metrics[baseline][key], SEED + bindex * 20 + k)
            for k, key in enumerate(keys)}
    raw = comparisons['anchoredDistinctWeightedMinusraw']
    unanchored = comparisons['anchoredDistinctWeightedMinusdistinctWeighted']
    null = comparisons['anchoredDistinctWeightedMinusanchoredPermutedWeightNull']
    gates = {
        'scanGainOverUniform': raw['scanRmsMm']['ci95'][1] < 0,
        'scanNoninferiorToW143Within0p05mm': unanchored['scanRmsMm']['ci95'][1] <= 0.05,
        'refRatioNoRegression': raw['refRatioApePct']['ci95'][1] <= 0,
        'baryRefNoRegression': raw['baryRefApePct']['ci95'][1] <= 0,
        'wholeNoninferiorWithin0p05mm': raw['wholeMm']['ci95'][1] <= 0.05,
        'noseNoninferiorWithin0p05mm': raw['noseMm']['ci95'][1] <= 0.05,
        'scanGainOverAnchoredPermutedWeightNull': null['scanRmsMm']['ci95'][1] < 0,
        'allFiveViewsFiniteForEverySubject': True,
        'zeroRetainedTriangleFlips': flips == 0,
    }
    gates['allPass'] = all(gates.values())
    out = {
        'campaign': 'agent2_face_studio_3d_accuracy',
        'experiment': 'agent2_w144_distinct_weighted_ratio_anchor_transfer',
        'status': 'research_gate_passed' if gates['allPass'] else 'research_gate_failed',
        'gpu': torch.cuda.get_device_name(0), 'runtimeSec': round(time.time() - started, 3),
        'subjects': 232, 'viewsPerSubject': 5, 'subjectsWithFiniteDistinctWeights': 232,
        'intervention': 'W143 distinct-view weighted and permuted-weight meshes; copy raw mesh vertices [129,358,133,362] into each; apply frozen B0-relative guard.',
        'weightSummary': {'min': float(np.min(all_weights)), 'median': float(np.median(all_weights)),
                          'max': float(np.max(all_weights)), 'mean': float(np.mean(all_weights))},
        'pairedComparisons': comparisons, 'decisionGates': gates,
        'absoluteMetrics': {method: {key: float(values.mean()) for key, values in metrics[method].items()}
                            for method in METHODS},
        'topology': {'meshesChecked': 232 * len(METHODS), 'retainedTriangleFlips': flips,
                     'meanDisplacementRetention': {method: float(retention[:, i].mean())
                                                   for i, method in enumerate(METHODS)}},
        'claimBoundary': 'RDF-232 deterministic input-derived development experiment; no RDF-11, external cohort, or production claim.'
    }
    RESULT.write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    PROGRESS.write_text(json.dumps({'status': 'COMPLETE', 'subjectsProcessed': 232,
                                    'resultStatus': out['status'], 'retainedTriangleFlips': flips}) + '\n')
    print(json.dumps(out, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
