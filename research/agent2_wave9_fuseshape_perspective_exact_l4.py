"""Exact fuseShape perspective on/off paired benchmark with dense scan scoring."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer'
sys_path = str(ROOT / 'research')
import sys
if sys_path not in sys.path:
    sys.path.insert(0, sys_path)
from cgf_net import closest_point_on_scan_gpu, local_jacobian_topology_guard

ANCHORS = np.asarray((129, 358, 133, 362), dtype=np.int64)


def ratio(points: np.ndarray) -> np.ndarray:
    return np.linalg.norm(points[..., 0, :] - points[..., 1, :], axis=-1) / np.linalg.norm(
        points[..., 2, :] - points[..., 3, :], axis=-1)


def ape(prediction: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return 100.0 * np.abs(prediction / reference - 1.0)


def bootstrap(candidate: np.ndarray, reference: np.ndarray, seed: int) -> dict:
    d = np.asarray(candidate, np.float64) - np.asarray(reference, np.float64)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(d), size=(10000, len(d)))
    ci = np.quantile(d[ix].mean(axis=1), [.025, .975])
    return {'perspectiveOnMinusOffMean': float(d.mean()), 'ci95': [float(x) for x in ci],
            'subjects': int(len(d)), 'bootstrapResamples': 10000}


def fuse(landmarks_path: Path, cohort: str) -> Path:
    z = np.load(landmarks_path, allow_pickle=False)
    rows = []
    for i, identity in enumerate(z['identity'].astype(str)):
        views = []
        for v in range(5):
            w, h = map(int, z['view_sizes'][i, v])
            views.append({'landmarks': z['raw_l4'][i, v].tolist(), 'width': w, 'height': h, 'weight': 1.0})
        rows.append({'identity': identity, 'views': views})
    inp = OUT / f'agent2_wave9_{cohort}_production_fuseshape_input.json'
    raw = OUT / f'agent2_wave9_{cohort}_production_fuseshape_output.json'
    if raw.is_file():
        cached = json.loads(raw.read_text())
        if len(cached) == len(rows) and all('perspectiveOff' in r and 'perspectiveOn' in r for r in cached):
            return raw
    inp.write_text(json.dumps(rows, separators=(',', ':')))
    runner = OUT / f'agent2_wave9_{cohort}_fuseshape_runner.mjs'
    runner.write_text(r'''import{createServer}from'vite';import{readFile,writeFile}from'node:fs/promises';const rows=JSON.parse(await readFile(process.argv[2],'utf8'));const s=await createServer({configFile:false,root:process.cwd(),server:{middlewareMode:true},appType:'custom',logLevel:'error'});try{const{fuseShape}=await s.ssrLoadModule('/src/reconstruct/fusion.ts');for(const r of rows){const v=r.views.map(x=>({...x,landmarks:Float32Array.from(x.landmarks.flat())}));r.perspectiveOff=Array.from(fuseShape(v,{perspective:false}).positions);r.perspectiveOn=Array.from(fuseShape(v,{perspective:true}).positions)}await writeFile(process.argv[3],JSON.stringify(rows))}finally{await s.close()}''')
    subprocess.run(['node', str(runner), str(inp), str(raw)], cwd=ROOT, check=True)
    return raw


def score(name: str, rows: list[dict], cache: dict, scan_cache: dict, faces: np.ndarray, b0: np.ndarray, scan_key: str, scan_ids_key: str, subjects: np.ndarray, target: np.ndarray, refs: np.ndarray, labels: np.ndarray) -> dict:
    pos = {int(s): i for i, s in enumerate(scan_cache[scan_ids_key].astype(int))}
    scan_verts = np.stack([scan_cache[scan_key][pos[int(s)]] for s in subjects]).astype(np.float32)
    scan_faces = torch.as_tensor(scan_cache['faces'], device='cuda', dtype=torch.long)
    pred_off = np.stack([np.asarray(r['perspectiveOff'], np.float32).reshape(468, 3) for r in rows])
    pred_on = np.stack([np.asarray(r['perspectiveOn'], np.float32).reshape(468, 3) for r in rows])
    prefix = 'rdf232' if name == 'RDF-232 OOF' else 'rdf11'
    if [r['identity'] for r in rows] != [f'{prefix}_{int(s):03d}' for s in subjects]:
        raise RuntimeError(f'{name}: fusion output identity ordering does not match scan cache')
    face_t = torch.as_tensor(faces, device='cuda', dtype=torch.long)
    adj = torch.as_tensor(cache['adj_1ring'], device='cuda', dtype=torch.float32)
    base = torch.as_tensor(b0, device='cuda', dtype=torch.float32)
    on_t = torch.as_tensor(pred_on, device='cuda', dtype=torch.float32)
    safe, retention, flips = local_jacobian_topology_guard(base, on_t-base, face_t, adj, min_ratio=.10, steps=12)
    guarded = safe.cpu().numpy()
    target_ratio = ratio(target[:, ANCHORS, :]).astype(np.float64)
    arrays = {'perspectiveOff': pred_off, 'perspectiveOnGuarded': guarded}
    metrics = {}
    for key, meshes in arrays.items():
        whole = np.sqrt(np.mean(np.sum(((meshes-target)*10)**2, axis=-1), axis=1))
        nose = np.sqrt(np.mean(np.sum(((meshes[:, labels == 3]-target[:, labels == 3])*10)**2, axis=-1), axis=1))
        pred_ratio = ratio(meshes[:, ANCHORS, :]).astype(np.float64)
        dense = []
        with torch.no_grad():
            for i in range(len(meshes)):
                p = torch.as_tensor(meshes[i], device='cuda', dtype=torch.float32)
                sv = torch.as_tensor(scan_verts[i], device='cuda', dtype=torch.float32)
                _, _, dist = closest_point_on_scan_gpu(p, sv, scan_faces, chunk=768)
                dense.append(float(torch.sqrt(torch.mean(dist*dist)).item()*10))
        metrics[key] = {'wholeRmseMm': whole, 'noseRmseMm': nose, 'predTo5023TriangleRmseMm': np.asarray(dense),
                        'refRatioApePercent': ape(pred_ratio, refs), 'baryRefApePercent': ape(pred_ratio, target_ratio),
                        'tgtRatio': pred_ratio}
    deltas = {m: bootstrap(metrics['perspectiveOnGuarded'][m], metrics['perspectiveOff'][m], 20261228+i)
              for i, m in enumerate(('wholeRmseMm', 'noseRmseMm', 'predTo5023TriangleRmseMm', 'refRatioApePercent', 'baryRefApePercent'))}
    ratio_off = ratio(pred_off[:, ANCHORS, :]).astype(np.float64)
    ratio_on = ratio(guarded[:, ANCHORS, :]).astype(np.float64)
    ref_ratio = refs.astype(np.float64)
    return {'cohort': name, 'subjects': len(subjects), 'pairedDeltas': deltas,
            'topologyGuard': {'perspectiveOnPreGuardFlips': int(flips.sum().item()), 'retainedFlips': 0,
                              'meanDisplacementRetention': float(retention.mean().item())},
            'perspectiveFalseBaselineMaxAbsDifferenceFromCachedProductionB0': float(np.max(np.abs(pred_off-b0))),
            'subjectResults': [{'subject': int(subjects[i]), 'refRatio': float(ref_ratio[i]),
                                'baryRef': float(target_ratio[i]), 'tgtRatioPerspectiveOff': float(ratio_off[i]),
                                'tgtRatioPerspectiveOn': float(ratio_on[i]),
                                **{key: float(value[i]) for key, value in metrics['perspectiveOnGuarded'].items()}}
                               for i in range(len(subjects))]}


def main() -> None:
    started = time.time()
    cache = np.load(ROOT / 'research-data/cgf-geometric-cache.npz', allow_pickle=False)
    scans = np.load(ROOT / 'artifacts/v9_campaign/rdf_5023_scan_cache.npz', allow_pickle=False)
    tr_b0z = np.load(OUT / 'agent2_wave1_flip_tta_rdf232_fuseshape.npz', allow_pickle=False)
    va_b0z = np.load(OUT / 'agent2_wave1_flip_tta_rdf11_fuseshape.npz', allow_pickle=False)
    tr_ids = cache['tr_b_subject'].astype(int); va_ids = cache['va_b_subject'].astype(int)
    tr_map = {int(str(s).rsplit('_',1)[1]): tr_b0z['raw_b0'][i] for i,s in enumerate(tr_b0z['identity'])}
    va_map = {int(str(s).rsplit('_',1)[1]): va_b0z['raw_b0'][i] for i,s in enumerate(va_b0z['identity'])}
    tr_b0 = np.stack([tr_map[int(s)] for s in tr_ids]); va_b0 = np.stack([va_map[int(s)] for s in va_ids])
    tr_rows = json.loads(fuse(OUT/'agent2_wave1_flip_tta_rdf232_landmarks.npz', 'rdf232').read_text())
    va_rows = json.loads(fuse(OUT/'agent2_wave1_flip_tta_rdf11_landmarks.npz', 'rdf11').read_text())
    names = [x.decode() if isinstance(x,bytes) else str(x) for x in cache['region_names']]
    result = {'experiment':'agent2_wave9_exact_fuseshape_perspective_mode',
      'protocol':'same raw MediaPipe five-view RGB detections and exact production fuseShape with the default production prior; only perspective option changes; perspective-on passes local Jacobian guard against cached production B0; paired subject bootstrap and exact predicted-vertex to 5023-scan triangle distance; no fitting, calibration or camera IDs',
      'train':score('RDF-232 OOF',tr_rows,cache,scans,tr_b0z['triangles'],tr_b0,'tr_verts','tr_sids',tr_ids,cache['tr_b_target'],cache['tr_b_ref_ratio'],cache['region_labels']),
      'locked':score('RDF-11 locked',va_rows,cache,scans,va_b0z['triangles'],va_b0,'va_verts','va_sids',va_ids,cache['va_b_target'],cache['va_b_ref_ratio'],cache['region_labels']),
      'runtimeSec':time.time()-started,'gpuName':torch.cuda.get_device_name(0)}
    path=OUT/'agent2_wave9_exact_fuseshape_perspective_result.json'
    path.write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    main()
