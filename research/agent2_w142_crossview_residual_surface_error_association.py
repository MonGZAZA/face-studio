"""W142: test whether cross-view landmark residual predicts single-view scan error."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer'
FUSED = OUT / 'agent2_w124_soft_ratio_anchor_fuse_output.json'
RESULT = OUT / 'agent2_w142_crossview_residual_surface_error_association_result.json'
PROGRESS = OUT / 'agent2_w142_crossview_residual_surface_error_association_progress.json'
INPUT = OUT / 'agent2_w142_single_view_input.json'
FUSE_OUT = OUT / 'agent2_w142_single_view_fuse_output.json'
RUNNER = OUT / 'agent2_w142_single_view_fuse_runner.mjs'
ANCHORS = np.asarray([33, 133, 362, 263, 168, 6, 70, 300], dtype=np.int64)
SEED = 2026142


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


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = rankdata(x), rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def main() -> None:
    start = time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W142 requires Colab Pro NVIDIA L4')
    rows = json.loads(FUSED.read_text())
    if len(rows) != 232:
        raise RuntimeError(f'expected 232 subjects, got {len(rows)}')
    subjects, residuals, singles = [], [], []
    for row in rows:
        views = row['raw']
        if len(views) != 5:
            raise RuntimeError(f"subject {row['subject']}: expected five views")
        points = [np.asarray(v['landmarks'], dtype=np.float32).reshape(468, 3) for v in views]
        if not all(np.isfinite(p).all() for p in points):
            raise RuntimeError(f"subject {row['subject']}: non-finite input")
        for i, (view, ref) in enumerate(zip(views, points)):
            aligned = [align(other, ref) for j, other in enumerate(points) if j != i]
            consensus = np.median(np.stack(aligned, axis=0), axis=0)
            eye = float(np.linalg.norm(ref[33, :2] - ref[263, :2]))
            if not np.isfinite(eye) or eye <= 1e-6:
                raise RuntimeError(f"subject {row['subject']} view {i}: invalid interocular scale")
            residual = float(np.median(np.linalg.norm(ref[:, :2] - consensus, axis=1)) / eye)
            residuals.append(residual)
            subjects.append(int(row['subject']))
            singles.append({'subject': int(row['subject']), 'view': i,
                            'input': {'landmarks': view['landmarks'], 'width': view['width'],
                                      'height': view['height'], 'weight': 1.0}})
    if len(singles) != 1160:
        raise RuntimeError(f'expected 1160 single views, got {len(singles)}')

    INPUT.write_text(json.dumps(singles, separators=(',', ':')))
    RUNNER.write_text(r'''import{createServer}from'vite';import{readFile,writeFile}from'node:fs/promises';const rows=JSON.parse(await readFile(process.argv[2],'utf8'));const s=await createServer({configFile:false,root:process.cwd(),server:{middlewareMode:true},appType:'custom',logLevel:'error'});try{const{fuseShape}=await s.ssrLoadModule('/src/reconstruct/fusion.ts');const{thaiProfilePrior,THIN_PRIOR_DEPTH}=await s.ssrLoadModule('/src/reconstruct/populationPrior.ts');for(const r of rows){const v=[{...r.input,landmarks:Float32Array.from(r.input.landmarks.flat())}];r.mesh=Array.from(fuseShape(v,{perspective:false,priorShape:thaiProfilePrior(),priorDepth:THIN_PRIOR_DEPTH}).positions)}await writeFile(process.argv[3],JSON.stringify(rows))}finally{await s.close()}''', encoding='utf-8')
    subprocess.run(['node', str(RUNNER), str(INPUT), str(FUSE_OUT)], cwd=ROOT, check=True)
    single_rows = json.loads(FUSE_OUT.read_text())
    if len(single_rows) != 1160:
        raise RuntimeError('single-view fusion output count mismatch')

    geo = np.load(Path('/content/nvme_cache/cgf-geometric-cache.npz'), allow_pickle=False)
    scan = np.load(Path('/content/nvme_cache/rdf_5023_scan_cache.npz'), allow_pickle=False)
    ids = np.asarray([int(r['subject']) for r in rows], dtype=np.int64)
    if geo['tr_b_subject'].astype(int).tolist() != ids.tolist():
        raise RuntimeError('RDF-232 subject inventory mismatch')
    pred = np.asarray([np.asarray(r['mesh'], dtype=np.float32).reshape(468, 3) for r in single_rows])
    base = np.repeat(geo['tr_b_m_full'].astype(np.float32), 5, axis=0)
    device = torch.device('cuda')
    if str(ROOT / 'research') not in sys.path:
        sys.path.insert(0, str(ROOT / 'research'))
    from cgf_net import closest_point_on_scan_gpu, local_jacobian_topology_guard

    faces = torch.as_tensor(geo['triangles'].astype(np.int64), device=device, dtype=torch.long)
    adj = torch.as_tensor(geo['adj_1ring'].astype(np.float32), device=device)
    safe_t, _, flip_t = local_jacobian_topology_guard(
        torch.as_tensor(base, device=device), torch.as_tensor(pred - base, device=device),
        faces, adj, min_ratio=0.10, steps=12)
    flips = int(flip_t.sum().item())
    safe = safe_t.cpu().numpy().reshape(232, 5, 468, 3)
    scan_faces = torch.as_tensor(scan['faces'].astype(np.int64), device=device, dtype=torch.long)
    scan_map = {int(sid): i for i, sid in enumerate(scan['tr_sids'])}
    scan_error = np.zeros((232, 5), dtype=np.float64)
    for i, sid in enumerate(ids):
        sv = torch.as_tensor(scan['tr_verts'][scan_map[int(sid)]].astype(np.float32), device=device)
        for view in range(5):
            mesh = torch.as_tensor(safe[i, view], device=device)
            _, _, d = closest_point_on_scan_gpu(mesh, sv, scan_faces, chunk=768)
            scan_error[i, view] = float(torch.sqrt(torch.mean(d * d)).item() * 10)
        if (i + 1) % 40 == 0 or i == 231:
            PROGRESS.write_text(json.dumps({'status': 'IN_PROGRESS', 'subjectsProcessed': i + 1,
                                            'subjectsExpected': 232, 'viewsScored': (i + 1) * 5,
                                            'retainedTriangleFlips': flips}) + '\n')
            print(f'W142 per-view scan scoring {i + 1}/232 subjects', flush=True)

    x = np.asarray(residuals, dtype=np.float64).reshape(232, 5)
    y = scan_error
    xc = x - x.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)
    rng = np.random.default_rng(SEED)
    xp = np.stack([x[i, rng.permutation(5)] for i in range(232)])
    xpc = xp - xp.mean(axis=1, keepdims=True)
    matched_rho = spearman(xc.reshape(-1), yc.reshape(-1))
    null_rho = spearman(xpc.reshape(-1), yc.reshape(-1))
    rng = np.random.default_rng(SEED + 1)
    matched_boot, null_boot, delta_boot = [], [], []
    for _ in range(10_000):
        idx = rng.integers(0, 232, size=232)
        a = spearman(xc[idx].reshape(-1), yc[idx].reshape(-1))
        b = spearman(xpc[idx].reshape(-1), yc[idx].reshape(-1))
        matched_boot.append(a)
        null_boot.append(b)
        delta_boot.append(a - b)
    ci_m = np.quantile(matched_boot, (0.025, 0.975))
    ci_n = np.quantile(null_boot, (0.025, 0.975))
    ci_d = np.quantile(delta_boot, (0.025, 0.975))
    positive = bool(ci_m[0] > 0 and ci_d[0] > 0 and flips == 0)
    result = {
        'campaign': 'agent2_face_studio_3d_accuracy',
        'experiment': 'agent2_w142_crossview_residual_surface_error_association',
        'status': 'proxy_association_supported' if positive else 'proxy_association_not_supported',
        'gpu': torch.cuda.get_device_name(0), 'runtimeSec': round(time.time() - start, 3),
        'subjects': 232, 'viewsPerSubject': 5, 'perViewErrorsScored': 1160,
        'matchedWithinSubjectCenteredSpearman': {'rho': matched_rho, 'ci95': [float(ci_m[0]), float(ci_m[1])]},
        'permutedResidualNullSpearman': {'rho': null_rho, 'ci95': [float(ci_n[0]), float(ci_n[1])]},
        'matchedMinusNullSpearman': {'mean': float(matched_rho - null_rho), 'ci95': [float(ci_d[0]), float(ci_d[1])]},
        'residualSummary': {'min': float(x.min()), 'median': float(np.median(x)), 'max': float(x.max())},
        'perViewScanRmsMmSummary': {'mean': float(y.mean()), 'median': float(np.median(y)),
                                    'min': float(y.min()), 'max': float(y.max())},
        'bootstrapResamples': 10_000, 'topology': {'meshesChecked': 1160, 'retainedTriangleFlips': flips},
        'decisionGates': {'positiveMatchedAssociation': bool(ci_m[0] > 0),
                          'matchedBeatsPermutedNull': bool(ci_d[0] > 0), 'zeroRetainedTriangleFlips': flips == 0},
        'claimBoundary': 'RDF-232 measurement diagnostic only; no fitted weights, cohort unlock, or production claim.'
    }
    RESULT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    PROGRESS.write_text(json.dumps({'status': 'COMPLETE', 'subjectsProcessed': 232,
                                    'viewsScored': 1160, 'resultStatus': result['status'],
                                    'retainedTriangleFlips': flips}) + '\n')
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
