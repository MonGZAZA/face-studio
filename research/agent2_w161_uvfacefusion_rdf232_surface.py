"""Run preregistered W161 inference and scan-surface diagnostic on Colab L4."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np
import torch
import trimesh

ROOT = Path('/content/workspace')
DATA = ROOT / 'research-data'
RGB = ROOT / 'agent2_wave5_rdf232_data'
BASELINE = Path('/content/drive/MyDrive/face-studio-colab/data/agent2_w156_david_pose_canonical_normal_consistency.json')
SCAN = ROOT / 'artifacts/v9_campaign/rdf_5023_scan_cache.npz'
CAPTURE = ROOT / '.cache/agent2_w160/w161-rdf232'
CODE = ROOT / '.cache/agent2_w160/UVFaceFusion'
PIXEL = ROOT / '.cache/agent2_w158/pixel3dmm'
FACER = ROOT / '.cache/agent2_w160/facer'
VENV_PY = ROOT / '.cache/agent2_w160/venv_base_torch/bin/python'
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_w161_uvfacefusion_rdf232_surface.json'
LOG = ROOT / '.cache/agent2_w160/w161.log'
WEIGHT_EXPECTED = {
    'fusion_net.pth': (1_430_579_542, '8ee865aa105045a30164edca9cf4edd1f1c973659b45de68ccbe9f037ca4288d',
                       ROOT / '.cache/agent2_w160/fusion_net.pth'),
    'vggt_weights.pt': (5_026_874_952, 'd15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0',
                        ROOT / '.cache/agent2_w160/weights/vggt_weights.pt'),
    'uv.ckpt': (2_246_794_577, 'dff9d73feec47914b704759f57ebffb8c58d2aef550b426013fe31eae21707b8',
                ROOT / '.cache/agent2_w160/weights/uv.ckpt'),
}
SEED = 20261229
BOOTSTRAPS = 10_000
SCALE_TO_MM = 10.0


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while block := f.read(8 << 20):
            h.update(block)
    return h.hexdigest()


def symlink(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() and dst.resolve() == src.resolve():
        return
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src)


def normalize_similarity(source: np.ndarray, target: np.ndarray):
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    source_zero = source - source_center
    target_zero = target - target_center
    scale = np.sqrt(np.mean(np.sum(target_zero * target_zero, axis=1))) / max(
        np.sqrt(np.mean(np.sum(source_zero * source_zero, axis=1))), 1e-12)
    return source_zero * scale + target_center, float(scale)


def trimmed_rigid_icp(source: np.ndarray, target: np.ndarray):
    from scipy.spatial import cKDTree
    transformed = source.copy()
    tree = cKDTree(target)
    previous = None
    iterations = 0
    for iterations in range(1, 31):
        distances, indices = tree.query(transformed, k=1)
        keep = distances <= np.quantile(distances, .9)
        a, b = transformed[keep], target[indices[keep]]
        am, bm = a.mean(axis=0), b.mean(axis=0)
        u, _, vt = np.linalg.svd((a - am).T @ (b - bm))
        rotation = vt.T @ u.T
        if np.linalg.det(rotation) < 0:
            vt[-1] *= -1
            rotation = vt.T @ u.T
        translation = bm - am @ rotation.T
        transformed = transformed @ rotation.T + translation
        current = float(np.mean(distances[keep]))
        if previous is not None and abs(previous - current) < 1e-8:
            break
        previous = current
    return transformed, iterations, float(previous or 0.0)


def summarize(values: np.ndarray, rng: np.random.Generator):
    values = np.asarray(values, dtype=np.float64)
    picks = rng.integers(0, len(values), size=(BOOTSTRAPS, len(values)))
    means = values[picks].mean(axis=1)
    return {'mean': float(values.mean()), 'median': float(np.median(values)),
            'std': float(values.std(ddof=1)), 'ci95_mean_bootstrap': [float(x) for x in np.quantile(means, [.025, .975])],
            'subjects': int(len(values)), 'bootstrapResamples': BOOTSTRAPS}


def main():
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W161 requires Colab Pro NVIDIA L4')
    if not BASELINE.is_file() or not RGB.is_dir() or not SCAN.is_file():
        raise FileNotFoundError('W161 baseline, RGB stage, or development scan cache is missing')
    baseline = json.loads(BASELINE.read_text())
    picks = {int(row['subject']): list(map(int, row['selectedViews'])) for row in baseline['selectedPhotoAudit']}
    manifest = json.loads((RGB / 'manifest.json').read_text())
    rgb_rows = {int(row['subject']): row for row in manifest['rows']}
    sids = sorted(set(picks) & set(rgb_rows))
    if len(sids) != 232 or len(picks) != 232:
        raise RuntimeError(f'W161 expected full RDF-232 selection, got {len(sids)}')
    CAPTURE.mkdir(parents=True, exist_ok=True)
    photo_hashes = []
    input_rows = []
    for sid in sids:
        selected = picks[sid]
        if len(selected) != 5 or len(set(selected)) != 5:
            raise RuntimeError(f'{sid}: selection is not five unique views')
        for index, view_id in enumerate(selected):
            src = RGB / 'captures' / str(sid) / f'{view_id}.png'
            dst = CAPTURE / 'captures' / str(sid) / f'{index}.png'
            if not src.is_file():
                raise FileNotFoundError(src)
            symlink(src, dst)
            photo_hashes.append({'subject': sid, 'viewId': view_id, 'sha256': sha256(src), 'bytes': src.stat().st_size})
        input_rows.append({'subject': sid, 'photos': [{'view': i} for i in range(5)]})
    capture_doc = {'view_count': 5, 'rows': input_rows, 'selection': 'exact W156 selectedViews',
                   'subjects': sids, 'photo_sha256': photo_hashes}
    capture_path = CAPTURE / 'input-manifest.json'
    capture_path.write_text(json.dumps(capture_doc, separators=(',', ':')) + '\n')
    capture_hash = sha256(capture_path)

    weights = DATA / 'dense-weights'
    weight_report = {}
    for name, (nbytes, expected_hash, source) in WEIGHT_EXPECTED.items():
        if not source.is_file() or source.stat().st_size != nbytes or sha256(source) != expected_hash:
            raise RuntimeError(f'{name} failed exact W160 identity')
        symlink(source, weights / name)
        (weights / f'{name}.verified.json').write_text(json.dumps({'bytes': nbytes, 'sha256': expected_hash}, indent=2) + '\n')
        weight_report[name] = {'bytes': nbytes, 'sha256': expected_hash}
    symlink(CODE, DATA / 'UVFaceFusion')
    symlink(PIXEL, DATA / 'pixel3dmm')
    scan_map = {}
    # Only development arrays are accessed. Never materialize or index validation arrays.
    with np.load(SCAN, allow_pickle=False) as z:
        train_ids = z['tr_sids'].astype(int)
        if set(train_ids.tolist()) != set(sids) or len(train_ids) != 232:
            raise RuntimeError('RDF-232 scan IDs do not match frozen W156 inference IDs')
        scan_map = {int(sid): (z['tr_verts'][i].astype(np.float64), z['faces'].astype(np.int64))
                    for i, sid in enumerate(train_ids)}

    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join([str(FACER), str(PIXEL / 'src'), str(CODE), env.get('PYTHONPATH', '')]).rstrip(os.pathsep)
    command = [str(VENV_PY), '-u', 'research/run_dense_benchmark.py', 'uvfacefusion',
               '--data', str(DATA), '--capture-set', str(CAPTURE), '--batch-size', '1']
    gpu_samples: list[int] = []
    stop = threading.Event()
    def monitor():
        while not stop.wait(1):
            try:
                text = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True, timeout=5)
                gpu_samples.append(int(text.splitlines()[0].strip()))
            except Exception:
                pass
    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    started = time.perf_counter()
    run_error = None
    LOG.parent.mkdir(parents=True, exist_ok=True)
    try:
        with LOG.open('w', encoding='utf-8') as log:
            run = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=7200)
        return_code = run.returncode
    except Exception as exc:
        return_code = None
        run_error = f'{type(exc).__name__}: {str(exc)[:500]}'
    inference_seconds = time.perf_counter() - started
    stop.set()
    watcher.join(timeout=5)
    work = DATA / 'dense-benchmark/uvfacefusion/w161-rdf232-all'
    coverage_path = work / 'coverage.json'
    coverage = json.loads(coverage_path.read_text()) if coverage_path.is_file() else None
    result = {'experiment': 'agent2_w161_uvfacefusion_rdf232_surface',
              'status': 'inference_incomplete', 'subjects': len(sids), 'viewsPerSubject': 5,
              'inputManifestSha256': capture_hash, 'weights': weight_report,
              'gpu': {'name': torch.cuda.get_device_name(0), 'vramGiB': round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
                      'peakNvidiaSmiMemoryMiB': max(gpu_samples) if gpu_samples else None,
                      'torch': torch.__version__, 'cuda': torch.version.cuda},
              'inferenceSeconds': round(inference_seconds, 2), 'inferenceReturnCode': return_code,
              'inferenceError': run_error, 'coverage': coverage,
              'code': {'uvfacefusion': subprocess.check_output(['git', '-C', str(CODE), 'rev-parse', 'HEAD'], text=True).strip(),
                       'pixel3dmm': subprocess.check_output(['git', '-C', str(PIXEL), 'rev-parse', 'HEAD'], text=True).strip(),
                       'facer': subprocess.check_output(['git', '-C', str(FACER), 'rev-parse', 'HEAD'], text=True).strip()},
              'scope': 'RDF-232 development only; no RDF-11 or external scans'}
    if return_code == 0 and coverage and len(coverage['completed']) == 232 and not coverage['missing']:
        import igl
        from scipy.spatial import cKDTree
        rows = []
        all_topologies = set()
        for sid in sids:
            ply = work / 'subjects' / str(sid) / 'result.ply'
            if not ply.is_file():
                raise RuntimeError(f'Coverage says {sid} complete but result.ply is absent')
            mesh = trimesh.load(ply, force='mesh', process=False)
            source = np.asarray(mesh.vertices, dtype=np.float64)
            pred_faces = np.asarray(mesh.faces, dtype=np.int64)
            target, scan_faces = scan_map[sid]
            if not np.isfinite(source).all() or not np.isfinite(target).all():
                raise RuntimeError(f'{sid}: non-finite mesh or scan vertices')
            if pred_faces.min() < 0 or pred_faces.max() >= len(source):
                raise RuntimeError(f'{sid}: invalid predicted triangle indices')
            all_topologies.add((len(source), len(pred_faces)))
            scaled, scale = normalize_similarity(source, target)
            aligned, iterations, trimmed = trimmed_rigid_icp(scaled, target)
            p2s2, _, _ = igl.point_mesh_squared_distance(aligned.astype(np.float64), target, scan_faces)
            s2p2, _, _ = igl.point_mesh_squared_distance(target, aligned.astype(np.float64), pred_faces)
            p2s = np.sqrt(np.maximum(np.asarray(p2s2).reshape(-1), 0)) * SCALE_TO_MM
            s2p = np.sqrt(np.maximum(np.asarray(s2p2).reshape(-1), 0)) * SCALE_TO_MM
            both = np.concatenate([p2s, s2p])
            if not np.isfinite(both).all():
                raise RuntimeError(f'{sid}: non-finite point-to-triangle distances')
            rows.append({'subject': sid, 'predictedVertices': int(len(source)), 'predictedTriangles': int(len(pred_faces)),
                         'scanVertices': int(len(target)), 'scanTriangles': int(len(scan_faces)),
                         'initialScale': scale, 'icpIterations': iterations, 'trimmedIcpMeanCacheUnits': trimmed,
                         'predToScanMeanMm': float(p2s.mean()), 'scanToPredMeanMm': float(s2p.mean()),
                         'symmetricMeanMm': float((p2s.mean() + s2p.mean()) / 2),
                         'symmetricRmsMm': float(np.sqrt((np.mean(p2s*p2s) + np.mean(s2p*s2p)) / 2)),
                         'pooledP95Mm': float(np.quantile(both, .95))})
            if (len(rows) % 40 == 0) or len(rows) == 232:
                print(f'W161 scan diagnostic {len(rows)}/232', flush=True)
        if len(all_topologies) != 1 or next(iter(all_topologies)) != (6986, 13632):
            raise RuntimeError(f'W161 expected fixed W160 topology, found {sorted(all_topologies)}')
        rng = np.random.default_rng(SEED)
        metric_names = ['predToScanMeanMm', 'scanToPredMeanMm', 'symmetricMeanMm', 'symmetricRmsMm', 'pooledP95Mm']
        summaries = {name: summarize(np.asarray([row[name] for row in rows]), rng) for name in metric_names}
        result.update({'status': 'scan_diagnostic_complete', 'topology': {'vertices': 6986, 'triangles': 13632,
                                                                          'all232FiniteValid': True},
                       'scanMetric': {'registration': 'RMS-radius isotropic scale normalization; one-start 30-iteration rigid ICP; trim farthest 10%; proper rotation only',
                                      'distance': 'bidirectional point-to-triangle libigl; all predicted and scan vertices',
                                      'cacheUnitToMm': SCALE_TO_MM, 'trainScanSubjectsOnly': 232,
                                      'validationArraysAccessed': False, 'seed': SEED,
                                      'bootstrapResamples': BOOTSTRAPS, 'summary': summaries},
                       'perSubject': rows})
    result['logTail'] = LOG.read_text(errors='replace')[-5000:] if LOG.exists() else ''
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'perSubject'}, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
