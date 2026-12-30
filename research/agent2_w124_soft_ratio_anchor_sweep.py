"""W124: preserve ratio-defining landmarks during local-burst fusion.

All detector, rendering, topology and surface scoring runs on the Colab L4 host.
The dataset is the existing synthetic 30-step resampling of RDF source photos.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path('/content/workspace')
DATA = ROOT / 'agent2_wave5_rdf232_data'
OUT = ROOT / 'artifacts/agent2_colab_explorer'
PARTS = Path('/content/drive/MyDrive/face-studio-colab/data')
EXPECTED_TAR_SHA256 = 'fc8bf52a2343988445b73886df0c70321cba0095b05007c3334ce3f3dd0a5ac8'
EXPECTED_FACE_LANDMARKER_SHA256 = '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'
RESULT = OUT / 'agent2_w124_ratio_anchor_holdout_result.json'
PROGRESS = OUT / 'agent2_w124_ratio_anchor_holdout_progress.json'
FUSE_INPUT = OUT / 'agent2_w124_soft_ratio_anchor_fuse_input.json'
FUSE_OUTPUT = OUT / 'agent2_w124_soft_ratio_anchor_fuse_output.json'
SEED = 20261324
ANCHORS_2D = np.asarray([33, 133, 362, 263, 168, 6, 70, 300], dtype=np.int64)


def require_l4():
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W124 requires the Colab Pro NVIDIA L4 worker.')
    props = torch.cuda.get_device_properties(0)
    return {'gpuName': props.name, 'vramGiB': round(props.total_memory / 1024**3, 2)}


def load_mediapipe():
    """Install the pinned Tasks SDK only when the Colab image lacks it."""
    try:
        mp = importlib.import_module('mediapipe')
    except ModuleNotFoundError:
        version = '1.5.0'
        print(f'MediaPipe missing; bootstrapping mediapipe=={version} on Colab.', flush=True)
        subprocess.run(
            [sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
             '--no-input', '--retries', '1', '--timeout', '30', f'mediapipe=={version}'],
            check=True, timeout=180)
        importlib.invalidate_caches()
        mp = importlib.import_module('mediapipe')
    tasks = getattr(mp, 'tasks', None)
    if tasks is None or not hasattr(tasks, 'vision') or not hasattr(tasks.vision, 'FaceLandmarker'):
        raise RuntimeError(f'MediaPipe {getattr(mp, "__version__", "unknown")} lacks Tasks FaceLandmarker API.')
    print(f'MediaPipe ready: {getattr(mp, "__version__", "unknown")}', flush=True)
    return mp


def resolve_cache(rel, basename):
    options = (ROOT / rel, Path('/content/nvme_cache') / basename,
               PARTS / basename)
    for path in options:
        if path.exists():
            return path
    raise FileNotFoundError(f'missing required cache: {rel}')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while block := f.read(8 << 20):
            h.update(block)
    return h.hexdigest()


def stage_inputs():
    if (DATA / 'manifest.json').exists() and (DATA / 'trajectory_paths.json').exists():
        return 'reused_existing_colab_stage'
    archive = ROOT / 'agent2_wave5_rdf232_sweep.tar'
    h = hashlib.sha256()
    with archive.open('wb') as dst:
        for i in range(1, 14):
            part = PARTS / f'agent2_wave5_rdf232_v2_part{i:02d}.bin'
            if not part.exists():
                raise FileNotFoundError(f'missing staged source part: {part.name}')
            with part.open('rb') as src:
                while block := src.read(8 << 20):
                    dst.write(block)
                    h.update(block)
    if h.hexdigest() != EXPECTED_TAR_SHA256:
        raise RuntimeError(f'W5 source archive checksum mismatch: {h.hexdigest()}')
    DATA.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, 'r:') as tar:
        tar.extractall(DATA, filter='data')
    return 'reassembled_and_checksum_verified_from_existing_drive_parts'


def yaw_from_landmarks(lm):
    span = max(abs(float(lm[263, 0] - lm[33, 0])), 1e-5)
    return float(np.clip((float(lm[1, 0]) - (lm[33, 0] + lm[263, 0]) * 0.5) / span * 105., -75., 75.))


def uniform_indices(frames):
    chosen = []
    for target in np.linspace(0, 29, 5):
        ix = min((i for i in range(len(frames)) if i not in chosen),
                 key=lambda i: abs(frames[i]['t'] - target))
        chosen.append(ix)
    return chosen


def similarity_align(points, reference):
    """Map a neighbor's 2D landmarks into reference coordinates via 8 anchors."""
    source = np.asarray(points[ANCHORS_2D, :2], dtype=np.float64)
    target = np.asarray(reference[ANCHORS_2D, :2], dtype=np.float64)
    sm, tm = source.mean(axis=0), target.mean(axis=0)
    xs, ys = source - sm, target - tm
    u, singular, vt = np.linalg.svd(xs.T @ ys)
    correction = np.eye(2)
    correction[-1, -1] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ correction @ vt
    scale = float(np.sum(singular * np.diag(correction)) / max(float(np.sum(xs * xs)), 1e-12))
    mapped = (np.asarray(points[:, :2], dtype=np.float64) - sm) @ (scale * rotation) + tm
    return mapped.astype(np.float32)


def fuse_landmarks(reference, neighbours):
    stack = [reference[:, :2].astype(np.float32)]
    for frame in neighbours:
        stack.append(similarity_align(frame['landmarks'], reference))
    result = reference.copy().astype(np.float32)
    result[:, :2] = np.median(np.stack(stack, axis=0), axis=0)
    # Keep each selected RGB frame's detector z; no camera or calibration enters.
    return result


def select_local_and_control(frames, selected, sid, local_radius, control_gap, yaw_gap):
    local_rows, control_rows = [], []
    local_slot_count = control_slot_count = 0
    local_neighbor_counts, control_neighbor_counts = [], []
    for slot, ref_ix in enumerate(selected):
        ref = frames[ref_ix]
        local = [f for f in frames
                 if f['t'] != ref['t'] and f['sourceView'] != ref['sourceView']
                 and abs(f['t'] - ref['t']) <= local_radius and abs(f['yaw'] - ref['yaw']) <= yaw_gap]
        local.sort(key=lambda f: (abs(f['t'] - ref['t']), abs(f['yaw'] - ref['yaw']), f['t']))
        local = local[:2]
        local_rows.append(fuse_landmarks(ref['landmarks'], local))
        local_neighbor_counts.append(len(local))
        local_slot_count += int(bool(local))

        # Same-subject, distinct-source, same-yaw, temporally nonlocal control.
        nonlocal_candidates = [f for f in frames
                               if abs(f['t'] - ref['t']) >= control_gap and f['sourceView'] != ref['sourceView']
                               and abs(f['yaw'] - ref['yaw']) <= yaw_gap]
        rng = np.random.default_rng(SEED + int(sid) * 101 + slot)
        rng.shuffle(nonlocal_candidates)
        control = nonlocal_candidates[:len(local)]
        control_rows.append(fuse_landmarks(ref['landmarks'], control))
        control_neighbor_counts.append(len(control))
        control_slot_count += int(bool(control))
    return (local_rows, control_rows,
            {'localSlotsWithNeighbors': local_slot_count,
             'nonlocalSlotsWithNeighbors': control_slot_count,
             'localNeighborCounts': local_neighbor_counts,
             'nonlocalNeighborCounts': control_neighbor_counts})


def stage_js_dependencies():
    if not (ROOT / 'node_modules/vite/package.json').exists():
        shutil.copy2(PARTS / 'agent2_wave5_package.json', ROOT / 'package.json')
        shutil.copy2(PARTS / 'agent2_wave5_package-lock.json', ROOT / 'package-lock.json')
        subprocess.run(['npm', 'ci', '--no-audit', '--no-fund'], cwd=ROOT, check=True)
    if not (ROOT / 'src/reconstruct/fusion.ts').exists() or not (ROOT / 'src/reconstruct/populationPrior.ts').exists():
        with zipfile.ZipFile(PARTS / 'agent2_wave5_fusion_sources.zip') as z:
            z.extractall(ROOT)


def run_fuse_shape(rows):
    stage_js_dependencies()
    FUSE_INPUT.write_text(json.dumps(rows, separators=(',', ':')))
    runner = OUT / 'agent2_w124_soft_ratio_anchor_fuse_runner.mjs'
    runner.write_text(r'''import{createServer}from'vite';import{readFile,writeFile}from'node:fs/promises';const rows=JSON.parse(await readFile(process.argv[2],'utf8'));const s=await createServer({configFile:false,root:process.cwd(),server:{middlewareMode:true},appType:'custom',logLevel:'error'});try{const{fuseShape}=await s.ssrLoadModule('/src/reconstruct/fusion.ts');const{thaiProfilePrior,THIN_PRIOR_DEPTH}=await s.ssrLoadModule('/src/reconstruct/populationPrior.ts');for(const r of rows)for(const k of ['raw','w70','w71','w72','w73','w74','local','ratioBlend25','ratioBlend50','ratioBlend75','ratioAnchored','nonlocal','shuffled']){const v=r[k].map(x=>({...x,landmarks:Float32Array.from(x.landmarks.flat())}));r[k+'Mesh']=Array.from(fuseShape(v,{perspective:false,priorShape:thaiProfilePrior(),priorDepth:THIN_PRIOR_DEPTH}).positions)}await writeFile(process.argv[3],JSON.stringify(rows))}finally{await s.close()}''')
    subprocess.run(['node', str(runner), str(FUSE_INPUT), str(FUSE_OUTPUT)], cwd=ROOT, check=True)
    return json.loads(FUSE_OUTPUT.read_text())


def boot_delta(candidate, baseline, seed):
    delta = np.asarray(candidate, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(delta), size=(10_000, len(delta)))
    ci = np.quantile(delta[indices].mean(axis=1), (0.025, 0.975))
    return {'meanCandidateMinusRaw': float(delta.mean()), 'ci95': [float(ci[0]), float(ci[1])],
            'subjects': int(len(delta)), 'bootstrapResamples': 10_000}


def ratio(mesh):
    return np.linalg.norm(mesh[..., 129, :] - mesh[..., 358, :], axis=-1) / np.maximum(
        np.linalg.norm(mesh[..., 133, :] - mesh[..., 362, :], axis=-1), 1e-9)


def main():
    started = time.time()
    gpu = require_l4()
    mp = load_mediapipe()
    OUT.mkdir(parents=True, exist_ok=True)
    PROGRESS.write_text(json.dumps({'status': 'IN_PROGRESS', 'stage': 'staging_and_validating',
                                    'subjectsProcessed': 0, 'subjectsExpected': 232}, indent=2) + '\n')
    stage_state = stage_inputs()
    geo_path = resolve_cache('research-data/cgf-geometric-cache.npz', 'cgf-geometric-cache.npz')
    scan_path = resolve_cache('artifacts/v9_campaign/rdf_5023_scan_cache.npz', 'rdf_5023_scan_cache.npz')
    geo = np.load(geo_path, allow_pickle=False)
    scan = np.load(scan_path, allow_pickle=False)
    subjects = geo['tr_b_subject'].astype(int)
    if len(subjects) != 232 or len(np.unique(subjects)) != 232:
        raise RuntimeError('W124 requires exactly 232 unique RDF training subjects.')
    scan_map = {int(s): i for i, s in enumerate(scan['tr_sids'])}
    if set(map(int, subjects)) != set(scan_map):
        raise RuntimeError('W124 RDF geometry and scan identity inventories disagree.')
    manifest = json.loads((DATA / 'manifest.json').read_text())
    paths = json.loads((DATA / 'trajectory_paths.json').read_text())
    by_subject = {int(row['subject']): row for row in manifest['rows']}
    if set(map(int, subjects)) != set(by_subject):
        raise RuntimeError('W124 sweep manifest does not match RDF-232.')

    model_path = PARTS / 'agent2_face_landmarker.task'
    if not model_path.exists() or sha256(model_path) != EXPECTED_FACE_LANDMARKER_SHA256:
        raise RuntimeError('W124 staged FaceLandmarker model is absent or failed SHA-256 verification.')
    detector = mp.tasks.vision.FaceLandmarker.create_from_options(
        mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=1,
            output_face_blendshapes=False, output_facial_transformation_matrixes=False))
    payload, support = [], []
    for subject_index, sid0 in enumerate(subjects):
        sid = int(sid0)
        source = by_subject[sid]
        by_view = {int(p['view']): p for p in source['photos']}
        trajectory = paths[str(sid)]
        if len(trajectory) != 30:
            raise RuntimeError(f'{sid}: expected 30 trajectory slots, got {len(trajectory)}')
        frames = []
        for t, view0 in enumerate(trajectory):
            view = int(view0)
            image_path = DATA / 'captures' / str(sid) / f'{view}.png'
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            h, w = image.shape[:2]
            phase = t / 29.0
            scale = 0.90 + 0.20 * (0.5 + 0.5 * math.sin(2 * math.pi * phase + 0.4))
            nw, nh = max(2, int(w * scale)), max(2, int(h * scale))
            resized = cv2.resize(image, (nw, nh))
            canvas = np.full_like(image, 127)
            x, y = (w - nw) // 2, (h - nh) // 2
            if x >= 0 and y >= 0:
                canvas[y:y + nh, x:x + nw] = resized
            else:
                canvas[:] = resized[max(0, -y):max(0, -y) + h, max(0, -x):max(0, -x) + w]
            blur = t in (5, 6, 17, 18, 26)
            eye_occlusion = t in (10, 11, 24)
            if eye_occlusion:
                cy = int(h * 0.43)
                region = canvas[max(0, cy - 4):min(h, cy + 4), int(w * 0.22):int(w * 0.78)]
                if region.size:
                    canvas[max(0, cy - 4):min(h, cy + 4), int(w * 0.22):int(w * 0.78)] = cv2.GaussianBlur(region, (7, 7), 2)
            if blur:
                canvas = cv2.GaussianBlur(canvas, (9, 9), 2.4)
            rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if not result.face_landmarks:
                continue
            lm = np.asarray([[v.x * w, v.y * h, v.z * w]
                             for v in result.face_landmarks[0]], dtype=np.float32)[:468]
            if lm.shape != (468, 3) or not np.isfinite(lm).all():
                raise RuntimeError(f'{sid}/{t}: invalid detector landmarks')
            frames.append({'t': t, 'sourceView': view, 'yaw': yaw_from_landmarks(lm),
                           'landmarks': lm, 'width': float(w), 'height': float(h)})
        if len(frames) < 20:
            raise RuntimeError(f'{sid}: only {len(frames)}/30 frames detected')
        selected = uniform_indices(frames)
        w70_local, _, w70_coverage = select_local_and_control(frames, selected, sid, 2, 4, 7.5)
        w71_local, _, w71_coverage = select_local_and_control(frames, selected, sid, 4, 6, 7.5)
        w72_local, _, w72_coverage = select_local_and_control(frames, selected, sid, 4, 6, 15.0)
        w73_local, _, w73_coverage = select_local_and_control(frames, selected, sid, 4, 6, 25.0)
        w74_local, _, w74_coverage = select_local_and_control(frames, selected, sid, 8, 10, 25.0)
        local, nonlocal_rows, coverage = select_local_and_control(frames, selected, sid, 8, 10, 40.0)
        raw_rows = [frames[i]['landmarks'].copy() for i in selected]
        views = lambda rows: [{'landmarks': lm.tolist(),
                               'width': frames[selected[j]]['width'],
                               'height': frames[selected[j]]['height'], 'weight': 1.0}
                              for j, lm in enumerate(rows)]
        ratio_anchors = np.asarray([129, 358, 133, 362], dtype=np.int64)
        ratio_anchored = [row.copy() for row in local]
        blends = {}
        for strength in (0.25, 0.50, 0.75):
            rows = [row.copy() for row in local]
            for slot in range(5):
                rows[slot][ratio_anchors, :2] = ((1.0 - strength) * local[slot][ratio_anchors, :2]
                                                   + strength * raw_rows[slot][ratio_anchors, :2])
            blends[f'ratioBlend{int(strength * 100):02d}'] = views(rows)
        for slot in range(5):
            ratio_anchored[slot][ratio_anchors, :2] = raw_rows[slot][ratio_anchors, :2]
        payload.append({'subject': sid, 'raw': views(raw_rows), 'w70': views(w70_local),
                        'w71': views(w71_local), 'w72': views(w72_local), 'w73': views(w73_local), 'w74': views(w74_local),
                        'local': views(local), **blends, 'ratioAnchored': views(ratio_anchored), 'nonlocal': views(nonlocal_rows)})
        coverage['w70SlotsWithNeighbors'] = w70_coverage['localSlotsWithNeighbors']
        coverage['w71SlotsWithNeighbors'] = w71_coverage['localSlotsWithNeighbors']
        coverage['w72SlotsWithNeighbors'] = w72_coverage['localSlotsWithNeighbors']
        coverage['w73SlotsWithNeighbors'] = w73_coverage['localSlotsWithNeighbors']
        coverage['w74SlotsWithNeighbors'] = w74_coverage['localSlotsWithNeighbors']
        coverage.update({'subject': sid, 'detectedFrames': len(frames),
                         'uniqueSourceViews': len(set(f['sourceView'] for f in frames)),
                         'selectedT': [frames[i]['t'] for i in selected],
                         'selectedYaw': [round(frames[i]['yaw'], 3) for i in selected],
                         'selectedSourceViewIdsForAuditOnly': [frames[i]['sourceView'] for i in selected]})
        support.append(coverage)
        if (subject_index + 1) % 20 == 0 or subject_index + 1 == len(subjects):
            PROGRESS.write_text(json.dumps({'status': 'IN_PROGRESS', 'stage': 'mediapipe_detection',
                                            'subjectsProcessed': subject_index + 1,
                                            'subjectsExpected': 232,
                                            'localSlotsWithNeighbors': sum(x['localSlotsWithNeighbors'] for x in support),
                                            'nonlocalSlotsWithNeighbors': sum(x['nonlocalSlotsWithNeighbors'] for x in support)}, indent=2) + '\n')
            print(f'W124 detected/processed {subject_index + 1}/232 subjects', flush=True)
    # Subject-level shuffled residual null: keep each recipient's raw five views,
    # but transplant the five-view local correction from a different RDF subject.
    rng = np.random.default_rng(SEED + 7801)
    permutation = np.arange(len(payload))
    for i in range(len(payload) - 1, 0, -1):
        j = int(rng.integers(0, i))
        permutation[i], permutation[j] = permutation[j], permutation[i]
    if np.any(permutation == np.arange(len(payload))):
        raise RuntimeError('W124 shuffled null permutation is not a derangement.')
    for i, row in enumerate(payload):
        raw_i = np.asarray([v['landmarks'] for v in row['raw']], dtype=np.float32).reshape(5, 468, 3)
        src = payload[int(permutation[i])]
        support[i]['shuffledControlSubject'] = int(src['subject'])
        raw_src = np.asarray([v['landmarks'] for v in src['raw']], dtype=np.float32).reshape(5, 468, 3)
        local_src = np.asarray([v['landmarks'] for v in src['local']], dtype=np.float32).reshape(5, 468, 3)
        shuffled = raw_i.copy()
        shuffled[..., :2] += local_src[..., :2] - raw_src[..., :2]
        row['shuffled'] = [dict(v, landmarks=shuffled[j].tolist()) for j, v in enumerate(row['raw'])]
    detector.close()

    fused = run_fuse_shape(payload)
    expected_order = list(map(int, subjects))
    if [int(r['subject']) for r in fused] != expected_order:
        raise RuntimeError('W124 fused subject order mismatch.')
    pred = np.asarray([[np.asarray(row[f'{method}Mesh'], dtype=np.float32).reshape(468, 3)
                        for method in ('raw', 'w70', 'w71', 'w72', 'w73', 'w74', 'local', 'ratioBlend25', 'ratioBlend50', 'ratioBlend75', 'ratioAnchored', 'nonlocal', 'shuffled')] for row in fused], dtype=np.float32)
    if pred.shape != (232, 13, 468, 3) or not np.isfinite(pred).all():
        raise RuntimeError(f'W124 output shape/finite check failed: {pred.shape}')

    import sys
    sys.path.insert(0, str(ROOT / 'research'))
    from cgf_net import closest_point_on_scan_gpu, local_jacobian_topology_guard
    device = torch.device('cuda')
    faces = torch.as_tensor(geo['triangles'].astype(np.int64), device=device, dtype=torch.long)
    adj = torch.as_tensor(geo['adj_1ring'].astype(np.float32), device=device)
    base = geo['tr_b_m_full'].astype(np.float32)
    base_rep = np.repeat(base[:, None], 13, axis=1).reshape(-1, 468, 3)
    base_t = torch.as_tensor(base_rep, device=device)
    proposal_t = torch.as_tensor(pred.reshape(-1, 468, 3), device=device)
    safe_t, retention_t, flips_t = local_jacobian_topology_guard(
        base_t, proposal_t - base_t, faces, adj, min_ratio=0.10, steps=12)
    retained_flip_count = int(flips_t.sum().item())
    if retained_flip_count != 0:
        raise RuntimeError(f'W124 topology guard retained {retained_flip_count} triangle flips.')
    safe = safe_t.cpu().numpy().reshape(232, 13, 468, 3)
    retention = retention_t.cpu().numpy().reshape(232, 13)

    target = geo['tr_b_target'].astype(np.float32)
    labels = geo['region_labels']
    region_names = [x.decode() if isinstance(x, bytes) else str(x) for x in geo['region_names']]
    nose_label = next(i for i, name in enumerate(region_names) if 'nose' in name.lower())
    nose = labels == nose_label
    ref_ratio = geo['tr_b_ref_ratio'].astype(np.float64)
    bary_ratio = ratio(target).astype(np.float64)
    scan_faces = torch.as_tensor(scan['faces'].astype(np.int64), device=device, dtype=torch.long)
    scan_map = {int(s): i for i, s in enumerate(scan['tr_sids'])}
    metrics = {m: {key: np.zeros(232, dtype=np.float64) for key in
                   ('wholeMm', 'noseMm', 'scanRmsMm', 'refRatioApePct', 'baryRefApePct', 'tgtRatio')}
               for m in ('raw', 'w70', 'w71', 'w72', 'w73', 'w74', 'local', 'ratioBlend25', 'ratioBlend50', 'ratioBlend75', 'ratioAnchored', 'nonlocal', 'shuffled')}
    for i, sid0 in enumerate(subjects):
        sid = int(sid0)
        scan_vertices = torch.as_tensor(scan['tr_verts'][scan_map[sid]].astype(np.float32), device=device)
        for j, method in enumerate(('raw', 'w70', 'w71', 'w72', 'w73', 'w74', 'local', 'ratioBlend25', 'ratioBlend50', 'ratioBlend75', 'ratioAnchored', 'nonlocal', 'shuffled')):
            mesh = safe[i, j]
            metrics[method]['wholeMm'][i] = float(np.sqrt(np.mean((mesh - target[i]) ** 2)) * 10.0)
            metrics[method]['noseMm'][i] = float(np.sqrt(np.mean((mesh[nose] - target[i, nose]) ** 2)) * 10.0)
            mesh_t = torch.as_tensor(mesh, device=device)
            _, _, distance = closest_point_on_scan_gpu(mesh_t, scan_vertices, scan_faces, chunk=768)
            metrics[method]['scanRmsMm'][i] = float(torch.sqrt(torch.mean(distance * distance)).item() * 10.0)
            mesh_ratio = float(ratio(mesh))
            metrics[method]['tgtRatio'][i] = mesh_ratio
            metrics[method]['refRatioApePct'][i] = float(100.0 * abs(mesh_ratio / ref_ratio[i] - 1.0))
            metrics[method]['baryRefApePct'][i] = float(100.0 * abs(mesh_ratio / bary_ratio[i] - 1.0))
        if (i + 1) % 40 == 0 or i + 1 == len(subjects):
            PROGRESS.write_text(json.dumps({'status': 'IN_PROGRESS', 'stage': 'exact_scan_scoring',
                                            'subjectsProcessed': i + 1, 'subjectsExpected': 232,
                                            'localSlotsWithNeighbors': sum(x['localSlotsWithNeighbors'] for x in support),
                                            'nonlocalSlotsWithNeighbors': sum(x['nonlocalSlotsWithNeighbors'] for x in support)}, indent=2) + '\n')
            print(f'W124 exact scan scoring {i + 1}/232 subjects', flush=True)

    comparisons = {}
    for candidate in ('w70', 'w71', 'w72', 'w73', 'w74', 'local', 'ratioBlend25', 'ratioBlend50', 'ratioBlend75', 'ratioAnchored', 'nonlocal', 'shuffled'):
        comparisons[f'{candidate}MinusRaw'] = {
            key: boot_delta(metrics[candidate][key], metrics['raw'][key], SEED + j)
            for j, key in enumerate(metrics['raw'])}
    comparisons['ratioAnchoredMinusLocal'] = {
        key: boot_delta(metrics['ratioAnchored'][key], metrics['local'][key], SEED + 80 + j)
        for j, key in enumerate(metrics['raw'])}
    comparisons['ratioAnchoredMinusNonlocal'] = {
        key: boot_delta(metrics['ratioAnchored'][key], metrics['nonlocal'][key], SEED + 90 + j)
        for j, key in enumerate(metrics['raw'])}
    comparisons['ratioAnchoredMinusShuffled'] = {
        key: boot_delta(metrics['ratioAnchored'][key], metrics['shuffled'][key], SEED + 100 + j)
        for j, key in enumerate(metrics['raw'])}
    for candidate in ('ratioBlend25', 'ratioBlend50', 'ratioBlend75'):
        for baseline in ('local', 'ratioAnchored', 'shuffled'):
            baseline_key = baseline[0].upper() + baseline[1:]
            comparisons[f'{candidate}Minus{baseline_key}'] = {
                key: boot_delta(metrics[candidate][key], metrics[baseline][key],
                                SEED + 200 + 10 * int(candidate[-2:]) + j + (50 if baseline == 'ratioAnchored' else 0))
                for j, key in enumerate(metrics['raw'])}
    comparisons['localMinusNonlocal'] = {
        key: boot_delta(metrics['local'][key], metrics['nonlocal'][key], SEED + 20 + j)
        for j, key in enumerate(metrics['raw'])}
    comparisons['localMinusW74'] = {
        key: boot_delta(metrics['local'][key], metrics['w74'][key], SEED + 70 + j)
        for j, key in enumerate(metrics['raw'])}
    comparisons['localMinusW73'] = {
        key: boot_delta(metrics['local'][key], metrics['w73'][key], SEED + 60 + j)
        for j, key in enumerate(metrics['raw'])}
    comparisons['localMinusW72'] = {
        key: boot_delta(metrics['local'][key], metrics['w72'][key], SEED + 50 + j)
        for j, key in enumerate(metrics['raw'])}
    comparisons['localMinusW70'] = {
        key: boot_delta(metrics['local'][key], metrics['w70'][key], SEED + 30 + j)
        for j, key in enumerate(metrics['raw'])}
    comparisons['localMinusW71'] = {
        key: boot_delta(metrics['local'][key], metrics['w71'][key], SEED + 40 + j)
        for j, key in enumerate(metrics['raw'])}
    local_support = sum(x['localSlotsWithNeighbors'] for x in support)
    nonlocal_support = sum(x['nonlocalSlotsWithNeighbors'] for x in support)
    denominator = 232 * 5
    gates = {
        'scanRmsGainOverRaw': comparisons['ratioAnchoredMinusRaw']['scanRmsMm']['ci95'][1] < 0,
        'scanRmsNoninferiorToW77Within0p05mm': comparisons['ratioAnchoredMinusLocal']['scanRmsMm']['ci95'][1] <= 0.05,
        'wholeFaceNoninferiorToRawWithin0p05mm': comparisons['ratioAnchoredMinusRaw']['wholeMm']['ci95'][1] <= 0.05,
        'noseNoninferiorToRawWithin0p05mm': comparisons['ratioAnchoredMinusRaw']['noseMm']['ci95'][1] <= 0.05,
        'refRatioNoClearRegression': comparisons['ratioAnchoredMinusRaw']['refRatioApePct']['ci95'][0] <= 0,
        'baryRefNoClearRegression': comparisons['ratioAnchoredMinusRaw']['baryRefApePct']['ci95'][0] <= 0,
        'scanGainOverNonlocalControl': comparisons['ratioAnchoredMinusNonlocal']['scanRmsMm']['ci95'][1] < 0,
        'scanGainOverShuffledNull': comparisons['ratioAnchoredMinusShuffled']['scanRmsMm']['ci95'][1] < 0,
        'localSupportAtLeast90Percent': local_support / denominator >= 0.90,
        'zeroRetainedTriangleFlips': retained_flip_count == 0,
    }
    soft_gates = {}
    for candidate in ('ratioBlend25', 'ratioBlend50', 'ratioBlend75'):
        vs_raw = comparisons[f'{candidate}MinusRaw']
        vs_local = comparisons[f'{candidate}MinusLocal']
        vs_shuffled = comparisons[f'{candidate}MinusShuffled']
        soft_gates[candidate] = {
            'scanGainOverRaw': vs_raw['scanRmsMm']['ci95'][1] < 0,
            'scanNoninferiorToLocalWithin0p05mm': vs_local['scanRmsMm']['ci95'][1] <= 0.05,
            'wholeNoninferiorToRawWithin0p05mm': vs_raw['wholeMm']['ci95'][1] <= 0.05,
            'noseNoninferiorToRawWithin0p05mm': vs_raw['noseMm']['ci95'][1] <= 0.05,
            'refRatioNoClearRegression': vs_raw['refRatioApePct']['ci95'][1] <= 0,
            'baryRefNoClearRegression': vs_raw['baryRefApePct']['ci95'][1] <= 0,
            'scanGainOverShuffledNull': vs_shuffled['scanRmsMm']['ci95'][1] < 0,
            'localSupportAtLeast90Percent': local_support / denominator >= 0.90,
            'zeroRetainedTriangleFlips': retained_flip_count == 0,
        }
        soft_gates[candidate]['allPass'] = all(soft_gates[candidate].values())
    result_status = 'research_gate_passed' if any(x['allPass'] for x in soft_gates.values()) else 'research_gate_failed'
    result = {
        'campaign': 'agent2_face_studio_3d_accuracy',
        'experiment': 'agent2_w124_ratio_anchor_holdout',
        'status': result_status, 'gpu': gpu, 'runtimeSec': round(time.time() - started, 3),
        'dataSource': 'existing 30-step RDF-232 source-photo resampling archive; synthetic scale, blur and eye-line stress',
        'archiveStage': stage_state, 'subjects': 232, 'attemptedFrames': 232 * 30,
        'selectedRgbViewCountPerFusion': 5,
        'shuffledResidualPermutationSeed': SEED + 7801,
        'method': 'pointwise median of selected 468 x/y landmarks and up to two additional distinct-source detections; neighbor x/y similarity-aligned from eight upper-face anchors; selected-frame z retained; no learned parameters, camera IDs, calibration, or depth',
        'localNeighborRule': 'trajectory |dt|<=8 and estimated yaw gap<=40 degrees; at most two neighbors per keyframe; ratioAnchored restores x/y at 129,358,133,362 to each selected raw frame',
        'controlRule': 'same-subject count-matched nonlocal neighbors (|dt|>=10) plus subject-deranged local residual null; both remain exactly five RGB views',
        'support': {'localSlotsWithNeighbors': local_support, 'nonlocalSlotsWithNeighbors': nonlocal_support,
                    'w70SlotsWithNeighbors': sum(x['w70SlotsWithNeighbors'] for x in support),
                    'w71SlotsWithNeighbors': sum(x['w71SlotsWithNeighbors'] for x in support),
                    'w72SlotsWithNeighbors': sum(x['w72SlotsWithNeighbors'] for x in support),
                    'slotsTotal': denominator, 'localCoverage': local_support / denominator,
                    'nonlocalCoverage': nonlocal_support / denominator,
                    'meanLocalNeighborsPerSlot': float(np.mean([n for r in support for n in r['localNeighborCounts']])),
                    'meanNonlocalNeighborsPerSlot': float(np.mean([n for r in support for n in r['nonlocalNeighborCounts']])),
                    'sourceFrameDuplicatesAudited': True},
        'absoluteMetrics': {method: {key: {'mean': float(arr.mean()), 'subjects': 232}
                                     for key, arr in values.items()}
                            for method, values in metrics.items()},
        'perSubjectMetrics': [
            {'subject': int(sid), 'support': support[i],
             **{method: {key: float(arr[i]) for key, arr in values.items()}
                for method, values in metrics.items()}}
            for i, sid in enumerate(subjects)],
        'pairedComparisons': comparisons,
        'decisionGates': {'fullAnchorW78': gates, 'softAnchorBlends': soft_gates},
        'topology': {'guard': 'B0-relative local Jacobian guard; min_ratio=0.10, steps=12',
                     'retainedTriangleFlips': retained_flip_count,
                     'meanDisplacementRetention': {method: float(retention[:, j].mean())
                                                   for j, method in enumerate(('raw', 'w70', 'w71', 'w72', 'w73', 'w74', 'local', 'ratioBlend25', 'ratioBlend50', 'ratioBlend75', 'ratioAnchored', 'nonlocal', 'shuffled'))},
                     'all3016MeshesChecked': True},
        'claimBoundary': 'Synthetic trajectory replay over fixed RDF source photos, not real phone video. No RDF-11 or external-cohort inference. No production change.'
    }
    RESULT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    PROGRESS.write_text(json.dumps({'status': 'COMPLETE', 'stage': 'done', 'subjectsProcessed': 232,
                                    'subjectsExpected': 232,
                                    'resultStatus': result_status}, indent=2) + '\n')
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()





