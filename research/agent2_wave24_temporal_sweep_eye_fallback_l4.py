"""Re-detect selected 30-frame sweep views with iris landmarks; evaluate Wave 18."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer'
sys.path.insert(0, str(ROOT / 'research'))
sys.path.insert(0, str(ROOT / 'scripts/agent2_colab'))
import agent2_wave17_bilateral_iris_l4 as wave17
from cgf_net import closest_point_on_scan_gpu, local_jacobian_topology_guard

NBOOT = 10000
ANCHORS = np.asarray((129, 358, 133, 362), np.int64)
POLICIES = ('uniform', 'det', 'cond')


def paired(candidate, baseline, seed):
    d = np.asarray(candidate, np.float64) - np.asarray(baseline, np.float64)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(d), (NBOOT, len(d)))
    ci = np.quantile(d[ix].mean(axis=1), (.025, .975))
    return {'meanCandidateMinusBaseline': float(d.mean()), 'ci95': [float(x) for x in ci],
            'subjects': len(d), 'bootstrapResamples': NBOOT}


def ratio(points):
    return np.linalg.norm(points[..., 0, :] - points[..., 1, :], axis=-1) / np.maximum(
        np.linalg.norm(points[..., 2, :] - points[..., 3, :], axis=-1), 1e-8)


def make_frame(image, t):
    phase = t / 29.
    scale = .90 + .20 * (.5 + .5 * np.sin(2 * np.pi * phase + .4))
    h, w = image.shape[:2]
    nw, nh = max(2, int(w * scale)), max(2, int(h * scale))
    resized = cv2.resize(image, (nw, nh))
    canvas = np.full_like(image, 127)
    x, y = (w - nw) // 2, (h - nh) // 2
    if x >= 0 and y >= 0:
        canvas[y:y + nh, x:x + nw] = resized
    else:
        canvas[:] = resized[max(0, -y):max(0, -y) + h, max(0, -x):max(0, -x) + w]
    blur, blink = t in (5, 6, 17, 18, 26), t in (10, 11, 24)
    if blink:
        cy = int(h * .43)
        y0, y1 = max(0, cy - 4), min(h, cy + 4)
        x0, x1 = int(w * .22), int(w * .78)
        canvas[y0:y1, x0:x1] = cv2.GaussianBlur(canvas[y0:y1, x0:x1], (7, 7), 2)
    if blur:
        canvas = cv2.GaussianBlur(canvas, (9, 9), 2.4)
    return canvas


def stage_inputs(infos):
    manifest_specs = (
        ('rdf232', ROOT / 'agent2_wave5_rdf232_data', 'agent2_wave5_rdf232_condition_sweep_result.json',
         'agent2_wave5_rdf232_condition_fuseshape_output.json'),
        ('rdf11', ROOT / 'agent2_wave5_data', 'agent2_wave5_rdf11_condition_guarded_result.json',
         'agent2_wave5_rdf11_condition_fuseshape_output.json'))
    detector = mp.tasks.vision.FaceLandmarker.create_from_options(mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT / 'public/models/face_landmarker.task')),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=1,
        output_face_blendshapes=True, output_facial_transformation_matrixes=False))
    specs, validation, cached_meshes = [], {}, {}
    try:
        for short, data_dir, result_name, replay_name in manifest_specs:
            result = json.loads((OUT / result_name).read_text())
            diagnostics = {int(r['subject']): r for r in result['frameDiagnostics']}
            saved = {int(r['subject']): r for r in json.loads((OUT / replay_name).read_text())}
            manifest = json.loads((data_dir / 'manifest.json').read_text())
            paths = json.loads((data_dir / 'trajectory_paths.json').read_text())
            manifest_rows = {int(r['subject']): r for r in manifest['rows']}
            info = infos[short]
            for sid0 in info['identity']:
                sid = int(str(sid0).rsplit('_', 1)[1])
                diag, source = diagnostics[sid], manifest_rows[sid]
                by_view = {int(p['view']): p for p in source['photos']}
                frame_cache = {}
                for policy in POLICIES:
                    time_key = {'uniform': 'uniformT', 'det': 'detT', 'cond': 'conditionT'}[policy]
                    times = [int(x) for x in diag[time_key]]
                    views, sizes, max_landmark_diff = [], [], 0.
                    for vi, t in enumerate(times):
                        if t not in frame_cache:
                            view_id = int(paths[str(sid)][t])
                            img = cv2.imread(str(data_dir / 'captures' / str(sid) / f'{view_id}.png'))
                            if img is None:
                                raise RuntimeError(f'missing synthetic source image {short}/{sid}/{view_id}')
                            canvas = make_frame(img, t)
                            det = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                           data=cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)))
                            if not det.face_landmarks:
                                raise RuntimeError(f'no face detection on selected frame {short}/{sid}/t{t}')
                            h, w = canvas.shape[:2]
                            lm = np.asarray([[p.x * w, p.y * h, p.z * w]
                                             for p in det.face_landmarks[0]], np.float32)
                            if lm.shape[0] < 478:
                                raise RuntimeError(f'iris landmarks absent: {short}/{sid}/t{t}, {lm.shape[0]} points')
                            frame_cache[t] = (lm[:478], w, h)
                        lm, w, h = frame_cache[t]
                        old = np.asarray(saved[sid][policy][vi]['landmarks'], np.float32)
                        if old.shape != (468, 3):
                            raise RuntimeError(f'cached 468-point input mismatch: {short}/{sid}/{policy}/{vi}')
                        max_landmark_diff = max(max_landmark_diff, float(np.max(np.abs(lm[:468] - old))))
                        views.append(lm)
                        sizes.append([w, h])
                    if max_landmark_diff > 1e-3:
                        raise RuntimeError(f're-detection drift {max_landmark_diff:.6g}px: {short}/{sid}/{policy}')
                    specs.append({'cohort': short, 'subject': str(sid0), 'policy': policy,
                                  'selectedFrameTimes': times, 'sizes': sizes,
                                  'views': np.asarray(views, dtype='<f4')})
                    key = f'{short}/{sid}/{policy}'
                    validation[key] = max_landmark_diff
                    cached_meshes[key] = np.asarray(saved[sid][policy + 'Mesh'], np.float32).reshape(468, 3)
            print(f'redetected selected {short} views: {len(info["identity"])} subjects', flush=True)
    finally:
        detector.close()

    ext = infos['3dwf']
    for i, sid in enumerate(ext['identity']):
        specs.append({'cohort': '3dwf', 'subject': str(sid), 'policy': 'fixed5',
                      'selectedFrameTimes': None, 'sizes': np.asarray(ext['sizes'][i], np.int32).tolist(),
                      'views': np.asarray(ext['raw'][i], dtype='<f4')})
    payload = OUT / 'agent2_wave24_temporal_sweep_inputs.f32'
    meta = OUT / 'agent2_wave24_temporal_sweep_inputs.json'
    chunks, rows, cursor = [], [], 0
    for item in specs:
        views = item.pop('views')
        block = views.tobytes()
        rows.append({**item, 'offsetBytes': cursor, 'nViews': len(views), 'landmarkCount': int(views.shape[1])})
        chunks.append(block)
        cursor += len(block)
    payload.write_bytes(b''.join(chunks))
    meta.write_text(json.dumps(rows, separators=(',', ':')))
    return payload, meta, rows, validation, cached_meshes


def run_fusion(payload, meta, rows):
    runner = OUT / 'agent2_wave24_temporal_sweep_runner.mjs'
    output = OUT / 'agent2_wave24_temporal_sweep_fused.f32'
    timing_path = OUT / 'agent2_wave24_temporal_sweep_timing.json'
    runner.write_text(r'''import{createServer}from'vite';import{readFile,writeFile}from'node:fs/promises';import{performance}from'node:perf_hooks';const rows=JSON.parse(await readFile(process.argv[2],'utf8')),src=await readFile(process.argv[3]);const s=await createServer({configFile:false,root:process.cwd(),server:{middlewareMode:true},appType:'custom',logLevel:'error'});try{const{fuseShape,distanceFromIris}=await s.ssrLoadModule('/src/reconstruct/fusion.ts');const{thaiProfilePrior,THIN_PRIOR_DEPTH}=await s.ssrLoadModule('/src/reconstruct/populationPrior.ts');const wave5opts={priorShape:thaiProfilePrior(),priorDepth:THIN_PRIOR_DEPTH};const blocks=[],times=[];let total=0;for(const r of rows){const views=[];let off=r.offsetBytes;for(let v=0;v<r.nViews;v++){const n=r.landmarkCount*3,block=src.subarray(off,off+n*4);off+=n*4;views.push({landmarks:new Float32Array(block.buffer,block.byteOffset,n).slice(),width:r.sizes[v][0],height:r.sizes[v][1],weight:1})}const opts=r.cohort==='3dwf'?{}:wave5opts;const t=performance.now();const meshViews=r.cohort==='3dwf'?views:views.map(x=>({...x,landmarks:x.landmarks.slice(0,1404)}));const base=fuseShape(meshViews,{perspective:false,...opts}).positions;const lifted=views.map(x=>{const current=distanceFromIris(x.landmarks,x.width,x.height);if(current===null)return x;const dias=[];for(const c of [468,473]){const dist=(a,b)=>Math.hypot((x.landmarks[a*3]-x.landmarks[b*3])*x.width,(x.landmarks[a*3+1]-x.landmarks[b*3+1])*x.height);const d=Math.max(dist(c+1,c+3),dist(c+2,c+4));if(Number.isFinite(d)&&d>1)dias.push(d)}if(!dias.length)return x;const mean=dias.reduce((a,b)=>a+b,0)/dias.length,perEye=dias.map(d=>current*mean/d);const aperture=[Math.abs(x.landmarks[478]-x.landmarks[436]),Math.abs(x.landmarks[1159]-x.landmarks[1123])];const eye=aperture[1]>aperture[0]?1:0;return{...x,landmarks:r.cohort==='3dwf'?x.landmarks:x.landmarks.slice(0,1404),distanceCm:2*perEye[eye]}});const candidate=fuseShape(lifted,{perspective:true,...opts}).positions;times.push(performance.now()-t);for(const p of [base,candidate]){blocks.push(Buffer.from(Float32Array.from(p).buffer));total+=468*3*4}}await writeFile(process.argv[4],Buffer.concat(blocks,total));times.sort((a,b)=>a-b);await writeFile(process.argv[5],JSON.stringify({rows:rows.length,p50Ms:times[Math.floor(times.length*.5)],p95Ms:times[Math.floor(times.length*.95)],maxMs:times.at(-1)}))}finally{await s.close()}''')
    import subprocess
    subprocess.run(['node', str(runner), str(meta), str(payload), str(output), str(timing_path)], cwd=ROOT, check=True)
    expected = len(rows) * 2 * 468 * 3 * 4
    if output.stat().st_size != expected:
        raise RuntimeError(f'fusion output size {output.stat().st_size} != {expected}')
    pred = np.memmap(output, mode='r', dtype='<f4', shape=(len(rows), 2, 468, 3))
    return np.asarray(pred).copy(), json.loads(timing_path.read_text())


def guard(pred, rows, infos):
    safe = np.empty_like(pred)
    report = {}
    for short in ('rdf232', 'rdf11', '3dwf'):
        cohort = infos[short]
        ix = [i for i, r in enumerate(rows) if r['cohort'] == short]
        subj = {str(s): i for i, s in enumerate(cohort['identity'])}
        faces = torch.as_tensor(cohort['faces'], device='cuda', dtype=torch.long)
        adj = torch.as_tensor(cohort['adj'], device='cuda', dtype=torch.float32)
        pre, post, retention = [0, 0], [0, 0], [[], []]
        for start in range(0, len(ix), 16):
            batch = ix[start:start + 16]
            base_np = np.stack([cohort['b0'][subj[rows[j]['subject']]] for j in batch])
            base = torch.as_tensor(base_np, device='cuda', dtype=torch.float32)
            for m in range(2):
                cand = torch.as_tensor(pred[batch, m], device='cuda', dtype=torch.float32)
                n0 = torch.cross(base[:, faces[:, 1]] - base[:, faces[:, 0]],
                                 base[:, faces[:, 2]] - base[:, faces[:, 0]], dim=-1)
                n1 = torch.cross(cand[:, faces[:, 1]] - cand[:, faces[:, 0]],
                                 cand[:, faces[:, 2]] - cand[:, faces[:, 0]], dim=-1)
                pre[m] += int(((n0 * n1).sum(-1) <= 0).sum().item())
                mesh, ret, flips = local_jacobian_topology_guard(base, cand - base, faces, adj,
                                                                 min_ratio=.10, steps=12)
                post[m] += int(flips.sum().item())
                retention[m].extend(ret.detach().cpu().tolist())
                safe[batch, m] = mesh.detach().cpu().numpy()
        if any(post):
            raise RuntimeError(f'{short} retained topology flips: {post}')
        report[short] = {'preGuardFlips': {'off': pre[0], 'candidate': pre[1]},
                         'retainedFlips': {'off': post[0], 'candidate': post[1]},
                         'meanDisplacementRetention': {'off': float(np.mean(retention[0])),
                                                       'candidate': float(np.mean(retention[1]))}}
    return safe, report


def metrics_for(short, rows, safe, infos):
    cohort = infos[short]
    ids = {str(s): i for i, s in enumerate(cohort['identity'])}
    out = {}
    if short == '3dwf':
        return out
    region = cohort['region'] == 3
    scans = []
    sf = torch.as_tensor(cohort['scanFaces'], device='cuda', dtype=torch.long)
    for j, row in enumerate(rows):
        if row['cohort'] != short:
            continue
        si = ids[row['subject']]
        target = cohort['target'][si]
        rt = float(ratio(target[ANCHORS]))
        result = {}
        for m, name in enumerate(('off', 'candidate')):
            mesh = safe[j, m]
            pr = float(ratio(mesh[ANCHORS]))
            result[name] = {
                'whole': float(np.sqrt(np.mean(np.sum(((mesh - target) * 10) ** 2, axis=-1)))),
                'nose': float(np.sqrt(np.mean(np.sum(((mesh[region] - target[region]) * 10) ** 2, axis=-1)))),
                'refRatioApe': float(100 * abs(pr / cohort['refs'][si] - 1)),
                'baryRefApe': float(100 * abs(pr / rt - 1)), 'tgtRatio': pr}
            scan_i = cohort['scanMap'][int(row['subject'].rsplit('_', 1)[1])]
            cloud = torch.as_tensor(cohort['scanVerts'][scan_i], device='cuda', dtype=torch.float32)
            p = torch.as_tensor(mesh, device='cuda', dtype=torch.float32)
            _, _, d = closest_point_on_scan_gpu(p, cloud, sf, chunk=768)
            result[name]['exactScanMm'] = float(torch.sqrt(torch.mean(d * d)).item() * 10)
        out[j] = result
    return out


def summarize_rdf(short, policies, rows, values):
    cohort = [i for i, r in enumerate(rows) if r['cohort'] == short]
    by_policy = {p: {rows[i]['subject']: i for i in cohort if rows[i]['policy'] == p} for p in policies}
    subjects = sorted(by_policy[policies[0]])
    report = {}
    metric_names = ('whole', 'nose', 'exactScanMm', 'refRatioApe', 'baryRefApe')
    for policy in policies:
        within = {}
        for m, metric in enumerate(metric_names):
            within[metric] = paired([values[by_policy[policy][s]]['candidate'][metric] for s in subjects],
                                    [values[by_policy[policy][s]]['off'][metric] for s in subjects],
                                    20262400 + m + len(policy))
        within['meanCandidateTgtRatio'] = float(np.mean([values[by_policy[policy][s]]['candidate']['tgtRatio'] for s in subjects]))
        within['meanOffTgtRatio'] = float(np.mean([values[by_policy[policy][s]]['off']['tgtRatio'] for s in subjects]))
        report[policy] = {'candidateMinusSamePolicyOff': within}
    for policy in policies[1:]:
        comp = {}
        for m, metric in enumerate(metric_names):
            comp[metric] = paired([values[by_policy[policy][s]]['candidate'][metric] for s in subjects],
                                  [values[by_policy[policies[0]][s]]['candidate'][metric] for s in subjects],
                                  20262500 + m + len(policy))
        report[f'{policy}Minus{policies[0]}Candidate'] = comp
    return report


def main():
    start = time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Wave 24 requires NVIDIA L4')
    infos = wave17.load_cohorts()
    payload, meta, rows, validation, cached_meshes = stage_inputs(infos)
    pred, timing = run_fusion(payload, meta, rows)
    cached_mesh_diff = {}
    for j, row in enumerate(rows):
        if row['cohort'] == '3dwf':
            continue
        sid = int(row['subject'].rsplit('_', 1)[1])
        key = f"{row['cohort']}/{sid}/{row['policy']}"
        cached_mesh_diff[key] = float(np.max(np.abs(pred[j, 0] - cached_meshes[key])))
    if max(cached_mesh_diff.values()) > 1e-3:
        raise RuntimeError(f'Wave5 off replay mismatch exceeds 1e-3: {max(cached_mesh_diff.values())}')
    safe, topology = guard(pred, rows, infos)
    rdf232_values = metrics_for('rdf232', rows, safe, infos)
    rdf11_values = metrics_for('rdf11', rows, safe, infos)
    rdf232 = summarize_rdf('rdf232', POLICIES, rows, rdf232_values)
    rdf11 = summarize_rdf('rdf11', POLICIES, rows, rdf11_values)
    ext = infos['3dwf']
    ext_ix = [i for i, r in enumerate(rows) if r['cohort'] == '3dwf']
    ext_models = {'B0': ext['b0'], 'wave24Fixed5EyeFallback': np.stack([safe[i, 1] for i in ext_ix])}
    ext_summary, _ = wave17.external_score.summarize_surface(ext_models, ext['manifest']['rows'], ext['faces'])
    ext_off_diff = float(max(np.max(np.abs(pred[i, 0] - infos['3dwf']['b0'][j]))
                             for j, i in enumerate(i for i, r in enumerate(rows) if r['cohort'] == '3dwf')))
    if ext_off_diff > 1e-4:
        raise RuntimeError(f'3DWF perspective-off fusion mismatch from cached B0: {ext_off_diff}')
    result = {'experiment':'agent2_wave24_30frame_sweep_with_wave18_iris_fallback',
      'protocol':'recreate exact Wave5 synthetic 30-frame path and selected uniform, determinant, and condition frames; rerun MediaPipe on only those selected frames to retain all 478 landmarks and verify the first 468 against the cached Wave5 detections within 1e-3 px; Wave5 exact population-prior fuseShape; Wave18 beta=1 larger-eyelid-aperture iris distance; same selected inputs for off/candidate; RDF232 subject bootstrap 10000; RDF11 locked and external 3DWF evaluation-only; B0 topology guard',
      'sourceCaveat':'synthetic temporal resampling of fixed source photos with scripted scale, blur, and eye-line occlusion; not captured phone video',
      'selectedViewRedetectionMaxAbsPx':validation,'wave5RawOffMeshReplayMaxAbsDifference':max(cached_mesh_diff.values()),
      'wave5RawOffMeshReplayMaxAbsDifferenceBySubjectPolicy':cached_mesh_diff,'3dwfPerspectiveOffMaxAbsDifferenceFromCachedB0':ext_off_diff,
      'rdf232':rdf232,'lockedRdf11':rdf11,'external3dwfFixedFiveView':ext_summary['wave24Fixed5EyeFallback'],
      'topology':topology,'timing':timing,'gpuName':torch.cuda.get_device_name(0),'runtimeSec':time.time()-start}
    path = OUT / 'agent2_wave24_temporal_sweep_eye_fallback_result.json'
    path.write_text(json.dumps(result, indent=2)); print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()

