"""Nested RDF-232 selection of MAD winsorization for one-pass iris-distance lift."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer'
sys.path.insert(0, str(ROOT / 'research'))
sys.path.insert(0, str(ROOT / 'scripts/agent2_colab'))
from cgf_net import closest_point_on_scan_gpu, local_jacobian_topology_guard
import score_3dwf_l4 as external_score

KAPPAS = (1., 1.5, 2., 3., None)
NBOOT = 10000
ANCHORS = np.asarray((129, 358, 133, 362), np.int64)


def param_key(kappa):
    return 'none' if kappa is None else f'{kappa:g}'


def ratio(p):
    return np.linalg.norm(p[..., 0, :] - p[..., 1, :], axis=-1) / np.linalg.norm(p[..., 2, :] - p[..., 3, :], axis=-1)


def boot(candidate, baseline, seed):
    d = np.asarray(candidate, np.float64) - np.asarray(baseline, np.float64)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(d), size=(NBOOT, len(d)))
    ci = np.quantile(d[ix].mean(axis=1), (.025, .975))
    return {'meanCandidateMinusB0': float(d.mean()), 'ci95': [float(x) for x in ci],
            'subjects': int(len(d)), 'bootstrapResamples': NBOOT}


def load_cohorts():
    geo = np.load(ROOT / 'research-data/cgf-geometric-cache.npz', allow_pickle=False)
    scan = np.load(ROOT / 'artifacts/v9_campaign/rdf_5023_scan_cache.npz', allow_pickle=False)
    infos = {}
    for short, name, data_file, fuse_file, subject_key, target_key, ref_key, scan_key, scan_ids_key in (
        ('rdf232', 'RDF-232', 'agent2_wave1_flip_tta_rdf232_landmarks.npz',
         'agent2_wave1_flip_tta_rdf232_fuseshape.npz', 'tr_b_subject', 'tr_b_target', 'tr_b_ref_ratio', 'tr_verts', 'tr_sids'),
        ('rdf11', 'RDF-11', 'agent2_wave1_flip_tta_rdf11_landmarks.npz',
         'agent2_wave1_flip_tta_rdf11_fuseshape.npz', 'va_b_subject', 'va_b_target', 'va_b_ref_ratio', 'va_verts', 'va_sids')):
        data = np.load(OUT / data_file, allow_pickle=False)
        fused = np.load(OUT / fuse_file, allow_pickle=False)
        subjects = geo[subject_key].astype(int)
        landmark_map = {str(s): i for i, s in enumerate(data['identity'].astype(str))}
        identity = np.asarray([f'{short}_{int(s):03d}' for s in subjects])
        order = [landmark_map[s] for s in identity]
        b0_map = {int(str(s).rsplit('_', 1)[1]): fused['raw_b0'][i] for i, s in enumerate(fused['identity'])}
        infos[short] = {'name': name, 'identity': identity, 'raw': data['raw_l4'][order], 'sizes': data['view_sizes'][order],
            'b0': np.stack([b0_map[int(s)] for s in subjects]), 'faces': fused['triangles'], 'adj': geo['adj_1ring'],
            'region': geo['region_labels'], 'target': geo[target_key], 'refs': geo[ref_key],
            'scanVerts': scan[scan_key], 'scanFaces': scan['faces'],
            'scanMap': {int(s): i for i, s in enumerate(scan[scan_ids_key].astype(int))}}

    data = np.load(OUT / 'agent2_wave1_flip_tta_3dwf_landmarks.npz', allow_pickle=False)
    fused = np.load(OUT / 'agent2_wave1_flip_tta_3dwf_fuseshape.npz', allow_pickle=False)
    if not np.array_equal(data['identity'].astype(str), fused['identity'].astype(str)):
        raise RuntimeError('3DWF input and baseline identity order differs')
    manifest = json.loads((external_score.DATA / 'five_view_auxiliary_manifest.json').read_text())
    if manifest.get('evaluationOnly') is not True:
        raise RuntimeError('3DWF is not marked evaluation-only')
    infos['3dwf'] = {'name': '3DWF evaluation-only', 'identity': data['identity'].astype(str),
        'raw': data['raw_l4'], 'sizes': data['view_sizes'], 'b0': fused['raw_b0'],
        'faces': fused['triangles'], 'adj': geo['adj_1ring'], 'manifest': manifest}
    return infos


def stage_inputs(infos):
    specs, chunks, cursor = [], [], 0
    for short, info in infos.items():
        for i, sid in enumerate(info['identity']):
            block = np.asarray(info['raw'][i], dtype='<f4').tobytes()
            specs.append({'cohort': short, 'subject': str(sid), 'offsetBytes': cursor,
                          'sizes': np.asarray(info['sizes'][i], np.int32).tolist()})
            chunks.append(block)
            cursor += len(block)
    payload = OUT / 'agent2_wave16_mad_distance_inputs.f32'
    meta = OUT / 'agent2_wave16_mad_distance_inputs.json'
    payload.write_bytes(b''.join(chunks))
    meta.write_text(json.dumps(specs, separators=(',', ':')))
    return payload, meta, specs


def run_fusion(payload, meta, specs):
    runner = OUT / 'agent2_wave16_mad_distance_runner.mjs'
    output = OUT / 'agent2_wave16_mad_distance_fused.f32'
    timing_path = OUT / 'agent2_wave16_mad_distance_timing.json'
    runner.write_text(r'''import{createServer}from'vite';import{readFile,writeFile}from'node:fs/promises';import{performance}from'node:perf_hooks';const rows=JSON.parse(await readFile(process.argv[2],'utf8')),src=await readFile(process.argv[3]);const kappas=[1,1.5,2,3,null];const server=await createServer({configFile:false,root:process.cwd(),server:{middlewareMode:true},appType:'custom',logLevel:'error'});try{const{fuseShape,distanceFromIris}=await server.ssrLoadModule('/src/reconstruct/fusion.ts');const blocks=[],timings=[];let total=0;for(let i=0;i<rows.length;i++){const r=rows[i],views=[];for(let v=0;v<5;v++){const n=478*3,off=r.offsetBytes+v*n*4;views.push({landmarks:new Float32Array(src.buffer,src.byteOffset+off,n).slice(),width:r.sizes[v][0],height:r.sizes[v][1],weight:1})}const off=fuseShape(views,{perspective:false}).positions;const ds=views.map(x=>distanceFromIris(x.landmarks,x.width,x.height));const valid=ds.filter(x=>x!==null).sort((a,b)=>a-b);const med=valid.length?valid[Math.floor(valid.length/2)]:null;const deviations=valid.map(d=>Math.abs(d-med)).sort((a,b)=>a-b);const mad=deviations.length?deviations[Math.floor(deviations.length/2)]:null;const ms=[];const preds=[Float32Array.from(off)];for(const kappa of kappas){const t=performance.now();const lifted=views.map((x,j)=>{const raw=ds[j];if(kappa===null||med===null||mad===null)return raw===null?x:{...x,distanceCm:2*raw};const d=raw===null?med:med+Math.max(-kappa*mad,Math.min(kappa*mad,raw-med));return{...x,distanceCm:2*d}});const p=fuseShape(lifted,{perspective:true}).positions;ms.push(performance.now()-t);preds.push(Float32Array.from(p))}timings.push({cohort:r.cohort,subject:r.subject,ms});for(const p of preds){blocks.push(Buffer.from(p.buffer));total+=468*3*4}}await writeFile(process.argv[4],Buffer.concat(blocks,total));await writeFile(process.argv[5],JSON.stringify(timings))}finally{await server.close()}''')
    subprocess.run(['node', str(runner), str(meta), str(payload), str(output), str(timing_path)], cwd=ROOT, check=True)
    expected = len(specs) * 6 * 468 * 3 * 4
    if output.stat().st_size != expected:
        raise RuntimeError(f'fused output bytes {output.stat().st_size} != {expected}')
    pred = np.memmap(output, mode='r', dtype='<f4', shape=(len(specs), 6, 468, 3))
    return np.asarray(pred).copy(), json.loads(timing_path.read_text())


def guard_all(pred, specs, infos):
    dev = torch.device('cuda')
    safe = np.empty_like(pred)
    audit = {}
    for short, info in infos.items():
        ix = [i for i, r in enumerate(specs) if r['cohort'] == short]
        index = {str(s): i for i, s in enumerate(info['identity'])}
        faces = torch.as_tensor(info['faces'], device=dev, dtype=torch.long)
        adj = torch.as_tensor(info['adj'], device=dev, dtype=torch.float32)
        pre, retained, retention = [0] * 6, [0] * 6, [[] for _ in range(6)]
        for start in range(0, len(ix), 16):
            batch = ix[start:start+16]
            base_np = np.stack([info['b0'][index[specs[j]['subject']]] for j in batch])
            base = torch.as_tensor(base_np, device=dev, dtype=torch.float32)
            n0 = torch.cross(base[:, faces[:,1]]-base[:,faces[:,0]], base[:,faces[:,2]]-base[:,faces[:,0]], dim=-1)
            for m in range(6):
                cand = torch.as_tensor(pred[batch,m], device=dev, dtype=torch.float32)
                n1 = torch.cross(cand[:,faces[:,1]]-cand[:,faces[:,0]], cand[:,faces[:,2]]-cand[:,faces[:,0]], dim=-1)
                pre[m] += int(((n0*n1).sum(-1) <= 0).sum().item())
                mesh, ret, flips = local_jacobian_topology_guard(base, cand-base, faces, adj, min_ratio=.10, steps=12)
                retained[m] += int(flips.sum().item())
                retention[m].extend(ret.detach().cpu().tolist())
                safe[batch,m] = mesh.detach().cpu().numpy()
        if any(retained):
            raise RuntimeError(f'{short} guard retained flips: {retained}')
        audit[short] = {'preGuardFlipsByModel': pre, 'retainedFlipsByModel': retained,
                        'meanDisplacementRetentionByModel': [float(np.mean(x)) for x in retention]}
    return safe, audit


def scan_errors(meshes, info):
    dev = torch.device('cuda')
    faces = torch.as_tensor(info['scanFaces'], device=dev, dtype=torch.long)
    out = np.empty((len(meshes),), np.float32)
    for i, m in enumerate(meshes):
        subject = int(info['identity'][i].rsplit('_',1)[1])
        si = info['scanMap'][subject]
        cloud = torch.as_tensor(info['scanVerts'][si], device=dev, dtype=torch.float32)
        p = torch.as_tensor(m, device=dev, dtype=torch.float32)
        _, _, d = closest_point_on_scan_gpu(p, cloud, faces, chunk=768)
        out[i] = float(torch.sqrt(torch.mean(d*d)).item()*10)
    return out


def rdf_metrics(short, safe, specs, info):
    ix = [i for i, r in enumerate(specs) if r['cohort'] == short]
    index = {str(s): i for i, s in enumerate(info['identity'])}
    out = {}
    scan_by_model = [scan_errors(np.stack([safe[j,m] for j in ix]), info) for m in range(6)]
    for pos, j in enumerate(ix):
        i = index[specs[j]['subject']]
        target = info['target'][i]
        rt = ratio(target[ANCHORS])
        rpred = np.stack([ratio(safe[j,m,ANCHORS]) for m in range(6)])
        metric = {'whole': [], 'nose': [], 'scan': [], 'ref': [], 'bary': [], 'tgtRatio': []}
        for m in range(6):
            mesh = safe[j,m]
            metric['whole'].append(float(np.sqrt(np.mean(np.sum(((mesh-target)*10)**2,axis=-1)))))
            region = info['region'] == 3
            metric['nose'].append(float(np.sqrt(np.mean(np.sum(((mesh[region]-target[region])*10)**2,axis=-1)))))
            metric['scan'].append(float(scan_by_model[m][pos]))
            metric['ref'].append(float(100*abs(rpred[m]/info['refs'][i]-1)))
            metric['bary'].append(float(100*abs(rpred[m]/rt-1)))
            metric['tgtRatio'].append(float(rpred[m]))
        out[specs[j]['subject']] = {k: np.asarray(v) for k,v in metric.items()}
    names = list(out)
    arrays = {k: np.stack([out[s][k] for s in names]) for k in ('whole','nose','scan','ref','bary','tgtRatio')}
    summary = {}
    for alpha_i, kappa in enumerate(KAPPAS, start=1):
        model_name = f'kappa_{param_key(kappa)}'
        summary[model_name] = {'kappa': kappa, 'vsB0': {}}
        for mi, key in enumerate(('whole','nose','scan','ref','bary')):
            summary[model_name]['vsB0'][key] = boot(arrays[key][:,alpha_i], arrays[key][:,0], 20261500+alpha_i*20+mi)
        summary[model_name]['meanTgtRatio'] = float(arrays['tgtRatio'][:,alpha_i].mean())
        summary[model_name]['meanB0TgtRatio'] = float(arrays['tgtRatio'][:,0].mean())
    return names, arrays, summary


def choose_kappa(train, b0, seed):
    eligible = []
    details = []
    for ai, kappa in enumerate(KAPPAS, start=1):
        c = {}
        for mi, metric in enumerate(('whole','nose','scan')):
            d = boot(train[metric][:,ai], b0[metric], seed+ai*7+mi)
            c[metric] = d
        ok = all(c[m]['ci95'][1] < 0 for m in ('whole','nose','scan'))
        details.append({'kappa': kappa, 'strictWholeNoseScanGate': ok, 'metrics': c})
        if ok:
            eligible.append((float(train['whole'][:,ai].mean()), ai, kappa))
    chosen = min(eligible)[2] if eligible else None
    return chosen, details, bool(eligible)


def nested_oof(names, arrays):
    groups = np.asarray([int(s.rsplit('_',1)[1]) for s in names])
    splitter = GroupKFold(n_splits=5)
    choices, oof_indices = [], np.empty(len(names), np.int64)
    fold_details = []
    for fold, (train_i, test_i) in enumerate(splitter.split(np.zeros(len(names)), groups=groups)):
        train = {k: v[train_i] for k,v in arrays.items()}
        base = train['whole'][:,0]
        # Each alpha has its own metric array; selection uses only the outer training subjects.
        chosen, details, had = choose_kappa(train, {k: train[k][:,0] for k in ('whole','nose','scan')}, 20261600+fold*100)
        ai = KAPPAS.index(chosen)+1
        oof_indices[test_i] = ai
        choices.append(chosen)
        fold_details.append({'fold': fold+1, 'trainSubjects':len(train_i),'heldoutSubjects':len(test_i),
                             'selectedKappa':chosen,'hadStrictEligibleCandidate':had,'trainingSelection':details})
    selected = {k: np.asarray([arrays[k][i, oof_indices[i]] for i in range(len(names))]) for k in arrays}
    baseline = {k: arrays[k][:,0] for k in arrays}
    oof = {k: boot(selected[k], baseline[k], 20261700+i) for i,k in enumerate(('whole','nose','scan','ref','bary'))}
    counts = {param_key(k): int(sum(x == k for x in choices)) for k in KAPPAS}
    modal = min(KAPPAS, key=lambda k: (-counts[param_key(k)], KAPPAS.index(k)))
    return {'folds':fold_details,'selectedKappaCounts':counts,'modalFinalKappa':modal,
            'oofDeltasVsB0':oof,'oofMeanTgtRatio':float(selected['tgtRatio'].mean()),
            'oofMeanB0TgtRatio':float(baseline['tgtRatio'].mean())}


def summarize_external(safe, specs, info):
    ix = [i for i,r in enumerate(specs) if r['cohort']=='3dwf']
    index={str(s):i for i,s in enumerate(info['identity'])}
    row_index=[ix[index[str(s)]] for s in info['identity']]
    labels={'B0':info['b0']}
    for ai,kappa in enumerate(KAPPAS,start=1):
        labels[f'kappa_{param_key(kappa)}']=safe[row_index,ai]
    summary, rows=external_score.summarize_surface(labels,info['manifest']['rows'],info['faces'])
    out={}
    for ai,kappa in enumerate(KAPPAS,start=1):
        label=f'kappa_{param_key(kappa)}'
        out[label]={'kappa':kappa,**summary[label]}
    return out


def main():
    start=time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Wave 15 requires the Colab Pro NVIDIA L4 worker')
    if torch.cuda.get_device_properties(0).total_memory < 20 * 1024**3:
        raise RuntimeError('Wave 15 expected the 22 GB L4 VRAM profile')
    infos=load_cohorts()
    payload,meta,specs=stage_inputs(infos)
    fused,timing_rows=run_fusion(payload,meta,specs)
    safe,topology=guard_all(fused,specs,infos)
    max_off={}
    for short,info in infos.items():
        row_ix=[i for i,r in enumerate(specs) if r['cohort']==short]
        ixs={str(s):i for i,s in enumerate(info['identity'])}
        off=np.stack([safe[j,0] for j in row_ix])
        b0=np.stack([info['b0'][ixs[specs[j]['subject']]] for j in row_ix])
        max_off[short]=float(np.max(np.abs(off-b0)))
        if max_off[short] > 1e-4:
            raise RuntimeError(f'{short}: perspective-off fusion mismatch from cached B0: {max_off[short]}')

    train_names, train_arrays, train_all = rdf_metrics('rdf232',safe,specs,infos['rdf232'])
    locked_names, locked_arrays, locked_all = rdf_metrics('rdf11',safe,specs,infos['rdf11'])
    nested=nested_oof(train_names,train_arrays)
    final_kappa=nested['modalFinalKappa']
    alpha_i=KAPPAS.index(final_kappa)+1
    locked={'selectedKappa':final_kappa,'selectedOnlyFromRDF232':True,
            'vsB0':{k:locked_all[f'kappa_{param_key(final_kappa)}']['vsB0'][k] for k in ('whole','nose','scan','ref','bary')},
            'meanTgtRatio':locked_all[f'kappa_{param_key(final_kappa)}']['meanTgtRatio'],
            'meanB0TgtRatio':locked_all[f'kappa_{param_key(final_kappa)}']['meanB0TgtRatio']}
    external=summarize_external(safe,specs,infos['3dwf'])
    timing={}
    for short in ('rdf232','rdf11','3dwf'):
        timing[short]={}
        for ai,kappa in enumerate(KAPPAS):
            vals=np.asarray([r['ms'][ai] for r in timing_rows if r['cohort']==short],np.float64)
            timing[short][f'kappa_{param_key(kappa)}']={'subjects':len(vals),'p50':float(np.median(vals)),
                'p95':float(np.quantile(vals,.95)),'max':float(vals.max()),
                'includesIrisDistanceAndOneFuseShapeCall':True,'nodeHostNotBrowserOrMobile':True}
    result={'experiment':'agent2_wave16_nested_mad_distance_winsorization',
        'protocol':'five uncalibrated RGB landmark views; exact default-prior fuseShape; per-view iris distance d_i clipped to median(d) +/- kappa*MAD(d), then doubled for one-pass half perspective lift; kappas 1,1.5,2,3,none; selected inside five RDF-232 outer subject-group folds using only training-subject whole/nose/exact-scan paired 95% upper bounds <0; final kappa is modal fold choice; RDF-11 and 3DWF evaluation-only; B0 topology guard; 10000 paired subject bootstrap',
        'kappas':list(KAPPAS),'perspectiveOffMaxAbsoluteDifferenceFromCachedB0':max_off,
        'topologyByCohort':topology,'allRdf232KappaComparisons':train_all,'lockedRdf11AllKappaComparisons':locked_all,
        'nestedRdf232SelectionAndOof':nested,'lockedRdf11SelectedKappa':locked,
        'external3dwfAllKappaComparisons':external,'onePassJsRuntimeMs':timing,
        'runtimeSec':time.time()-start,'gpuName':torch.cuda.get_device_name(0)}
    path=OUT/'agent2_wave16_mad_distance_result.json'
    path.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
