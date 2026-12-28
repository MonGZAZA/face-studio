"""Finalize Wave 24 using Wave5 priors for sweeps and Wave17 defaults externally."""
from __future__ import annotations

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
import agent2_wave17_bilateral_iris_l4 as wave17
import agent2_wave24_temporal_sweep_eye_fallback_l4 as wave24


def repair_external_default_fusion(rows, payload):
    runner = OUT / 'agent2_wave24_external_default_repair.mjs'
    output = OUT / 'agent2_wave24_external_default_repair.f32'
    runner.write_text(r'''import{createServer}from'vite';import{readFile,writeFile}from'node:fs/promises';const rows=JSON.parse(await readFile(process.argv[2],'utf8')).filter(r=>r.cohort==='3dwf'),src=await readFile(process.argv[3]);const s=await createServer({configFile:false,root:process.cwd(),server:{middlewareMode:true},appType:'custom',logLevel:'error'});try{const{fuseShape,distanceFromIris}=await s.ssrLoadModule('/src/reconstruct/fusion.ts');const blocks=[];let total=0;for(const r of rows){const views=[];let off=r.offsetBytes;for(let v=0;v<r.nViews;v++){const n=r.landmarkCount*3,buf=src.subarray(off,off+n*4);off+=n*4;views.push({landmarks:new Float32Array(buf.buffer,buf.byteOffset,n).slice(),width:r.sizes[v][0],height:r.sizes[v][1],weight:1})}const base=fuseShape(views,{perspective:false}).positions;const lifted=views.map(x=>{const current=distanceFromIris(x.landmarks,x.width,x.height);if(current===null)return x;const dias=[];for(const c of [468,473]){const dist=(a,b)=>Math.hypot((x.landmarks[a*3]-x.landmarks[b*3])*x.width,(x.landmarks[a*3+1]-x.landmarks[b*3+1])*x.height);const d=Math.max(dist(c+1,c+3),dist(c+2,c+4));if(Number.isFinite(d)&&d>1)dias.push(d)}if(!dias.length)return x;const mean=dias.reduce((a,b)=>a+b,0)/dias.length,perEye=dias.map(d=>current*mean/d),ap=[Math.abs(x.landmarks[478]-x.landmarks[436]),Math.abs(x.landmarks[1159]-x.landmarks[1123])],eye=ap[1]>ap[0]?1:0;return{...x,distanceCm:2*perEye[eye]}});const cand=fuseShape(lifted,{perspective:true}).positions;for(const p of [base,cand]){blocks.push(Buffer.from(Float32Array.from(p).buffer));total+=468*3*4}}await writeFile(process.argv[4],Buffer.concat(blocks,total))}finally{await s.close()}''')
    subprocess.run(['node', str(runner), str(OUT / 'agent2_wave24_temporal_sweep_inputs.json'),
                    str(payload), str(output)], cwd=ROOT, check=True)
    return np.memmap(output, mode='r', dtype='<f4', shape=(92, 2, 468, 3))


def cached_input_validation(rows, payload):
    with payload.open('rb') as f:
        data = np.memmap(f, mode='r', dtype='<f4')
        res = {}
        files = {'rdf232': 'agent2_wave5_rdf232_condition_fuseshape_output.json',
                 'rdf11': 'agent2_wave5_rdf11_condition_fuseshape_output.json'}
        cached = {k: {int(x['subject']): x for x in json.loads((OUT / v).read_text())}
                  for k, v in files.items()}
        for row in rows:
            if row['cohort'] == '3dwf':
                continue
            sid = int(row['subject'].rsplit('_', 1)[1])
            start = row['offsetBytes'] // 4
            stride = row['landmarkCount'] * 3
            diffs = []
            for v in range(row['nViews']):
                raw = np.asarray(data[start + v * stride:start + (v + 1) * stride]).reshape(row['landmarkCount'], 3)
                original = np.asarray(cached[row['cohort']][sid][row['policy']][v]['landmarks'], np.float32)
                diffs.append(float(np.max(np.abs(raw[:468] - original))))
            res[f"{row['cohort']}/{sid}/{row['policy']}"] = max(diffs)
    return res


def main():
    started = time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Wave 24 finalization requires NVIDIA L4')
    infos = wave17.load_cohorts()
    meta_path = OUT / 'agent2_wave24_temporal_sweep_inputs.json'
    payload = OUT / 'agent2_wave24_temporal_sweep_inputs.f32'
    fused_path = OUT / 'agent2_wave24_temporal_sweep_fused.f32'
    rows = json.loads(meta_path.read_text())
    expected = len(rows) * 2 * 468 * 3 * 4
    if fused_path.stat().st_size != expected:
        raise RuntimeError(f'cached Wave24 fused output bytes {fused_path.stat().st_size} != {expected}')
    pred = np.memmap(fused_path, mode='r+', dtype='<f4', shape=(len(rows), 2, 468, 3))
    ext_pred = repair_external_default_fusion(rows, payload)
    ext_ix = [i for i, r in enumerate(rows) if r['cohort'] == '3dwf']
    for pos, i in enumerate(ext_ix):
        pred[i] = ext_pred[pos]
    pred.flush()
    validation = cached_input_validation(rows, payload)
    if max(validation.values()) > 1e-3:
        raise RuntimeError(f'cached Wave5 selected-input parity failed: {max(validation.values())}')
    # Copy repaired fused rows into ordinary RAM before topology guard writes outputs.
    pred_array = np.asarray(pred).copy()
    safe, topology = wave24.guard(pred_array, rows, infos)
    values232 = wave24.metrics_for('rdf232', rows, safe, infos)
    values11 = wave24.metrics_for('rdf11', rows, safe, infos)
    rdf232 = wave24.summarize_rdf('rdf232', wave24.POLICIES, rows, values232)
    rdf11 = wave24.summarize_rdf('rdf11', wave24.POLICIES, rows, values11)
    ext = infos['3dwf']
    ext_models = {'B0': ext['b0'], 'wave24Fixed5EyeFallback': np.stack([safe[i, 1] for i in ext_ix])}
    ext_summary, _ = wave17.external_score.summarize_surface(ext_models, ext['manifest']['rows'], ext['faces'])
    idx = {str(s): i for i, s in enumerate(ext['identity'])}
    off_diff = max(float(np.max(np.abs(safe[i, 0] - ext['b0'][idx[rows[i]['subject']]]))) for i in ext_ix)
    if off_diff > 1e-4:
        raise RuntimeError(f'3DWF default-prior off replay mismatch: {off_diff}')
    cached_mesh_diff = {}
    cache_files = {'rdf232': 'agent2_wave5_rdf232_condition_fuseshape_output.json',
                   'rdf11': 'agent2_wave5_rdf11_condition_fuseshape_output.json'}
    for short, file in cache_files.items():
        saved = {int(x['subject']): x for x in json.loads((OUT / file).read_text())}
        for i, row in enumerate(rows):
            if row['cohort'] == short:
                sid = int(row['subject'].rsplit('_', 1)[1])
                cached_mesh_diff[f'{short}/{sid}/{row["policy"]}'] = float(
                    np.max(np.abs(pred_array[i, 0] - np.asarray(saved[sid][row['policy'] + 'Mesh'], np.float32).reshape(468, 3))))
    result = {'experiment': 'agent2_wave24_30frame_sweep_with_wave18_iris_fallback',
      'protocol': 'recreate selected Wave5 synthetic 30-frame uniform/determinant/condition views; MediaPipe selected-frame redetection retained all 478 landmarks and verified first 468 against cached detections within 1e-3 px; synthetic sweep uses exact Wave5 explicit population prior and 468-point fusion input with iris landmarks used only for Wave18 beta=1 larger-open-eye distance; 3DWF fixed-five replay uses Wave17 default prior; RDF232 paired subject bootstrap 10000; RDF11 locked and 3DWF evaluation-only; B0-relative topology guard',
      'scopeCaveat': 'synthetic resampling of fixed source photos with scripted scale, blur, and eye-line occlusion; not captured phone video',
      'selectedFrameInputParityMaxAbsPx': max(validation.values()),
      'selectedFrameInputParityBySubjectPolicy': validation,
      'wave5OffMeshReplayMaxAbsDifference': max(cached_mesh_diff.values()),
      'wave5OffMeshReplayMaxAbsDifferenceBySubjectPolicy': cached_mesh_diff,
      '3dwfOffMaxAbsDifferenceFromCachedB0': off_diff,
      'rdf232': rdf232, 'lockedRdf11': rdf11,
      'external3dwfFixedFiveView': ext_summary['wave24Fixed5EyeFallback'],
      'topology': topology,
      'timing': json.loads((OUT / 'agent2_wave24_temporal_sweep_timing.json').read_text()),
      'gpuName': torch.cuda.get_device_name(0), 'runtimeSec': time.time() - started,
      'originalJobAttempts': ['20261228_005127_agent2_wave24_temporal_sweep_eye_fallback',
                              '20261228_005631_agent2_wave24_temporal_sweep_eye_fallback_r2',
                              '20261228_010214_agent2_wave24_temporal_sweep_eye_fallback_r3'],
      'externalDefaultPriorRepair': 'reran only 92 fixed-five external rows with Wave17 exact default prior after cohort-specific off parity exposed the prior mismatch; did not rerun frame detection or sweep policies'}
    path = OUT / 'agent2_wave24_temporal_sweep_eye_fallback_result.json'
    path.write_text(json.dumps(result, indent=2)); print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
