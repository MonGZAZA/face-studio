"""External 3DWF and JS latency validation for the one-pass half-strength lift."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT=Path('/content/workspace');OUT=ROOT/'artifacts/agent2_colab_explorer'
sys.path.insert(0,str(ROOT/'research'));sys.path.insert(0,str(ROOT/'scripts/agent2_colab'))
from cgf_net import local_jacobian_topology_guard
import score_3dwf_l4 as external_score


def main():
    start=time.time()
    data=np.load(OUT/'agent2_wave1_flip_tta_3dwf_landmarks.npz',allow_pickle=False)
    cache=np.load(OUT/'agent2_wave1_flip_tta_3dwf_fuseshape.npz',allow_pickle=False)
    ids=data['identity'].astype(str)
    if not np.array_equal(ids,cache['identity'].astype(str)) or len(ids)!=92:raise RuntimeError('3DWF cohort mismatch')
    rows=[]
    for i,sid in enumerate(ids):
        views=[]
        for v in range(5):
            w,h=map(int,data['view_sizes'][i,v]);views.append({'landmarks':data['raw_l4'][i,v].tolist(),'width':w,'height':h,'weight':1.0})
        rows.append({'identity':sid,'views':views})
    inp=OUT/'agent2_wave13_3dwf_half_input.json';out=OUT/'agent2_wave13_3dwf_half_fuseshape.json'
    inp.write_text(json.dumps(rows,separators=(',',':')))
    runner=OUT/'agent2_wave13_3dwf_half_runner.mjs'
    runner.write_text(r'''import{createServer}from'vite';import{readFile,writeFile}from'node:fs/promises';import{performance}from'node:perf_hooks';const rows=JSON.parse(await readFile(process.argv[2],'utf8'));const s=await createServer({configFile:false,root:process.cwd(),server:{middlewareMode:true},appType:'custom',logLevel:'error'});try{const{fuseShape,distanceFromIris}=await s.ssrLoadModule('/src/reconstruct/fusion.ts');const times=[];for(let i=0;i<rows.length;i++){const r=rows[i],v=r.views.map(x=>({...x,landmarks:Float32Array.from(x.landmarks.flat())}));const off=fuseShape(v,{perspective:false}).positions;const makeHalf=()=>v.map(x=>{const d=distanceFromIris(x.landmarks,x.width,x.height);return d===null?x:{...x,distanceCm:2*d}});if(i<3)fuseShape(makeHalf(),{perspective:true});const t=performance.now();const half=makeHalf();r.singlePassHalf=Array.from(fuseShape(half,{perspective:true}).positions);times.push(performance.now()-t);r.off=Array.from(off)}rows[0].singlePassHalfMs=times;await writeFile(process.argv[3],JSON.stringify(rows))}finally{await s.close()}''')
    subprocess.run(['node',str(runner),str(inp),str(out)],cwd=ROOT,check=True)
    fused=json.loads(out.read_text())
    if [r['identity'] for r in fused]!=ids.tolist():raise RuntimeError('3DWF fusion order mismatch')
    off=np.stack([np.asarray(r['off'],np.float32).reshape(468,3) for r in fused])
    half=np.stack([np.asarray(r['singlePassHalf'],np.float32).reshape(468,3) for r in fused])
    b0=cache['raw_b0'].astype(np.float32);faces=cache['triangles'].astype(np.int64)
    off_diff=float(np.max(np.abs(off-b0)))
    if off_diff>1e-4:raise RuntimeError(f'3DWF off does not reproduce B0: {off_diff}')
    dev=torch.device('cuda');base=torch.as_tensor(b0,device=dev,dtype=torch.float32);cand=torch.as_tensor(half,device=dev,dtype=torch.float32)
    ft=torch.as_tensor(faces,device=dev,dtype=torch.long)
    geom=np.load(ROOT/'research-data/cgf-geometric-cache.npz',allow_pickle=False);adj=torch.as_tensor(geom['adj_1ring'],device=dev,dtype=torch.float32)
    n0=torch.cross(base[:,ft[:,1]]-base[:,ft[:,0]],base[:,ft[:,2]]-base[:,ft[:,0]],dim=-1)
    n1=torch.cross(cand[:,ft[:,1]]-cand[:,ft[:,0]],cand[:,ft[:,2]]-cand[:,ft[:,0]],dim=-1)
    pre=int(((n0*n1).sum(dim=-1)<=0).sum().item())
    safe,ret,flips=local_jacobian_topology_guard(base,cand-base,ft,adj,min_ratio=.10,steps=12)
    if int(flips.sum().item()):raise RuntimeError('external candidate retains flips')
    manifest=json.loads((external_score.DATA/'five_view_auxiliary_manifest.json').read_text())
    if manifest.get('evaluationOnly') is not True:raise RuntimeError('3DWF is not marked evaluation-only')
    summary,subject=external_score.summarize_surface({'B0':b0,'singlePassHalfStrength':safe.cpu().numpy()},manifest['rows'],faces)
    timings=np.asarray(fused[0]['singlePassHalfMs'],np.float64)
    result={'experiment':'agent2_wave13_3dwf_singlepass_half_strength_perspective','cohort':'3DWF n=92 evaluation-only; no fit or parameter tuning on external cohort',
      'protocol':'exact default-prior fuseShape; perspective distance estimated from iris landmarks only and doubled; one-pass candidate; evaluation aligns each mesh to each marker native landmarks; symmetric sampled point-cloud/mesh distance normalized by IOD; B0 topology guard',
      'perspectiveOffMaxAbsoluteDifferenceFromCachedB0':off_diff,'topologyGuard':{'preGuardFlips':pre,'retainedFlips':int(flips.sum().item()),'meanDisplacementRetention':float(ret.mean().item())},
      'singlePassJsRuntimeMs':{'subjects':len(timings),'p50':float(np.median(timings)),'p95':float(np.quantile(timings,.95)),'max':float(timings.max()),'includesDistanceEstimateAndOneFuseShapeCall':True},
      'summaryVsB0':summary,'subjectResults':subject,'runtimeSec':time.time()-start,'gpuName':torch.cuda.get_device_name(0)}
    result_path=OUT/'agent2_wave13_3dwf_singlepass_half_result.json';result_path.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
