"""External 3DWF evaluation of RDF-232-selected perspective gamma=0.5."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT=Path('/content/workspace')
OUT=ROOT/'artifacts/agent2_colab_explorer'
sys.path.insert(0,str(ROOT/'research'))
sys.path.insert(0,str(ROOT/'scripts/agent2_colab'))
from cgf_net import local_jacobian_topology_guard
import score_3dwf_l4 as external_score


def main() -> None:
    started=time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Wave 10 requires the Colab NVIDIA L4')
    data=np.load(OUT/'agent2_wave1_flip_tta_3dwf_landmarks.npz',allow_pickle=False)
    cached=np.load(OUT/'agent2_wave1_flip_tta_3dwf_fuseshape.npz',allow_pickle=False)
    identity=data['identity'].astype(str)
    if not np.array_equal(identity,cached['identity'].astype(str)) or data['raw_l4'].shape!=(92,5,478,3):
        raise RuntimeError('3DWF landmark and frozen B0 rows do not match the evaluation cohort')
    rows=[]
    for i,sid in enumerate(identity):
        views=[]
        for v in range(5):
            w,h=map(int,data['view_sizes'][i,v])
            views.append({'landmarks':data['raw_l4'][i,v].tolist(),'width':w,'height':h,'weight':1.0})
        rows.append({'identity':sid,'views':views})
    inp=OUT/'agent2_wave10_3dwf_perspective_input.json'
    output=OUT/'agent2_wave10_3dwf_perspective_fuseshape.json'
    inp.write_text(json.dumps(rows,separators=(',',':')))
    runner=OUT/'agent2_wave10_3dwf_perspective_runner.mjs'
    runner.write_text(r'''import{createServer}from'vite';import{readFile,writeFile}from'node:fs/promises';const rows=JSON.parse(await readFile(process.argv[2],'utf8'));const s=await createServer({configFile:false,root:process.cwd(),server:{middlewareMode:true},appType:'custom',logLevel:'error'});try{const{fuseShape}=await s.ssrLoadModule('/src/reconstruct/fusion.ts');for(const r of rows){const v=r.views.map(x=>({...x,landmarks:Float32Array.from(x.landmarks.flat())}));r.off=Array.from(fuseShape(v,{perspective:false}).positions);r.on=Array.from(fuseShape(v,{perspective:true}).positions)}await writeFile(process.argv[3],JSON.stringify(rows))}finally{await s.close()}''')
    subprocess.run(['node',str(runner),str(inp),str(output)],cwd=ROOT,check=True)
    fused=json.loads(output.read_text())
    if [r['identity'] for r in fused]!=identity.tolist():
        raise RuntimeError('3DWF exact fusion output identity mismatch')
    off=np.stack([np.asarray(r['off'],np.float32).reshape(468,3) for r in fused])
    on=np.stack([np.asarray(r['on'],np.float32).reshape(468,3) for r in fused])
    b0=cached['raw_b0'].astype(np.float32)
    faces=cached['triangles'].astype(np.int64)
    max_off=float(np.max(np.abs(off-b0)))
    if max_off>1e-4:
        raise RuntimeError(f'perspective-off does not reproduce cached B0: max abs diff={max_off}')
    proposal=off+.5*(on-off)
    device=torch.device('cuda')
    base=torch.as_tensor(b0,device=device,dtype=torch.float32)
    cand=torch.as_tensor(proposal,device=device,dtype=torch.float32)
    ft=torch.as_tensor(faces,device=device,dtype=torch.long)
    geom=np.load(ROOT/'research-data/cgf-geometric-cache.npz',allow_pickle=False)
    adj=torch.as_tensor(geom['adj_1ring'],device=device,dtype=torch.float32)
    n0=torch.cross(base[:,ft[:,1]]-base[:,ft[:,0]],base[:,ft[:,2]]-base[:,ft[:,0]],dim=-1)
    n1=torch.cross(cand[:,ft[:,1]]-cand[:,ft[:,0]],cand[:,ft[:,2]]-cand[:,ft[:,0]],dim=-1)
    pre=int(((n0*n1).sum(dim=-1)<=0).sum().item())
    safe,ret,flips=local_jacobian_topology_guard(base,cand-base,ft,adj,min_ratio=.10,steps=12)
    if int(flips.sum().item()): raise AssertionError('3DWF candidate retained triangle flips')
    candidate=safe.cpu().numpy()
    manifest=json.loads((external_score.DATA/'five_view_auxiliary_manifest.json').read_text())
    if manifest.get('evaluationOnly') is not True or len(manifest['rows'])!=92:
        raise RuntimeError('3DWF must remain evaluation-only and contain 92 subjects')
    summary,subject_rows=external_score.summarize_surface({'B0':b0,'perspective_gamma_0_5':candidate},manifest['rows'],faces)
    result={'experiment':'agent2_wave10_3dwf_external_perspective_gamma05','cohort':'3DWF five-view evaluation-only test; n=92; no fit or tuning on this cohort',
      'protocol':'exact production fuseShape/default prior; five uncalibrated RGB landmark sets; gamma=0.5 fixed using RDF-232 nested subject folds; each prediction similarity-aligned to each marker native 3D landmarks for evaluation; symmetric sampled mesh/point-cloud distance as percent eye distance; B0 topology guard',
      'perspectiveOffMaxAbsoluteDifferenceFromCachedB0':max_off,'topologyGuard':{'preGuardFlips':pre,'retainedFlips':int(flips.sum().item()),'meanDisplacementRetention':float(ret.mean().item())},
      'summaryVsB0':summary,'subjectResults':subject_rows,'runtimeSec':time.time()-started,'gpuName':torch.cuda.get_device_name(0)}
    out=OUT/'agent2_wave10_3dwf_perspective_gamma05_result.json'
    out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
