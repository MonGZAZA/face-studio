"""Measure exact JavaScript fusion and gamma-blend latency on the L4 worker."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT=Path('/content/workspace')
OUT=ROOT/'artifacts/agent2_colab_explorer'


def main() -> None:
    data=np.load(OUT/'agent2_wave1_flip_tta_rdf232_landmarks.npz',allow_pickle=False)
    idx=np.linspace(0,len(data['identity'])-1,24,dtype=int)
    rows=[]
    for i in idx:
        views=[]
        for v in range(5):
            w,h=map(int,data['view_sizes'][i,v])
            views.append({'landmarks':data['raw_l4'][i,v].tolist(),'width':w,'height':h,'weight':1.0})
        rows.append({'identity':str(data['identity'][i]),'views':views})
    inp=OUT/'agent2_wave11_fuseshape_latency_input.json'
    out=OUT/'agent2_wave11_fuseshape_js_latency_result.json'
    inp.write_text(json.dumps(rows,separators=(',',':')))
    runner=OUT/'agent2_wave11_fuseshape_latency_runner.mjs'
    runner.write_text(r'''import{createServer}from'vite';import{readFile,writeFile}from'node:fs/promises';import{performance}from'node:perf_hooks';const rows=JSON.parse(await readFile(process.argv[2],'utf8'));const s=await createServer({configFile:false,root:process.cwd(),server:{middlewareMode:true},appType:'custom',logLevel:'error'});try{const{fuseShape}=await s.ssrLoadModule('/src/reconstruct/fusion.ts');const samples=[];for(const r of rows){const v=r.views.map(x=>({...x,landmarks:Float32Array.from(x.landmarks.flat())}));for(let w=0;w<3;w++){fuseShape(v,{perspective:false});fuseShape(v,{perspective:true})}for(let k=0;k<10;k++){let t=performance.now();const off=fuseShape(v,{perspective:false}).positions;let t1=performance.now();const on=fuseShape(v,{perspective:true}).positions;let t2=performance.now();const blended=new Float32Array(off.length);for(let j=0;j<off.length;j++)blended[j]=off[j]+0.5*(on[j]-off[j]);let t3=performance.now();samples.push({identity:r.identity,offMs:t1-t,onMs:t2-t1,pairAndBlendMs:t3-t,blendOnlyMs:t3-t2,finite:Number.isFinite(blended[0])})}}const stat=a=>({p50Ms:a[Math.floor((a.length-1)*.5)],p95Ms:a[Math.floor((a.length-1)*.95)],maxMs:a.at(-1)});const result={subjects:rows.length,repetitionsPerSubject:10,samples:samples.length,gamma:.5,off:stat(samples.map(x=>x.offMs).sort((a,b)=>a-b)),on:stat(samples.map(x=>x.onMs).sort((a,b)=>a-b)),pairAndBlend:stat(samples.map(x=>x.pairAndBlendMs).sort((a,b)=>a-b)),blendOnly:stat(samples.map(x=>x.blendOnlyMs).sort((a,b)=>a-b)),samples};await writeFile(process.argv[3],JSON.stringify(result,null,2));console.log(JSON.stringify(result,null,2))}finally{await s.close()}''')
    subprocess.run(['node',str(runner),str(inp),str(out)],cwd=ROOT,check=True)
    result=json.loads(out.read_text())
    result['experiment']='agent2_wave11_fuseshape_gamma05_js_latency_proxy'
    result['runtimeContext']='Node/Vite JavaScript on Colab L4 host CPU; this is not a browser or mobile-device measurement and excludes the B0 topology guard.'
    result['pairAndBlendP95Under95msProxy']=bool(result['pairAndBlend']['p95Ms']<95.0)
    result['runtimeSec']=time.time()-started
    out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    started=time.time()
    main()
