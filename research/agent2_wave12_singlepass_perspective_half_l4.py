"""Test a single-pass half-strength iris-distance perspective lift."""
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
from cgf_net import closest_point_on_scan_gpu,local_jacobian_topology_guard

ANCHORS=np.asarray((129,358,133,362),np.int64)


def ratio(points):
    return np.linalg.norm(points[...,0,:]-points[...,1,:],axis=-1)/np.linalg.norm(points[...,2,:]-points[...,3,:],axis=-1)


def ape(pred,ref): return 100*np.abs(pred/ref-1)


def boot(a,b,seed):
    d=np.asarray(a,np.float64)-np.asarray(b,np.float64)
    rng=np.random.default_rng(seed);ix=rng.integers(0,len(d),size=(10000,len(d)))
    ci=np.quantile(d[ix].mean(axis=1),[.025,.975])
    return {'candidateMinusProductionB0Mean':float(d.mean()),'ci95':[float(x) for x in ci],'subjects':int(len(d)),'bootstrapResamples':10000}


def fuse(path:Path,cohort:str)->Path:
    z=np.load(path,allow_pickle=False);rows=[]
    for i,sid in enumerate(z['identity'].astype(str)):
        vs=[]
        for v in range(5):
            w,h=map(int,z['view_sizes'][i,v]);vs.append({'landmarks':z['raw_l4'][i,v].tolist(),'width':w,'height':h,'weight':1.0})
        rows.append({'identity':sid,'views':vs})
    inp=OUT/f'agent2_wave12_{cohort}_singlepass_input.json';out=OUT/f'agent2_wave12_{cohort}_singlepass_fuseshape.json'
    inp.write_text(json.dumps(rows,separators=(',',':')))
    runner=OUT/f'agent2_wave12_{cohort}_singlepass_runner.mjs'
    runner.write_text(r'''import{createServer}from'vite';import{readFile,writeFile}from'node:fs/promises';const rows=JSON.parse(await readFile(process.argv[2],'utf8'));const s=await createServer({configFile:false,root:process.cwd(),server:{middlewareMode:true},appType:'custom',logLevel:'error'});try{const{fuseShape,distanceFromIris}=await s.ssrLoadModule('/src/reconstruct/fusion.ts');for(const r of rows){const v=r.views.map(x=>({...x,landmarks:Float32Array.from(x.landmarks.flat())}));r.off=Array.from(fuseShape(v,{perspective:false}).positions);const half=v.map(x=>{const d=distanceFromIris(x.landmarks,x.width,x.height);return d===null?x:{...x,distanceCm:2*d}});r.half=Array.from(fuseShape(half,{perspective:true}).positions)}await writeFile(process.argv[3],JSON.stringify(rows))}finally{await s.close()}''')
    subprocess.run(['node',str(runner),str(inp),str(out)],cwd=ROOT,check=True)
    return out


def cohort(name,rows,subjects,target,refs,b0,triangles,cache,scan_cache,scan_key,scan_ids_key):
    if [r['identity'] for r in rows] != [f'rdf232_{int(s):03d}' if name=='RDF-232 OOF' else f'rdf11_{int(s):03d}' for s in subjects]:
        raise RuntimeError(f'{name}: identity ordering mismatch')
    off=np.stack([np.asarray(r['off'],np.float32).reshape(468,3) for r in rows])
    half=np.stack([np.asarray(r['half'],np.float32).reshape(468,3) for r in rows])
    max_off=float(np.max(np.abs(off-b0)))
    if max_off>1e-4: raise RuntimeError(f'{name}: perspective-off does not reproduce production B0 ({max_off})')
    dev=torch.device('cuda');ft=torch.as_tensor(triangles,device=dev,dtype=torch.long)
    base=torch.as_tensor(b0,device=dev,dtype=torch.float32);cand=torch.as_tensor(half,device=dev,dtype=torch.float32)
    adj=torch.as_tensor(cache['adj_1ring'],device=dev,dtype=torch.float32)
    n0=torch.cross(base[:,ft[:,1]]-base[:,ft[:,0]],base[:,ft[:,2]]-base[:,ft[:,0]],dim=-1)
    n1=torch.cross(cand[:,ft[:,1]]-cand[:,ft[:,0]],cand[:,ft[:,2]]-cand[:,ft[:,0]],dim=-1)
    pre=int(((n0*n1).sum(dim=-1)<=0).sum().item())
    safe,ret,flips=local_jacobian_topology_guard(base,cand-base,ft,adj,min_ratio=.10,steps=12)
    if int(flips.sum().item()):raise AssertionError(f'{name}: half-strength candidate retained flips')
    half_guard=safe.cpu().numpy()
    scans_pos={int(s):i for i,s in enumerate(scan_cache[scan_ids_key].astype(int))}
    scans=np.stack([scan_cache[scan_key][scans_pos[int(s)]] for s in subjects]).astype(np.float32)
    sf=torch.as_tensor(scan_cache['faces'],device=dev,dtype=torch.long)
    target_ratio=ratio(target[:,ANCHORS,:]);
    metrics={}
    for label,meshes in (('productionB0',b0),('singlePassHalf',half_guard)):
        whole=np.sqrt(np.mean(np.sum(((meshes-target)*10)**2,axis=-1),axis=1))
        nose=np.sqrt(np.mean(np.sum(((meshes[:,cache['region_labels']==3]-target[:,cache['region_labels']==3])*10)**2,axis=-1),axis=1))
        pr=ratio(meshes[:,ANCHORS,:]);scan=[]
        with torch.no_grad():
            for i,m in enumerate(meshes):
                p=torch.as_tensor(m,device=dev,dtype=torch.float32);sv=torch.as_tensor(scans[i],device=dev,dtype=torch.float32)
                _,_,d=closest_point_on_scan_gpu(p,sv,sf,chunk=768);scan.append(float(torch.sqrt(torch.mean(d*d)).item()*10))
        metrics[label]={'whole':whole,'nose':nose,'scan':np.asarray(scan),'ref':ape(pr,refs),'bary':ape(pr,target_ratio),'tgtRatio':pr}
    deltas={k:boot(metrics['singlePassHalf'][k],metrics['productionB0'][k],20270120+i) for i,k in enumerate(('whole','nose','scan','ref','bary'))}
    return {'cohort':name,'subjects':len(subjects),'pairedDeltasVsCachedProductionB0':deltas,
      'perspectiveOffMaxAbsoluteDifferenceFromCachedB0':max_off,
      'topologyGuard':{'preGuardFlips':pre,'retainedFlips':int(flips.sum().item()),'meanDisplacementRetention':float(ret.mean().item())},
      'subjectResults':[{'subject':int(subjects[i]),'refRatio':float(refs[i]),'baryRef':float(target_ratio[i]),'tgtRatio':float(metrics['singlePassHalf']['tgtRatio'][i]),
                        'wholeRmseMm':float(metrics['singlePassHalf']['whole'][i]),'noseRmseMm':float(metrics['singlePassHalf']['nose'][i]),'predTo5023TriangleRmseMm':float(metrics['singlePassHalf']['scan'][i])} for i in range(len(subjects))]}


def main():
    start=time.time();cache=np.load(ROOT/'research-data/cgf-geometric-cache.npz',allow_pickle=False);scan=np.load(ROOT/'artifacts/v9_campaign/rdf_5023_scan_cache.npz',allow_pickle=False)
    tr=np.load(OUT/'agent2_wave1_flip_tta_rdf232_fuseshape.npz',allow_pickle=False);va=np.load(OUT/'agent2_wave1_flip_tta_rdf11_fuseshape.npz',allow_pickle=False)
    tr_ids=cache['tr_b_subject'].astype(int);va_ids=cache['va_b_subject'].astype(int)
    trmap={int(str(s).rsplit('_',1)[1]):tr['raw_b0'][i] for i,s in enumerate(tr['identity'])};vamap={int(str(s).rsplit('_',1)[1]):va['raw_b0'][i] for i,s in enumerate(va['identity'])}
    tr_b0=np.stack([trmap[int(s)] for s in tr_ids]);va_b0=np.stack([vamap[int(s)] for s in va_ids])
    trrows=json.loads(fuse(OUT/'agent2_wave1_flip_tta_rdf232_landmarks.npz','rdf232').read_text());varows=json.loads(fuse(OUT/'agent2_wave1_flip_tta_rdf11_landmarks.npz','rdf11').read_text())
    train=cohort('RDF-232 OOF',trrows,tr_ids,cache['tr_b_target'],cache['tr_b_ref_ratio'],tr_b0,tr['triangles'],cache,scan,'tr_verts','tr_sids')
    locked=cohort('RDF-11 locked',varows,va_ids,cache['va_b_target'],cache['va_b_ref_ratio'],va_b0,va['triangles'],cache,scan,'va_verts','va_sids')
    result={'experiment':'agent2_wave12_singlepass_half_strength_perspective','protocol':'exact production default-prior fuseShape; perspective distance estimated only from iris landmarks; double estimated distance to halve the perspective lift in one pass; no camera metadata; B0 topology guard; paired RDF target and exact 5023-scan scoring','train':train,'locked':locked,'runtimeSec':time.time()-start,'gpuName':torch.cuda.get_device_name(0)}
    out=OUT/'agent2_wave12_singlepass_half_perspective_result.json';out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
