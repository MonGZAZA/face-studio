"""Compare iris fallback and guarded OOF v11.2 on exact historical RDF inputs."""
import json,subprocess,sys,time
from pathlib import Path
import numpy as np,torch
ROOT=Path('/content/workspace');OUT=ROOT/'artifacts/agent2_colab_explorer';sys.path[:0]=[str(ROOT/'research'),str(ROOT/'scripts/agent2_colab')]
import agent2_wave17_bilateral_iris_l4 as wave17
import agent2_wave24_temporal_sweep_eye_fallback_l4 as wave24
def main():
 t=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('requires L4')
 rows=json.loads((OUT/'agent2_wave59_rows.json').read_text());d=np.load(ROOT/'research-data/cgf-geometric-cache.npz',allow_pickle=False);ids=d['tr_b_subject'].astype(int)
 if [r['subject'] for r in rows]!=ids.tolist():raise RuntimeError('subject order mismatch')
 runner=OUT/'agent2_wave60_fusion.mjs';runner.write_text("""import{createServer}from'vite';import{readFile,writeFile}from'node:fs/promises';const rows=JSON.parse(await readFile(process.argv[2],'utf8')),src=await readFile(process.argv[3]),s=await createServer({configFile:false,root:process.cwd(),server:{middlewareMode:true},appType:'custom',logLevel:'error'});try{const{fuseShape,distanceFromIris}=await s.ssrLoadModule('/src/reconstruct/fusion.ts'),{thaiProfilePrior,THIN_PRIOR_DEPTH}=await s.ssrLoadModule('/src/reconstruct/populationPrior.ts');const blocks=[];for(const r of rows){const views=[];for(let j=0;j<5;j++){const n=478*3,o=r.offsetBytes+j*n*4;views.push({landmarks:new Float32Array(src.buffer,src.byteOffset+o,n).slice(),width:r.sizes[j][0],height:r.sizes[j][1],weight:j===0?1.5:1})}const opts={priorShape:thaiProfilePrior(),priorDepth:THIN_PRIOR_DEPTH},base=fuseShape(views,{perspective:false,...opts}).positions;const lifted=views.map(x=>{const current=distanceFromIris(x.landmarks,x.width,x.height);if(current===null)return x;const dias=[];for(const c of [468,473]){const dist=(a,b)=>Math.hypot((x.landmarks[a*3]-x.landmarks[b*3])*x.width,(x.landmarks[a*3+1]-x.landmarks[b*3+1])*x.height);const v=Math.max(dist(c+1,c+3),dist(c+2,c+4));if(Number.isFinite(v)&&v>1)dias.push(v)}if(!dias.length)return x;const mean=dias.reduce((a,b)=>a+b,0)/dias.length,per=dias.map(v=>current*mean/v),ap=[Math.abs(x.landmarks[478]-x.landmarks[436]),Math.abs(x.landmarks[1159]-x.landmarks[1123])],eye=ap[1]>ap[0]?1:0;return{...x,distanceCm:2*per[eye]}});const cand=fuseShape(lifted,{perspective:true,...opts}).positions;blocks.push(Buffer.from(Float32Array.from(base).buffer),Buffer.from(Float32Array.from(cand).buffer))}await writeFile(process.argv[4],Buffer.concat(blocks))}finally{await s.close()}""",encoding='utf8')
 out=OUT/'agent2_wave60_pairs.f32';subprocess.run(['node',str(runner),str(OUT/'agent2_wave59_rows.json'),str(OUT/'agent2_wave59_views.f32'),str(out)],cwd=ROOT,check=True)
 pred=np.fromfile(out,dtype='<f4').reshape(len(ids),2,468,3);base=d['tr_b_m_full'].astype(np.float32);parity=float(np.max(np.abs(pred[:,0]-base)))
 if parity>1e-4:raise RuntimeError(f'baseline parity failed: {parity}')
 info=wave17.load_cohorts();expected=[f'rdf232_{i:03d}' for i in ids]
 if list(info['rdf232']['identity'])!=expected:raise RuntimeError('identity mismatch')
 info['rdf232']['b0']=base;r=[{'cohort':'rdf232','subject':s,'policy':'original5'} for s in expected]
 safe,top=wave24.guard(pred,r,info)
 if any(top['rdf232']['retainedFlips'].values()):raise RuntimeError('correction flips retained')
 with np.load(OUT/'agent2_wave55_v112_folds/agent2_wave55_guarded_oof.npz',allow_pickle=False) as z:
  if not np.array_equal(z['subjects'].astype(int),ids):raise RuntimeError('OOF identity mismatch')
  if np.max(np.abs(z['baseline']-base))>1e-4:raise RuntimeError('OOF baseline mismatch')
  oof=z['prediction'].copy()
 # Independently recheck saved OOF mesh orientation against exactly the same B0.
 faces=d['triangles'].astype(int);n0=np.cross(base[:,faces[:,1]]-base[:,faces[:,0]],base[:,faces[:,2]]-base[:,faces[:,0]]);n1=np.cross(oof[:,faces[:,1]]-oof[:,faces[:,0]],oof[:,faces[:,2]]-oof[:,faces[:,0]])
 oof_flips=int(np.sum(np.einsum('ijk,ijk->ij',n0,n1)<=0))
 if oof_flips:raise RuntimeError(f'OOF retained flips {oof_flips}')
 cv=wave24.metrics_for('rdf232',r,safe,info);ov=wave24.metrics_for('rdf232',r,np.stack((base,oof),axis=1),info);metrics={}
 for j,name in enumerate(('whole','nose','exactScanMm','refRatioApe','baryRefApe','tgtRatio')):
  a=[cv[i]['candidate'][name] for i in range(len(ids))];b=[ov[i]['candidate'][name] for i in range(len(ids))];metrics[name]=wave24.paired(a,b,206000+j);metrics[name]['meanCorrection']=float(np.mean(a));metrics[name]['meanOofV112']=float(np.mean(b))
 result={'experiment':'agent2_wave60_original_iris_vs_oof','subjects':len(ids),'protocol':'historical five original 478-point views, first view weight 1.5 and Thai prior; iris eye-fallback correction vs guarded Wave55 subject-disjoint v11.2 architecture rerun; same B0 verified; 10000 paired subject bootstrap','baselineParityMaxAbsDifference':parity,'correctionMinusOofV112':metrics,'correctionTopology':top['rdf232'],'oofB0RelativeFlips':oof_flips,'gpuName':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-t,3),'scopeCaveat':'Fold models are v11.2 architecture retrained per RDF subject split, not the deployed full-data binary. Original studio still images; not real phone video.'}
 (OUT/'agent2_wave60_original_iris_vs_oof_result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
