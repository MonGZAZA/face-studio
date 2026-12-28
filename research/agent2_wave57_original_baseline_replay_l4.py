"""Replay original RDF-232 detector inputs with cached baseline fusion settings."""
import hashlib,json,subprocess,time
from pathlib import Path
import numpy as np,torch
ROOT=Path('/content/workspace');OUT=ROOT/'artifacts/agent2_colab_explorer';P=Path('/content/drive/MyDrive/face-studio-colab/data/agent2_wave57_original_landmarks.npz')
def main():
 start=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('requires L4')
 for i in range(24):
  if P.exists():break
  print('waiting for Drive sync',i,flush=True);time.sleep(5)
 with P.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
 if h!='e80127e582ed4dc0537d5c3647f02f47f17928f5ebb3400f5df58356360ea169':raise RuntimeError('landmark payload checksum mismatch')
 d=np.load(ROOT/'research-data/cgf-geometric-cache.npz',allow_pickle=False)
 with np.load(P,allow_pickle=False) as z:
  subjects=z['subjects'].astype(int);views=z['views'];sizes=z['sizes'];viewids=z['view_ids']
 if not np.array_equal(subjects,d['tr_b_subject'].astype(int)):raise RuntimeError('subject order mismatch')
 rows=[];blocks=[];offset=0
 for i,s in enumerate(subjects):
  v=np.asarray(views[i],dtype='<f4');block=v.tobytes();blocks.append(block);rows.append({'subject':int(s),'offsetBytes':offset,'sizes':sizes[i].tolist(),'viewIds':viewids[i].tolist()});offset+=len(block)
 meta=OUT/'agent2_wave57_rows.json';payload=OUT/'agent2_wave57_views.f32';output=OUT/'agent2_wave57_base.f32';meta.write_text(json.dumps(rows));payload.write_bytes(b''.join(blocks))
 runner=OUT/'agent2_wave57_fusion.mjs';runner.write_text("""import{createServer}from'vite';import{readFile,writeFile}from'node:fs/promises';const rows=JSON.parse(await readFile(process.argv[2],'utf8')),src=await readFile(process.argv[3]),s=await createServer({configFile:false,root:process.cwd(),server:{middlewareMode:true},appType:'custom',logLevel:'error'});try{const{fuseShape}=await s.ssrLoadModule('/src/reconstruct/fusion.ts'),{thaiProfilePrior,THIN_PRIOR_DEPTH}=await s.ssrLoadModule('/src/reconstruct/populationPrior.ts');const blocks=[];for(const r of rows){const views=[];for(let j=0;j<5;j++){const n=468*3,o=r.offsetBytes+j*n*4;views.push({landmarks:new Float32Array(src.buffer,src.byteOffset+o,n).slice(),width:r.sizes[j][0],height:r.sizes[j][1],weight:j===0?1.5:1})}const p=fuseShape(views,{perspective:false,priorShape:thaiProfilePrior(),priorDepth:THIN_PRIOR_DEPTH}).positions;blocks.push(Buffer.from(Float32Array.from(p).buffer))}await writeFile(process.argv[4],Buffer.concat(blocks))}finally{await s.close()}""",encoding='utf8')
 subprocess.run(['node',str(runner),str(meta),str(payload),str(output)],cwd=ROOT,check=True)
 replay=np.fromfile(output,dtype='<f4').reshape(len(subjects),468,3);cached=d['tr_b_m_full'];diff=np.abs(replay-cached);per=diff.max(axis=(1,2));mx=float(diff.max())
 result={'experiment':'agent2_wave57_original_baseline_replay','subjects':len(subjects),'protocol':'original 468 landmark detections and baseline view order; first view weight 1.5, perspective off, Thai profile prior and THIN_PRIOR_DEPTH; compare to geometric cache B0','baselineParity':{'maxAbs':mx,'meanAbs':float(diff.mean()),'subjectsOver1e-4':int((per>1e-4).sum()),'subjectsAtOrBelow1e-4':int((per<=1e-4).sum()),'threshold':1e-4},'status':'PARITY_PASSED' if mx<=1e-4 else 'PARITY_FAILED','irisAvailable':False,'gpuName':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-start,3),'scopeCaveat':'Original 468-point detector inputs do not include iris points. Passing baseline parity alone does not produce an iris correction or validate accuracy.'}
 (OUT/'agent2_wave57_original_baseline_replay_result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
