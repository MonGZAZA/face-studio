"""Run configured browser v11.2 and Wave24 correction on common 3DWF views."""
import hashlib,json,subprocess,sys,time,zipfile
from pathlib import Path
import cv2,numpy as np,torch
ROOT=Path('/content/workspace'); OUT=ROOT/'artifacts/agent2_colab_explorer'; ARCHIVE=Path('/content/drive/MyDrive/face-studio-colab/data/agent2_wave53_production_sources.zip')
for n in range(24):
 if ARCHIVE.exists():break
 print('waiting for staged sources',n,flush=True);time.sleep(5)
with ARCHIVE.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
if digest!='926080f8a3e1b8265dbba0078c8976cc454c15f6b02419d6fc9f81e17749deb3':raise RuntimeError('source archive checksum mismatch')
with zipfile.ZipFile(ARCHIVE) as z:
 for item in z.infolist():
  target=(ROOT/item.filename).resolve()
  if not target.is_relative_to(ROOT):raise RuntimeError('invalid archive path')
  if target.exists():
   if target.read_bytes()!=z.read(item):raise RuntimeError(f'conflicting staged source: {item.filename}')
  else:z.extract(item,ROOT)
sys.path[:0]=[str(ROOT/'research'),str(ROOT/'scripts/agent2_colab')]
import agent2_wave17_bilateral_iris_l4 as wave17
import agent2_wave24_temporal_sweep_eye_fallback_l4 as wave24
import score_3dwf_l4 as scorer
if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('requires NVIDIA L4')
start=time.time();infos=wave17.load_cohorts(); ext=infos['3dwf']; rows=json.loads((OUT/'agent2_wave40_3dwf_rows.json').read_text())
if [r['subject'] for r in rows]!=list(ext['identity']):raise RuntimeError('identity order mismatch')
images=OUT/'agent2_wave53_images';images.mkdir(exist_ok=True)
for i,row in enumerate(ext['manifest']['rows']):
 for j,v in enumerate(row['views']):
  im=cv2.imread(str(scorer.DATA/v['rgb']),cv2.IMREAD_COLOR)
  if im is None:raise RuntimeError('missing RGB '+v['rgb'])
  rgba=cv2.cvtColor(im,cv2.COLOR_BGR2RGBA);h,w=rgba.shape[:2]
  if [w,h]!=rows[i]['sizes'][j]:raise RuntimeError('RGB/view dimensions mismatch')
  (images/f'{i:03d}_{j}.rgba').write_bytes(rgba.tobytes())
runner=OUT/'agent2_wave53_production_runner.mjs'
runner.write_text("""import{createServer}from'vite';import{readFile,writeFile}from'node:fs/promises';import path from'node:path';const root=process.cwd(),rows=JSON.parse(await readFile(process.argv[2],'utf8')),src=await readFile(process.argv[3]),imgs=process.argv[4],out=process.argv[5],s=await createServer({configFile:false,root,server:{middlewareMode:true},appType:'custom',logLevel:'error'});try{const{fuseShape}=await s.ssrLoadModule('/src/reconstruct/fusion.ts'),{maybeApplyCgfNetV10}=await s.ssrLoadModule('/src/reconstruct/cgfProduction.ts'),{parseCgfBinaryModel}=await s.ssrLoadModule('/src/research/cgfNetProd.ts');const meta=JSON.parse(await readFile('public/models/cgf-net-v11.2.meta.json','utf8')),b=await readFile('public/models/cgf-net-v11.2.bin'),model=parseCgfBinaryModel(meta,b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength));const meshes=[],audit=[];for(let i=0;i<rows.length;i++){const r=rows[i],views=[],images=[];for(let j=0;j<5;j++){const n=r.landmarkCount*3,o=r.offsetBytes+j*n*4;views.push({landmarks:new Float32Array(src.buffer,src.byteOffset+o,n).slice(),width:r.sizes[j][0],height:r.sizes[j][1],weight:1});const raw=await readFile(path.join(imgs,String(i).padStart(3,'0')+'_'+j+'.rgba'));images.push({width:r.sizes[j][0],height:r.sizes[j][1],data:new Uint8ClampedArray(raw.buffer,raw.byteOffset,raw.byteLength)})}const fused=fuseShape(views,{perspective:false}),pred=await maybeApplyCgfNetV10(views,fused,0,false,model,images,'cgf-net-v10');meshes.push(Buffer.from(Float32Array.from(fused.positions).buffer),Buffer.from(Float32Array.from(pred.positions).buffer));audit.push({subject:r.subject,engine:pred.engine,stats:pred.statsPatch});if((i+1)%10===0)process.stdout.write('v11.2 processed '+(i+1)+'/'+rows.length+'\\n')}await writeFile(out,Buffer.concat(meshes));await writeFile(out+'.audit.json',JSON.stringify(audit))}finally{await s.close()}""",encoding='utf8')
output=OUT/'agent2_wave53_v112_pairs.f32';subprocess.run(['node',str(runner),str(OUT/'agent2_wave40_3dwf_rows.json'),str(OUT/'agent2_wave49_restore_views.f32'),str(images),str(output)],cwd=ROOT,check=True)
pred=np.fromfile(output,dtype='<f4').reshape(len(rows),2,468,3); audit=json.loads(Path(str(output)+'.audit.json').read_text()); fallback=sum(x['engine']=='baseline' for x in audit)
reference=np.fromfile(OUT/'agent2_wave40_pairs.f32',dtype='<f4').reshape(len(rows),2,468,3); parity=float(np.max(np.abs(pred[:,0]-reference[:,0])))
if parity>1e-4:raise RuntimeError(f'common-input baseline mismatch {parity}')
guarded,top=wave24.guard(np.stack((pred[:,0],pred[:,1]),axis=1),rows,infos); corr,ctop=wave24.guard(reference,rows,infos)
if any(top['3dwf']['retainedFlips'].values()) or any(ctop['3dwf']['retainedFlips'].values()):raise RuntimeError('retained flips')
models={'B0':guarded[:,0],'v112':guarded[:,1],'correction':corr[:,1]};summary,detail=scorer.summarize_surface(models,ext['manifest']['rows'],ext['faces'])
scores={k:np.asarray([r['models'][k]['meanSymmetricChamferPercentIod'] for r in detail]) for k in models};rng=np.random.default_rng(205300); draws=rng.integers(0,len(rows),size=(10000,len(rows))); comparisons={}
for k in ('B0','v112'):
 delta=scores['correction']-scores[k];comparisons[k]={'meanPpIod':float(delta.mean()),'ci95':[float(x) for x in np.quantile(delta[draws].mean(1),[.025,.975])],'wins':int((delta<0).sum()),'losses':int((delta>0).sum())}
result={'experiment':'agent2_wave53_v112_common_input','subjects':len(rows),'protocol':'same five uncalibrated RGB views; browser production maybeApplyCgfNetV10 using configured v11.2 binary, real RGB crops, perspective-off fusion; compare Wave24 correction with same inputs and perspective-off baseline; 10000 paired bootstrap','commonBaselineMaxAbsDifference':parity,'productionFallbackSubjects':fallback,'productionEngines':{x['engine'] for x in audit},'topology':top['3dwf'],'correctionTopology':ctop['3dwf'],'summary':summary,'correctionMinusComparator':comparisons,'gpuName':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-start,3),'scopeCaveat':'External 3DWF only; production browser code run via Node/Vite on Colab, timing is not browser/mobile latency. 3DWF surface metric is auxiliary symmetric Chamfer/IOD, not clinical validation.'}
result['productionEngines']=sorted(result['productionEngines']);(OUT/'agent2_wave53_v112_common_input_result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
