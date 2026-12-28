"""Descriptive common-input v11.2 comparison on historical RDF-11 validation."""
import hashlib,json,subprocess,sys,time,zipfile
from pathlib import Path
import cv2,numpy as np,torch
ROOT=Path('/content/workspace');OUT=ROOT/'artifacts/agent2_colab_explorer'; ARCH=Path('/content/drive/MyDrive/face-studio-colab/data/agent2_wave1_rdf11_tta_payload.zip')
sys.path[:0]=[str(ROOT/'research'),str(ROOT/'scripts/agent2_colab')]
import agent2_wave17_bilateral_iris_l4 as wave17
import agent2_wave24_temporal_sweep_eye_fallback_l4 as wave24
def main():
 start=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('requires L4')
 with ARCH.open('rb') as f: h=hashlib.file_digest(f,'sha256').hexdigest()
 if h!='04c314892a55f1d9a676d7fff0e0d198bab1cae75f1121f18f26613e9e986ead':raise RuntimeError('payload checksum mismatch')
 with zipfile.ZipFile(ARCH) as z:
  for item in z.infolist():
   if not item.filename.startswith('data/external_bench/agent2_rdf11/'):continue
   target=(ROOT/item.filename).resolve()
   if not target.is_relative_to(ROOT):raise RuntimeError('unsafe path')
   if not target.exists():z.extract(item,ROOT)
 info=wave17.load_cohorts(); cohort=info['rdf11']; manifest=json.loads((ROOT/'data/external_bench/agent2_rdf11/input_manifest.json').read_text());lookup={r['identity']:r for r in manifest['rows']}
 rows=[];blocks=[];cursor=0;images=OUT/'agent2_wave54_images';images.mkdir(exist_ok=True)
 for i,sid in enumerate(cohort['identity']):
  data=np.asarray(cohort['raw'][i],dtype='<f4');block=data.tobytes();blocks.append(block)
  rows.append({'cohort':'3dwf','subject':str(sid),'policy':'fixed5','offsetBytes':cursor,'nViews':5,'landmarkCount':data.shape[1],'sizes':np.asarray(cohort['sizes'][i],int).tolist()});cursor+=len(block)
  for j,v in enumerate(lookup[str(sid)]['views']):
   im=cv2.imread(str(ROOT/'data/external_bench/agent2_rdf11'/v['rgb']),cv2.IMREAD_COLOR)
   if im is None:raise RuntimeError('missing RGB')
   rgba=cv2.cvtColor(im,cv2.COLOR_BGR2RGBA);h,w=rgba.shape[:2]
   if [w,h]!=rows[-1]['sizes'][j]:raise RuntimeError('view size mismatch')
   (images/f'{i:03d}_{j}.rgba').write_bytes(rgba.tobytes())
 meta=OUT/'agent2_wave54_rows.json';inp=OUT/'agent2_wave54_views.f32';meta.write_text(json.dumps(rows));inp.write_bytes(b''.join(blocks))
 # The temporary label directs the existing five-view replay to default options; labels are restored before RDF metric/guard evaluation.
 correction,timing=wave24.run_fusion(inp,meta,rows)
 runner=OUT/'agent2_wave53_production_runner.mjs'; output=OUT/'agent2_wave54_v112_pairs.f32'
 if not runner.exists():raise RuntimeError('Wave53 production runner missing; stage Wave53 sources first')
 subprocess.run(['node',str(runner),str(meta),str(inp),str(images),str(output)],cwd=ROOT,check=True)
 prod=np.fromfile(output,dtype='<f4').reshape(len(rows),2,468,3);audit=json.loads(Path(str(output)+'.audit.json').read_text());parity=float(np.max(np.abs(prod[:,0]-correction[:,0])))
 if parity>1e-4:raise RuntimeError(f'baseline mismatch {parity}')
 rows=[dict(r,cohort='rdf11') for r in rows]; info['rdf11']['b0']=prod[:,0].copy()
 p,ptop=wave24.guard(prod,rows,info);c,ctop=wave24.guard(correction,rows,info)
 pv=wave24.metrics_for('rdf11',rows,p,info);cv=wave24.metrics_for('rdf11',rows,c,info)
 metrics={}
 for j,name in enumerate(('whole','nose','exactScanMm','refRatioApe','baryRefApe','tgtRatio')):
  metrics[name]=wave24.paired([cv[i]['candidate'][name] for i in range(len(rows))],[pv[i]['candidate'][name] for i in range(len(rows))],205400+j)
 fallback=sum(x['engine']=='baseline' for x in audit)
 result={'experiment':'agent2_wave54_rdf11_static_v112','subjects':len(rows),'protocol':'same five static RDF11 views and RGB; actual configured v11.2 production Node/Vite runner vs Wave24 eye-fallback correction, default perspective-off base; identical B0-relative topology guard; 10000 paired subject bootstrap','correctionMinusV112':metrics,'baselineParityMaxAbsDifference':parity,'productionFallbackSubjects':fallback,'productionTopology':ptop['rdf11'],'correctionTopology':ctop['rdf11'],'gpuName':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-start,3),'scopeCaveat':'Historical v11.2 audit used RDF11 validation and selection; this is descriptive and not independent blind validation. Static five photos rather than synthetic sweep or real phone video. No fitting was performed in this experiment.'}
 (OUT/'agent2_wave54_rdf11_static_v112_result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
