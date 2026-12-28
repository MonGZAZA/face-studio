"""Restore Wave 49 inputs after an ephemeral Colab runtime reset."""
import hashlib, importlib.util, json, subprocess, sys, time, zipfile
from pathlib import Path
ROOT=Path('/content/workspace'); DRIVE=Path('/content/drive/MyDrive/face-studio-colab/data')
bundles=[('agent2_wave49_restore_inputs.zip','b9b98942d65b34a0c328560156db4c415a5f0b149ee67c569d3b17006f543b78'),('agent2_3dwf_payload.zip','22dcdb20593fb0e5d4bdeaf59c51f756847684b508ba1641cfcf154db7757767'),('agent2_wave5_fusion_sources.zip','ac79d14df2aae3fb439043657905568c7ccc87ae227264bf3eabddb01ebba4bb')]
for name,expected in bundles:
 path=DRIVE/name
 for attempt in range(24):
  if path.exists(): break
  print('waiting for Drive sync',name,'attempt',attempt+1,flush=True); time.sleep(5)
 with path.open('rb') as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
 if actual!=expected: raise RuntimeError(f'{name}: checksum mismatch {actual}')
 with zipfile.ZipFile(path) as z:
  for item in z.infolist():
   target=(ROOT/item.filename).resolve()
   if not target.is_relative_to(ROOT): raise RuntimeError(f'Unsafe archive path {item.filename}')
   if not target.exists(): z.extract(item,ROOT)
 print('restored',name,flush=True)
if not (ROOT/'node_modules/vite').exists(): subprocess.run(['npm','ci','--no-audit','--no-fund'],cwd=ROOT,check=True)
if importlib.util.find_spec('mediapipe') is None:
 subprocess.run([sys.executable,'-m','pip','install','-q','mediapipe'],check=True)
sys.path[:0]=[str(ROOT/'research'),str(ROOT/'scripts/agent2_colab')]
import numpy as np
import agent2_wave17_bilateral_iris_l4 as wave17
import agent2_wave24_temporal_sweep_eye_fallback_l4 as wave24
infos=wave17.load_cohorts(); ext=infos['3dwf']; chunks=[]; rows=[]; cursor=0
for i,sid in enumerate(ext['identity']):
 view=np.asarray(ext['raw'][i],dtype='<f4'); block=view.tobytes(); chunks.append(block)
 rows.append({'cohort':'3dwf','subject':str(sid),'policy':'fixed5','offsetBytes':cursor,'nViews':len(view),'landmarkCount':view.shape[1],'sizes':np.asarray(ext['sizes'][i],int).tolist()}); cursor+=len(block)
out=ROOT/'artifacts/agent2_colab_explorer'; inp=out/'agent2_wave49_restore_views.f32'; meta=out/'agent2_wave49_restore_rows.json'
inp.write_bytes(b''.join(chunks)); meta.write_text(json.dumps(rows))
pred,timing=wave24.run_fusion(inp,meta,rows)
out.joinpath('agent2_wave40_3dwf_rows.json').write_text(json.dumps(rows))
out.joinpath('agent2_wave40_pairs.f32').write_bytes(np.asarray(pred,dtype='<f4').tobytes())
print('restored',len(rows),'subjects, timing',timing,flush=True)
