"""Compare historical stored RDF baselines, geometric cache, and current replay."""
import hashlib,json,time
from pathlib import Path
import numpy as np,torch
ROOT=Path('/content/workspace');OUT=ROOT/'artifacts/agent2_colab_explorer';P=Path('/content/drive/MyDrive/face-studio-colab/data/agent2_wave58_stored_baseline.npz')
def diff(a,b):
 x=np.abs(a-b); per=x.max(axis=(1,2));return {'maxAbs':float(x.max()),'meanAbs':float(x.mean()),'subjectsOver1e-4':int((per>1e-4).sum()),'subjects':len(a)}
def main():
 start=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('requires L4')
 for i in range(24):
  if P.exists():break
  print('waiting for Drive sync',i,flush=True);time.sleep(5)
 with P.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
 if h!='9660027887418bffbb76e84ad1953590b7af3ec8486f22e4711251fe03b9c986':raise RuntimeError('payload checksum mismatch')
 with np.load(P,allow_pickle=False) as z:ids=z['subjects'].astype(int);historical=z['mesh'].copy()
 geo=np.load(ROOT/'research-data/cgf-geometric-cache.npz',allow_pickle=False)
 if not np.array_equal(ids,geo['tr_b_subject'].astype(int)):raise RuntimeError('subject identity/order mismatch')
 cached=geo['tr_b_m_full'];replay=np.fromfile(OUT/'agent2_wave57_base.f32',dtype='<f4').reshape(len(ids),468,3)
 result={'experiment':'agent2_wave58_stored_baseline_provenance','subjects':len(ids),'historicalVsGeometricCache':diff(historical,cached),'currentReplayVsHistorical':diff(replay,historical),'currentReplayVsCache':diff(replay,cached),'gpuName':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-start,3),'scopeCaveat':'Descriptive comparisons in native fusion coordinate units. No model fitting or accuracy claim; differences may arise from source, settings, or runtime drift.'}
 (OUT/'agent2_wave58_stored_baseline_provenance_result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
