"""Audit the two 3DWF input and baseline paths without fitting on evaluation data."""
import json,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/content/workspace'); OUT=ROOT/'artifacts/agent2_colab_explorer';sys.path[:0]=[str(ROOT/'research'),str(ROOT/'scripts/agent2_colab')]
import agent2_wave17_bilateral_iris_l4 as wave17

def stats(a):
 a=np.asarray(a,dtype=np.float64)
 return {'mean':float(a.mean()),'median':float(np.median(a)),'p95':float(np.quantile(a,.95)),'max':float(a.max())}

def main():
 t=time.time()
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('requires L4')
 ext=wave17.load_cohorts()['3dwf']; data=np.load(ROOT/'data/external_bench/3dwf/five_view_auxiliary_478.npz',allow_pickle=False); f=np.load(OUT/'agent2_3dwf_fuseshape_inputs.npz',allow_pickle=False)
 if not np.array_equal(f['identity'].astype(str),ext['identity']) or not np.array_equal(data['identity'].astype(str),ext['identity']):raise RuntimeError('identity mismatch')
 a=np.asarray(f['b0']);b=np.asarray(ext['b0']);delta=np.linalg.norm(a-b,axis=-1)
 raw=np.asarray(data['landmarks']); other=np.asarray(ext['raw']); sizes=np.asarray(data['image_wh']); sizes2=np.asarray(ext['sizes'])
 if raw.shape!=other.shape or sizes.shape!=sizes2.shape:raise RuntimeError('input shape mismatch')
 coord=np.abs(raw-other); diff=np.linalg.norm(raw[...,:2]-other[...,:2],axis=-1)
 result={'experiment':'agent2_wave52_baseline_provenance','subjects':len(a),'meshCoordinateUnits':'native fusion coordinates; no conversion assumed','baselineVertexDifference':stats(delta),'subjectsWithMeshDifferenceOver1e-4':int((delta.max(axis=1)>1e-4).sum()),'baselineMaxAbsoluteCoordinateDifference':float(np.max(np.abs(a-b))),
  'landmarkAbsoluteDifference':stats(coord),'landmarkXyDifference':stats(diff),'viewSizeMismatchCount':int(np.count_nonzero(sizes!=sizes2)),'rawInputDtypes':[str(data['landmarks'].dtype),str(ext['raw'].dtype)],
  'gpuName':torch.cuda.get_device_name(0),'runtimeSec':round(time.time()-t,3),'evaluationOnly':True,'scopeCaveat':'Descriptive provenance audit only; no fitting, no metric conversion, no production-model accuracy conclusion.'}
 (OUT/'agent2_wave52_baseline_provenance_result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
